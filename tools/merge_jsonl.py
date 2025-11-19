"""Merge JSONL files into a single output file.

This utility scans a root directory recursively for files matching
"*.jsonl" and "*.jsonl.gz" and concatenates their lines into a single
output JSONL file using streaming IO to handle very large datasets.

Usage:
    # Merge all JSONL files under a root directory
    python tools/merge_jsonl.py --root /path/to/root \
        --output /path/to/merged.jsonl

    # Merge specific JSONL files located at different paths
    python tools/merge_jsonl.py --inputs /path/a.jsonl /path/b.jsonl /path/c.jsonl \
        --output /path/to/merged.jsonl

Optional flags:
    --include-gz         Include and merge ".jsonl.gz" files (default: on).
    --no-validate        Do not parse JSON before writing (default: on).
    --validate           Parse JSON lines and re-emit to catch invalid records.
    --dry-run            Print the files that would be merged without writing.

Notes:
  - The merge preserves line order per file; files are processed in lexicographic
    path order for determinism.
  - Hidden swap/temporary files are ignored automatically.
  - The script does not deduplicate records.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
from pathlib import Path
from typing import Iterable, List, Tuple


SWAP_SUFFIXES = {
    ".swp",
    ".swx",
    ".swo",
    ".swn",
    ".swm",
}


def is_swap_or_temp(path: Path) -> bool:
    """Return True if the path looks like a swap/temporary file."""
    name = path.name
    if name.startswith(".") and (name.endswith(".swp") or name.endswith(".swx")):
        return True
    if any(name.endswith(suf) for suf in SWAP_SUFFIXES):
        return True
    return False


def discover_files(root: Path, include_gz: bool = True) -> List[Path]:
    """Find JSONL files under root recursively.

    Returns a sorted list of paths for deterministic processing.
    """
    patterns = ["*.jsonl"]
    if include_gz:
        patterns.append("*.jsonl.gz")

    files: List[Path] = []
    for pat in patterns:
        files.extend(root.rglob(pat))

    # Filter out non-files and temp/swap artifacts
    files = [p for p in files if p.is_file() and not is_swap_or_temp(p)]
    files.sort(key=lambda p: str(p))
    return files


def is_jsonl_or_gz(path: Path) -> bool:
    """Check if path looks like a JSONL or JSONL.GZ file."""
    name = path.name.lower()
    return name.endswith(".jsonl") or name.endswith(".jsonl.gz")


def normalize_input_files(paths: List[Path]) -> List[Path]:
    """Validate and normalize a list of explicit input file paths."""
    out: List[Path] = []
    seen = set()
    for p in paths:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        if not p.exists() or not p.is_file():
            sys.stderr.write(f"[warn] input not found or not a file: {p}\n")
            continue
        if is_swap_or_temp(p):
            sys.stderr.write(f"[warn] skipping swap/temp file: {p}\n")
            continue
        if not is_jsonl_or_gz(p):
            sys.stderr.write(f"[warn] skipping non-jsonl file: {p}\n")
            continue
        out.append(p)
    out.sort(key=lambda p: str(p))
    return out


def iter_lines(path: Path, validate: bool = False) -> Iterable[str]:
    """Yield non-empty lines from a JSONL or JSONL.GZ file.

    If validate=True, parse each line as JSON and re-emit the canonical
    JSON string. Invalid lines are skipped with a warning.
    """
    if path.suffix == ".gz":
        opener = lambda: gzip.open(path, mode="rt", encoding="utf-8", newline="")
    else:
        opener = lambda: path.open(mode="rt", encoding="utf-8", newline="")

    with opener() as f:  # type: ignore[call-arg]
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if not validate:
                yield line + "\n"
            else:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    sys.stderr.write(f"[warn] invalid JSON skipped: {path}\n")
                    continue
                # Re-emit compact JSON
                yield json.dumps(obj, ensure_ascii=False) + "\n"


def merge_files(files: List[Path], output: Path, validate: bool = False) -> Tuple[int, int]:
    """Merge the given files into output.

    Returns a tuple: (files_merged_count, lines_written_count).
    """
    # Ensure parent directory exists
    output.parent.mkdir(parents=True, exist_ok=True)

    # Avoid self-inclusion if output resides under root and matches patterns
    files = [p for p in files if p.resolve() != output.resolve()]

    total_lines = 0
    files_merged = 0

    # Buffered writer for efficiency
    with output.open("wt", encoding="utf-8", newline="") as out:
        buf = io.StringIO()
        flush_threshold = 1_000_000  # characters
        for path in files:
            files_merged += 1
            for line in iter_lines(path, validate=validate):
                buf.write(line)
                total_lines += 1
                if buf.tell() >= flush_threshold:
                    out.write(buf.getvalue())
                    buf.seek(0)
                    buf.truncate(0)
        # Final flush
        if buf.tell():
            out.write(buf.getvalue())
            buf.seek(0)
            buf.truncate(0)

    return files_merged, total_lines


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge JSONL files.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--root",
        type=Path,
        help="Root directory to search for JSONL files.",
    )
    group.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        help="Explicit JSONL files to merge (space-separated).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSONL file path.",
    )
    parser.add_argument(
        "--include-gz",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include .jsonl.gz files (default: True).",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Parse and re-emit JSON to catch invalid lines (slower).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print files to be merged without writing output.",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    output: Path = args.output
    include_gz: bool = args.include_gz
    validate: bool = args.validate
    dry_run: bool = args.dry_run

    files: List[Path]
    if args.inputs:
        files = normalize_input_files(list(args.inputs))
        if not files:
            sys.stderr.write("[error] no valid input files provided.\n")
            return 2
        print(f"Using {len(files)} explicit input files")
    else:
        root: Path = args.root  # type: ignore[assignment]
        if not root.exists() or not root.is_dir():
            sys.stderr.write(f"[error] root not found or not a directory: {root}\n")
            return 2
        files = discover_files(root, include_gz=include_gz)
        if not files:
            sys.stderr.write(f"[error] no JSONL files found under: {root}\n")
            return 3
        print(f"Discovered {len(files)} files under {root}")
    for p in files[:20]:
        print(f"  - {p}")
    if len(files) > 20:
        print("  ...")

    if dry_run:
        print("Dry run enabled; no output written.")
        return 0

    files_merged, lines_written = merge_files(files, output, validate=validate)
    print(
        f"Merged {files_merged} files into {output}. Total lines written: {lines_written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
