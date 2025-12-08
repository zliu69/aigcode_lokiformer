"""Normalize mixed-format JSONL SFT data into a unified conversations schema.

This script reads input JSONL where each line may be in different formats,
for example:
  - ShareGPT-like: {"conversations": [{"from": "human", "value": ...}, ...]}
  - OpenAI chat:   {"messages": [{"role": "user", "content": ...}, ...]}
  - Single-turn:   {"prompt": ..., "response": ...}
  - Variants:      {"question": ..., "answer"|"solution"}, {"instruction": ..., "output"|"response"},
                    {"input": ..., "target"|"answer"}, {"prompt": ..., "answer"}
  - Session list:  {"session": [{"query"|"prompt": ..., "response"|"answer": ...}, ...]}

It outputs normalized JSONL where each line includes:
  {"conversations": [{"from": "human"|"gpt", "value": str}, ...], "system": optional}

Usage:
    python tools/normalize_mixed_jsonl.py \
        --input /path/in.jsonl --output /path/out_normalized.jsonl \
        --report-samples 8 --report-json /tmp/skip_report.json

Notes:
  - Lines that cannot be interpreted are skipped with a warning.
  - If a system message is present in chat-style inputs, it is captured as
    a top-level "system" field; otherwise you can provide a default via
    --default-system.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def to_human_gpt(role: str) -> Optional[str]:
    r = role.lower().strip()
    if r in {"user", "human"}:
        return "human"
    if r in {"assistant", "gpt", "model"}:
        return "gpt"
    return None


def normalize_record(obj: Dict, default_system: Optional[str]) -> Optional[Dict]:
    """Return normalized record or None if cannot interpret."""
    conversations: List[Dict] = []
    system_text: Optional[str] = None

    # 1) ShareGPT-like under 'conversations'
    if isinstance(obj.get("conversations"), list):
        items = obj["conversations"]
        if items and isinstance(items[0], dict):
            if "from" in items[0] and "value" in items[0]:
                for t in items:
                    f = str(t.get("from", "")).lower()
                    v = t.get("value")
                    if not isinstance(v, str):
                        v = json.dumps(v, ensure_ascii=False)
                    if f in {"human", "user"}:
                        conversations.append({"from": "human", "value": v})
                    elif f in {"gpt", "assistant"}:
                        conversations.append({"from": "gpt", "value": v})
                    elif f == "system":
                        system_text = v
                    # else ignore unknown roles
                if conversations:
                    return {"conversations": conversations, **({"system": system_text} if system_text else {})}

    # 2) Chat-style under 'messages'
    if isinstance(obj.get("messages"), list):
        items = obj["messages"]
        if items and isinstance(items[0], dict):
            if "role" in items[0] and "content" in items[0]:
                for t in items:
                    role = t.get("role")
                    content = t.get("content")
                    if not isinstance(content, str):
                        content = json.dumps(content, ensure_ascii=False)
                    mapped = to_human_gpt(str(role)) if role is not None else None
                    if mapped == "human":
                        conversations.append({"from": "human", "value": content})
                    elif mapped == "gpt":
                        conversations.append({"from": "gpt", "value": content})
                    elif role and str(role).lower() == "system":
                        system_text = content
                if conversations:
                    return {"conversations": conversations, **({"system": system_text} if system_text else {})}

    # 3) Session list under 'session' with query/response or prompt/answer
    if isinstance(obj.get("session"), list):
        items = obj["session"]
        if items and all(isinstance(t, dict) for t in items):
            for t in items:
                # human side
                human = t.get("query") if "query" in t else t.get("prompt")
                # assistant side
                assistant = t.get("response") if "response" in t else t.get("answer")
                if human is None or assistant is None:
                    # skip this turn if incomplete
                    continue
                if not isinstance(human, str):
                    human = json.dumps(human, ensure_ascii=False)
                if not isinstance(assistant, str):
                    assistant = json.dumps(assistant, ensure_ascii=False)
                conversations.append({"from": "human", "value": human})
                conversations.append({"from": "gpt", "value": assistant})
            if conversations:
                return {"conversations": conversations, **({"system": default_system} if default_system else {})}

    # 4) Single-turn variants (top-level pairs)
    pairs = [
        ("instruction", "solution"),
        ("prompt", "response"),
        # ("question", "answer"),
        # ("question", "solution"),
        # ("instruction", "output"),
        # ("instruction", "response"),
        # ("input", "target"),
        # ("input", "answer"),
        # ("prompt", "answer"),
        # ("query", "response"),
    ]
    for p_key, r_key in pairs:
        if p_key in obj and r_key in obj:
            p = obj[p_key]
            r = obj[r_key]
            if not isinstance(p, str):
                p = json.dumps(p, ensure_ascii=False)
            if not isinstance(r, str):
                r = json.dumps(r, ensure_ascii=False)
            conversations.append({"from": "human", "value": p})
            conversations.append({"from": "gpt", "value": r})
            return {"conversations": conversations, **({"system": default_system} if default_system else {})}

    # 5) Fallback: sometimes a single field like 'text' contains prompt/response separated by delimiter
    # Not implemented generically; skip such lines.
    return None


def classify_skip_reason(obj: object) -> str:
    """Classify why a record could not be normalized."""
    if not isinstance(obj, dict):
        return "not_object"
    # conversations branch
    if "conversations" in obj:
        val = obj["conversations"]
        if not isinstance(val, list):
            return "conversations_not_list"
        if len(val) == 0:
            return "conversations_empty"
        first = val[0]
        if not isinstance(first, dict):
            return "conversations_items_not_dict"
        # Check fields and roles
        missing = any(("from" not in t or "value" not in t) for t in val if isinstance(t, dict))
        if missing:
            return "conversations_missing_fields"
        roles = {str(t.get("from", "")).lower() for t in val if isinstance(t, dict)}
        unknown_roles = {r for r in roles if r not in {"human", "user", "gpt", "assistant", "system"}}
        if unknown_roles:
            return f"conversations_unknown_roles:{','.join(sorted(list(unknown_roles)))}"
        return "conversations_unhandled"
    # messages branch
    if "messages" in obj:
        val = obj["messages"]
        if not isinstance(val, list):
            return "messages_not_list"
        if len(val) == 0:
            return "messages_empty"
        first = val[0]
        if not isinstance(first, dict):
            return "messages_items_not_dict"
        need = any(("role" not in t or "content" not in t) for t in val if isinstance(t, dict))
        if need:
            return "messages_missing_fields"
        roles = {str(t.get("role", "")).lower() for t in val if isinstance(t, dict)}
        unknown_roles = {r for r in roles if r not in {"user", "human", "assistant", "gpt", "system"}}
        if unknown_roles:
            return f"messages_unknown_roles:{','.join(sorted(list(unknown_roles)))}"
        return "messages_unhandled"
    # session branch
    if "session" in obj:
        val = obj["session"]
        if not isinstance(val, list):
            return "session_not_list"
        if len(val) == 0:
            return "session_empty"
        if not all(isinstance(t, dict) for t in val):
            return "session_items_not_dict"
        # Check each item for paired fields
        has_any_pair = False
        for t in val:
            human_exists = any(k in t for k in ("query", "prompt"))
            assistant_exists = any(k in t for k in ("response", "answer"))
            if human_exists and assistant_exists:
                has_any_pair = True
                break
        if not has_any_pair:
            return "session_missing_pairs"
        return "session_unhandled"

    # single-turn pairs missing
    keys = set(obj.keys())
    known_pairs = [
        ("prompt", "response"),
        ("question", "answer"),
        ("question", "solution"),
        ("instruction", "output"),
        ("instruction", "response"),
        ("input", "target"),
        ("input", "answer"),
        ("prompt", "answer"),
        ("query", "response"),
    ]
    for p, r in known_pairs:
        if p in keys or r in keys:
            return f"pair_incomplete:{p}+{r}"
    if not keys:
        return "empty_object"
    # report some keys to aid debugging
    sample_keys = ",".join(sorted(list(keys))[:8])
    return f"no_supported_keys:{sample_keys}"


def process_file(
    input_path: Path,
    output_path: Path,
    default_system: Optional[str],
    report_samples: int = 5,
    report_json_path: Optional[Path] = None,
) -> int:
    count_in = 0
    count_out = 0
    skipped = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Collect categorized skip samples
    skip_counts: Dict[str, int] = {}
    skip_examples: Dict[str, List[str]] = {}

    def _add_skip(reason: str, example: str):
        skip_counts[reason] = skip_counts.get(reason, 0) + 1
        arr = skip_examples.setdefault(reason, [])
        if len(arr) < report_samples:
            # store full, untruncated example text
            arr.append(example)

    with input_path.open("rt", encoding="utf-8") as fin, output_path.open("wt", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            count_in += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                _add_skip("invalid_json", line)
                continue
            norm = normalize_record(obj, default_system)
            if norm is None:
                skipped += 1
                # pretty-print valid JSON for full visibility
                example_str = json.dumps(obj, ensure_ascii=False, indent=2)
                _add_skip(classify_skip_reason(obj), example_str)
                continue
            fout.write(json.dumps(norm, ensure_ascii=False) + "\n")
            count_out += 1

    # Print report
    sys.stderr.write(f"[info] processed: {count_in}, written: {count_out}, skipped: {skipped}\n")
    if skip_counts:
        sys.stderr.write("[info] skip breakdown by reason:\n")
        # sort by count desc
        for reason, cnt in sorted(skip_counts.items(), key=lambda kv: kv[1], reverse=True):
            sys.stderr.write(f"  - {reason}: {cnt}\n")
            examples = skip_examples.get(reason, [])
            for i, ex in enumerate(examples, 1):
                sys.stderr.write(f"    example[{i}]: {ex}\n")

    # Optional JSON report
    if report_json_path:
        try:
            payload = {"counts": skip_counts, "examples": skip_examples}
            report_json_path.parent.mkdir(parents=True, exist_ok=True)
            with report_json_path.open("wt", encoding="utf-8") as rf:
                json.dump(payload, rf, ensure_ascii=False, indent=2)
            sys.stderr.write(f"[info] wrote skip report to: {report_json_path}\n")
        except Exception as e:
            sys.stderr.write(f"[warn] failed to write skip report: {e}\n")
    return 0


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize mixed JSONL SFT data to conversations schema.")
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL path")
    parser.add_argument("--output", type=Path, required=True, help="Output normalized JSONL path")
    parser.add_argument("--default-system", type=str, default=None, help="Default system text if absent")
    parser.add_argument("--report-samples", type=int, default=5, help="Max examples printed per skip reason")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional path to write skip report JSON")
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    if not args.input.exists() or not args.input.is_file():
        sys.stderr.write(f"[error] input not found or not a file: {args.input}\n")
        return 2
    return process_file(
        args.input,
        args.output,
        args.default_system,
        report_samples=args.report_samples,
        report_json_path=args.report_json,
    )


if __name__ == "__main__":
    raise SystemExit(main())
