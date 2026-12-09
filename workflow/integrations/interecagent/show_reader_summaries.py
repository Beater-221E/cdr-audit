"""Compact label-free summary export for manual factual review."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
rows = [json.loads(path.read_text()) for path in root.glob("shard?/summaries/*.json")]
for row in sorted(rows, key=lambda value: value["request_id"]):
    parsed = row["parse"]
    value = parsed.get("value") or {}
    print(json.dumps({
        "request_id": row["request_id"], "finish_reason": row["finish_reason"],
        "valid": parsed["valid"], "errors": parsed["errors"], "usage": row["usage"],
        "summary_text": value.get("summary_text", row["raw_response"]),
    }, ensure_ascii=False), flush=True)
