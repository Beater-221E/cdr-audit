#!/usr/bin/env python3
"""Live sampling/stop/token preflight; no recommendation claims."""
import argparse
import json
from pathlib import Path
import urllib.request


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--output", default="reports/interecagent_reproduction/local_service_preflight.json")
    args = p.parse_args()
    base = args.base_url.rstrip("/")
    health = json.load(urllib.request.urlopen(base + "/health", timeout=30))
    assert health["status"] == "ready"
    payload = {"model": "Qwen2.5-7B-Instruct", "messages": [{"role": "user", "content":
        "Output exactly these words and nothing else: ALPHA BETA GAMMA DELTA EPSILON ZETA ETA THETA"}],
        "max_tokens": 48, "temperature": 0}
    def call(body):
        request = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        result = json.load(urllib.request.urlopen(request, timeout=120))
        usage = result["usage"]
        assert usage["prompt_tokens"] > 0 and 0 < usage["completion_tokens"] <= body["max_tokens"]
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        return result
    greedy = call(payload)
    full = greedy["choices"][0]["message"]["content"]
    assert len(full) > 18, full
    stop_string = full[6:15]
    stopped = call(dict(payload, stop=[stop_string]))
    sampled = call(dict(payload, temperature=1.0))
    assert stopped["choices"][0]["message"]["content"] == full[:6]
    assert stopped["choices"][0]["finish_reason"] == "stop"
    assert stopped["usage"]["completion_tokens"] < greedy["usage"]["completion_tokens"]
    assert sampled["choices"][0]["message"]["content"]
    report = {"status": "passed", "scope": "Live local API plumbing, synthetic text requests; no recommendation metrics",
        "base_url": base, "manifest": health["manifest"], "requested_stop": stop_string,
        "greedy": greedy, "stop": stopped, "sampled_temperature_one": sampled,
        "checks": ["temperature=0 and temperature=1 accepted", "stop halts generation before cap",
                   "returned content excludes stop", "actual token count arithmetic"]}
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "passed", "greedy_tokens": greedy["usage"], "stopped_tokens": stopped["usage"],
                      "sampled_tokens": sampled["usage"], "output": str(dest)}))


if __name__ == "__main__":
    main()
