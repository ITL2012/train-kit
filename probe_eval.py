#!/usr/bin/env python3
"""Paired probe evaluation for the small-model program (final plan §5).

Scores models against a frozen probe JSONL, computes paired per-probe
differences vs a baseline model with 95% CIs, and writes JSON + markdown
reports. Built for the >=300-probe domain sets frozen in Phase 0; also
works as a smoke test on small sets (--limit).

Probe schema (see probes.example.jsonl):
  {"id": "d001", "prompt": "...", "expected": ["answer a", "answer b"],
   "source_doc": "doc_042", "type": "factual"}

Scoring: case/space-normalized substring — any accepted string found in
the completion scores 1.0. Add regex/judge scorers for open-ended probes
before Track A3 (plan §5 caveat).

Lessons baked in from the phase-1 harness: /api/chat with think:false
(thinking models otherwise burn the token budget), done_reason=load
retry loop for cold MLX loads, temperature 0, bounded num_predict.

Usage:
  python3 probe_eval.py --probes probes.jsonl --models mymodel:latest \
      --baseline base:latest --out results/
  python3 probe_eval.py --probes probes.jsonl --models a,b --limit 10
"""
import argparse
import json
import math
import os
import re
import sys
import time
import urllib.request

OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def score(expected, completion: str) -> float:
    """1.0 if any accepted string appears in the completion (normalized)."""
    c = norm(completion)
    return 1.0 if any(norm(e) in c for e in expected) else 0.0


def chat(model: str, prompt: str, num_predict: int = 128,
         max_retries: int = 40, timeout: int = 300) -> str:
    """One /api/chat call with think:false and cold-load retry."""
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_predict": num_predict},
    }).encode()
    last_err = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                OLLAMA + "/api/chat", data=payload,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())
            text = out.get("response", "")
            if out.get("done_reason") == "load" or not text.strip():
                time.sleep(2)  # cold MLX load; keep waiting
                continue
            return text
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2)
    if last_err:
        raise RuntimeError(f"chat failed after {max_retries} retries: {last_err}")
    return ""


def wilson(k: int, n: int, z: float = 1.96):
    """Wilson 95% CI for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def paired_ci(diffs, z: float = 1.96):
    """Mean paired difference (model - baseline) with 95% CI.

    diffs: per-probe correctness difference in {-1, 0, +1}.
    Returns (mean, lo, hi). Normal approximation — valid at n >= 300,
    indicative below that.
    """
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean = sum(diffs) / n
    if n < 2:
        return (mean, mean, mean)
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
    half = z * sd / math.sqrt(n) if sd > 0 else 0.0
    return (mean, mean - half, mean + half)


def load_probes(path: str, limit: int | None):
    probes = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            probes.append(json.loads(line))
            if limit and len(probes) >= limit:
                break
    return probes


def run(probes, models, num_predict):
    """Returns {model: {probe_id: 0.0/1.0}} plus completions for audit."""
    results, completions = {}, {}
    for m in models:
        results[m], completions[m] = {}, {}
        for i, p in enumerate(probes, 1):
            t0 = time.time()
            text = chat(m, p["prompt"], num_predict)
            results[m][p["id"]] = score(p.get("expected", []), text)
            completions[m][p["id"]] = text[:500]
            print(f"  [{m}] {i}/{len(probes)} {p['id']}: "
                  f"{results[m][p['id']]:.0f} ({time.time()-t0:.1f}s)",
                  flush=True)
    return results, completions


def report(probes, models, baseline, results, outdir):
    os.makedirs(outdir, exist_ok=True)
    by_type = {}
    for p in probes:
        by_type.setdefault(p.get("type", "general"), []).append(p["id"])

    summary = {"probes": len(probes), "models": {}, "paired": {}}
    lines = [f"# Probe evaluation — {len(probes)} probes, baseline `{baseline}`", ""]
    lines.append("| Model | Accuracy | 95% CI (Wilson) |")
    lines.append("|---|---|---|")
    for m in models:
        scores = [results[m][p["id"]] for p in probes]
        acc = sum(scores) / len(scores)
        lo, hi = wilson(round(sum(scores)), len(scores))
        summary["models"][m] = {"accuracy": acc, "ci": [lo, hi]}
        lines.append(f"| {m} | {acc*100:.1f}% | [{lo*100:.1f}, {hi*100:.1f}] |")
    lines.append("")

    if baseline in models and len(models) > 1:
        lines.append("## Paired differences vs baseline")
        lines.append("")
        lines.append("| Model | Δ accuracy | 95% CI (paired) | verdict |")
        lines.append("|---|---|---|---|")
        for m in models:
            if m == baseline:
                continue
            diffs = [results[m][p["id"]] - results[baseline][p["id"]]
                     for p in probes]
            mean, lo, hi = paired_ci(diffs)
            verdict = "gain" if lo > 0 else "loss" if hi < 0 else "no significant diff"
            summary["paired"][m] = {"delta": mean, "ci": [lo, hi], "verdict": verdict}
            lines.append(f"| {m} | {mean*100:+.1f}pp | [{lo*100:+.1f}, {hi*100:+.1f}] | {verdict} |")
        lines.append("")
        lines.append("Paired CI uses the normal approximation; treat as indicative "
                     "below n=300 (plan §5).")
        lines.append("")

    lines.append("## Per probe type")
    lines.append("")
    lines.append("| Type | " + " | ".join(models) + " |")
    lines.append("|---|" + "---|" * len(models))
    for t, ids in sorted(by_type.items()):
        row = [t]
        for m in models:
            sc = [results[m][i] for i in ids if i in results[m]]
            row.append(f"{sum(sc)/len(sc)*100:.1f}% ({len(sc)})" if sc else "—")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    md = "\n".join(lines)
    with open(os.path.join(outdir, "report.md"), "w") as f:
        f.write(md)
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump({"summary": summary, "scores": results}, f, indent=1)
    print("\n" + md)
    print(f"\nwrote {outdir}/report.md + results.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--models", required=True, help="comma-separated ollama tags")
    ap.add_argument("--baseline", default=None, help="model for paired diffs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--num-predict", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="smoke-test first N probes")
    args = ap.parse_args()

    probes = load_probes(args.probes, args.limit)
    if not probes:
        sys.exit("no probes loaded")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    baseline = args.baseline or (models[0] if models else None)
    if baseline not in models:
        models = [baseline] + models

    print(f"evaluating {len(models)} model(s) x {len(probes)} probe(s) "
          f"against {OLLAMA}", flush=True)
    results, completions = run(probes, models, args.num_predict)
    report(probes, models, baseline, results, args.out)
    # completions kept for audit
    with open(os.path.join(args.out, "completions.json"), "w") as f:
        json.dump(completions, f, indent=1)


if __name__ == "__main__":
    main()