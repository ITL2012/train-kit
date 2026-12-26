"""Verify source specs before any large download: prints each registered
source's schema + first rows + HF hub metadata (downloads, lastModified,
gated/private). Run this on Kaggle first — column names and config names in
data.SOURCES are best-guess from the cards (audit 2026-12-22).

Usage:
  python inspect_sources.py                 # all registered sources
  python inspect_sources.py fineweb-edu kapcode
"""
from __future__ import annotations

import json
import sys
import urllib.request

from data import SOURCES, inspect_source


def hub_meta(repo: str) -> dict:
    url = f"https://huggingface.co/api/datasets/{repo}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.loads(r.read())
        return {"downloads": d.get("downloads"), "lastModified": d.get("lastModified"),
                "private": d.get("private"), "gated": d.get("gated"),
                "tags": [t for t in d.get("tags", []) if t.startswith("arxiv") or t == "text"][:3]}
    except Exception as e:
        return {"error": str(e)[:120]}


def main():
    names = sys.argv[1:] or sorted(SOURCES)
    for name in names:
        if name not in SOURCES:
            print(f"== {name}: NOT REGISTERED (known: {sorted(SOURCES)})")
            continue
        spec = SOURCES[name]
        print(f"\n===== {name} ({spec['repo']}, kind={spec['kind']}) =====")
        print(f"  note: {spec.get('note', '')}")
        print(f"  hub: {hub_meta(spec['repo'])}")
        try:
            info = inspect_source(name)
            print(f"  keys: {info['keys']}")
            for k, v in info["sample"].items():
                print(f"    {k}: {v[:160]}")
        except Exception as e:
            print(f"  STREAM ERROR: {str(e)[:200]}")
            print("  -> likely wrong config name or private/gated; check hub meta above")


if __name__ == "__main__":
    main()