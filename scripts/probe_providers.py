"""Probe every provider in config/providers.json with one real English ad and one Hindi ad.

Usage:
    python scripts/probe_providers.py
    python scripts/probe_providers.py --en path/to/en.jpg --hi path/to/hi.png

Prints HTTP status, latency, input/output tokens, finish_reason, JSON validity, brand, and price.
Never modifies config/providers.json; remove any failing provider before deploying.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from openai import OpenAI, Timeout as OpenAITimeout  # noqa: E402

from adreader import preprocess as pp, providers  # noqa: E402
from adreader.extract import SYSTEM, build_prompt, coerce  # noqa: E402
from adreader.vlm import parse_json  # noqa: E402

DEFAULT_EN = ROOT / "data" / "ads" / "_kia_from_screenshot.jpg"
DEFAULT_HI = ROOT / "data" / "ads" / "002_horlicks_hi.png"


def _probe_one(pr: providers.Provider, label: str, img_path: Path) -> dict:
    out = {
        "provider": pr.name,
        "model": pr.model,
        "ad": label,
        "status": None,
        "latency_s": None,
        "tokens_in": None,
        "tokens_out": None,
        "finish_reason": None,
        "json_ok": False,
        "brand": None,
        "price": None,
        "error": None,
    }
    probs = pr.problems()
    if probs:
        out["error"] = "; ".join(probs)
        return out
    img = pp.load_image(img_path.read_bytes())
    b64 = base64.b64encode(
        pp.to_jpeg_bytes(img, max_long_side=pr.max_side, quality=pr.jpeg_quality)
    ).decode()
    prompt = build_prompt(None, profile=pr.prompt_profile)
    messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    kw: dict = {
        "model": pr.model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": pr.max_tokens,
    }
    if pr.extra_body:
        kw["extra_body"] = pr.extra_body
    if pr.json_mode:
        kw["response_format"] = {"type": "json_object"}
    cl = OpenAI(
        base_url=pr.base_url,
        api_key=pr.api_key,
        timeout=OpenAITimeout(connect=10.0, read=45.0, write=15.0, pool=10.0),
        max_retries=0,
    )
    t0 = time.perf_counter()
    try:
        r = cl.chat.completions.create(**kw)
        out["status"] = 200
        out["latency_s"] = round(time.perf_counter() - t0, 2)
        u = getattr(r, "usage", None)
        out["tokens_in"] = getattr(u, "prompt_tokens", None)
        out["tokens_out"] = getattr(u, "completion_tokens", None)
        ch = (getattr(r, "choices", None) or [None])[0]
        if ch is None:
            out["error"] = "no choices"
            return out
        out["finish_reason"] = getattr(ch, "finish_reason", None)
        text = getattr(getattr(ch, "message", None), "content", None) or ""
        data = parse_json(text)
        raw = coerce(data if isinstance(data, dict) else {})
        out["json_ok"] = isinstance(data, dict)
        out["brand"] = raw.brand.value
        out["price"] = raw.prices[0].amount_text if raw.prices else None
    except Exception as e:
        out["latency_s"] = round(time.perf_counter() - t0, 2)
        out["status"] = getattr(e, "status_code", None)
        out["error"] = f"{type(e).__name__}: {str(e)[:220]}"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--en", type=Path, default=DEFAULT_EN)
    ap.add_argument("--hi", type=Path, default=DEFAULT_HI)
    ap.add_argument("--json", action="store_true", help="Emit JSON lines instead of table")
    args = ap.parse_args()

    provs = providers.load_providers()
    ads = [("en", args.en), ("hi", args.hi)]
    results = []
    for pr in provs:
        for label, path in ads:
            if not path.exists():
                results.append({"provider": pr.name, "model": pr.model, "ad": label, "error": f"missing {path}"})
                continue
            results.append(_probe_one(pr, label, path))

    if args.json:
        for row in results:
            print(json.dumps(row, ensure_ascii=False))
        return 0

    hdr = f"{'provider':18} {'ad':3} {'http':4} {'sec':>5} {'in':>5} {'out':>5} {'finish':8} {'json':5} {'brand':14} {'price':14} error"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(
            f"{str(r.get('provider')):18} {str(r.get('ad')):3} {str(r.get('status') or '-'):4} "
            f"{str(r.get('latency_s') or '-'):>5} {str(r.get('tokens_in') or '-'):>5} "
            f"{str(r.get('tokens_out') or '-'):>5} {str(r.get('finish_reason') or '-'):8} "
            f"{str(r.get('json_ok')):5} {str(r.get('brand') or '-')[:14]:14} "
            f"{str(r.get('price') or '-')[:14]:14} {r.get('error') or ''}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
