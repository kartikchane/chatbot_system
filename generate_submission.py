#!/usr/bin/env python3
"""
Generate submission.jsonl: runs composer.compose() offline over the 30
canonical (merchant, trigger[, customer]) test pairs from the expanded
dataset, exactly as the bot would compose them via /v1/tick.

Usage:
    python generate_submission.py --dataset /path/to/dataset/expanded --out submission.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import composer


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="path to dataset/expanded")
    ap.add_argument("--out", default="submission.jsonl")
    args = ap.parse_args()

    root = Path(args.dataset)
    test_pairs = load_json(root / "test_pairs.json")["pairs"]

    categories_cache: dict[str, dict] = {}

    lines = []
    for pair in test_pairs:
        test_id = pair["test_id"]
        trigger = load_json(root / "triggers" / f"{pair['trigger_id']}.json")
        merchant = load_json(root / "merchants" / f"{pair['merchant_id']}.json")
        cat_slug = merchant["category_slug"]
        if cat_slug not in categories_cache:
            categories_cache[cat_slug] = load_json(root / "categories" / f"{cat_slug}.json")
        category = categories_cache[cat_slug]

        customer = None
        cust_id = pair.get("customer_id")
        if cust_id:
            customer = load_json(root / "customers" / f"{cust_id}.json")

        composed = composer.compose(category, merchant, trigger, customer)
        lines.append({
            "test_id": test_id,
            "body": composed["body"],
            "cta": composed["cta"],
            "send_as": composed["send_as"],
            "suppression_key": composed["suppression_key"],
            "rationale": composed["rationale"],
        })
        print(f"{test_id} [{trigger['kind']}] -> {composed['body'][:90]}")

    with open(args.out, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(lines)} lines to {args.out}")


if __name__ == "__main__":
    main()
