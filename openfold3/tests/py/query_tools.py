#!/usr/bin/env python3
"""Helpers for the OpenFold3 test jobs. Run inside the container.

  validate PATH [--expect-queries N] [--expect-invalid]
      Parse a query JSON with OpenFold3's own InferenceQuerySet model.
  make --count N --out PATH
      Write N single-chain protein queries of equal length (ubiquitin with one
      point mutation each), so every GPU gets comparable work.
  runner --devices N --out PATH
      Write a runner YAML with pl_trainer_args.devices = N.
"""
import argparse
import json
import sys
from pathlib import Path

UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


def cmd_validate(args):
    from openfold3.projects.of3_all_atom.config.inference_query_format import InferenceQuerySet

    try:
        query_set = InferenceQuerySet.from_json(args.path)
    except Exception as exc:
        if args.expect_invalid:
            print(f"rejected as expected: {type(exc).__name__}: {str(exc).splitlines()[0][:200]}")
            return 0
        print(f"INVALID: {type(exc).__name__}: {exc}")
        return 1
    n = len(query_set.queries)
    print(f"parsed {n} queries: {', '.join(query_set.queries)}")
    if args.expect_invalid:
        print("expected the query to be rejected, but it parsed")
        return 1
    if args.expect_queries is not None and n != args.expect_queries:
        print(f"expected {args.expect_queries} queries")
        return 1
    return 0


def cmd_make(args):
    queries = {}
    for k in range(args.count):
        pos = (k * 7) % len(UBIQUITIN)
        seq = UBIQUITIN[:pos] + ("G" if UBIQUITIN[pos] == "A" else "A") + UBIQUITIN[pos + 1 :]
        queries[f"{args.prefix}_{k:03d}"] = {"chains": [{"molecule_type": "protein", "chain_ids": "A", "sequence": seq}]}
    Path(args.out).write_text(json.dumps({"queries": queries}, indent=2) + "\n")
    print(f"wrote {args.count} queries to {args.out}")
    return 0


def cmd_runner(args):
    Path(args.out).write_text(f"pl_trainer_args:\n  devices: {args.devices}\n  num_nodes: 1\n")
    print(f"wrote runner yaml with devices={args.devices} to {args.out}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("validate")
    p.add_argument("path")
    p.add_argument("--expect-queries", type=int)
    p.add_argument("--expect-invalid", action="store_true")
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("make")
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prefix", default="ubq_variant")
    p.set_defaults(fn=cmd_make)
    p = sub.add_parser("runner")
    p.add_argument("--devices", type=int, required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_runner)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
