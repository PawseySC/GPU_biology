#!/usr/bin/env python3
"""Compare the same query predicted with different kernel settings.

  compare_runs.py --query ubiquitin --ref DIR_DEFAULT DIR_PYTORCH DIR_TRITON

Gates on the mean avg_plddt and mean ptm over all samples being close to the
reference run. Sample-1 CA-RMSD to the reference is printed for information only
(diffusion sampling is chaotic, so a bounded RMSD is not required).
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_outputs import ca_trace, kabsch_rmsd, load_atoms  # noqa: E402


def summarize(run, query):
    aggs = [json.loads(p.read_text()) for p in sorted((run / query).glob("seed_*/*_confidences_aggregated.json"))]
    if not aggs:
        raise SystemExit(f"no aggregated confidences under {run / query}")
    return statistics.mean(a["avg_plddt"] for a in aggs), statistics.mean(a["ptm"] for a in aggs), len(aggs)


def first_structure(run, query):
    files = sorted((run / query).glob("seed_*/*_sample_1_model.cif"))
    return ca_trace(load_atoms(files[0])) if files else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", required=True)
    ap.add_argument("--ref", required=True, type=Path)
    ap.add_argument("others", nargs="+", type=Path)
    ap.add_argument("--plddt-tol", type=float, default=5.0)
    ap.add_argument("--ptm-tol", type=float, default=0.1)
    args = ap.parse_args()

    ref_plddt, ref_ptm, n = summarize(args.ref, args.query)
    print(f"[INFO] {args.ref.name}: mean avg_plddt {ref_plddt:.2f}, mean ptm {ref_ptm:.3f} ({n} samples)")
    ref_ca = first_structure(args.ref, args.query)
    failed = False
    for run in args.others:
        plddt, ptm, n = summarize(run, args.query)
        ok = abs(plddt - ref_plddt) <= args.plddt_tol and abs(ptm - ref_ptm) <= args.ptm_tol
        failed |= not ok
        line = f"[{'PASS' if ok else 'FAIL'}] {run.name}: mean avg_plddt {plddt:.2f} ({plddt - ref_plddt:+.2f}), mean ptm {ptm:.3f} ({ptm - ref_ptm:+.3f}), {n} samples"
        try:
            ca = first_structure(run, args.query)
            if ca and ref_ca and len(ca) == len(ref_ca):
                line += f", sample-1 CA-RMSD to reference {kabsch_rmsd(ca, ref_ca):.2f} A (info)"
        except ImportError:
            pass
        print(line)
    print(f"RESULT: {'FAIL' if failed else 'PASS'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
