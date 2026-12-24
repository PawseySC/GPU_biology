#!/usr/bin/env python3
"""Validate AlphaFold artifacts and emit comparable per-stage timings."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nonempty(path):
    require(path.is_file() and path.stat().st_size > 0, f"Missing or empty: {path}")


def load_json(path):
    return json.loads(path.read_text())


def finite_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def check_pdb(path, lengths):
    residues = {}
    with path.open() as pdb:
        for line in pdb:
            if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                chain, residue = line[21], line[22:27]
                coords = [float(line[start:start + 8]) for start in (30, 38, 46)]
                require(all(map(math.isfinite, coords)), f"{path}: nonfinite coordinates")
                require(0 <= float(line[60:66]) <= 100, f"{path}: invalid CA B-factor")
                residues.setdefault(chain, set()).add(residue)
    require(sorted(map(len, residues.values())) == lengths, f"{path}: wrong chain lengths")


def check_msa(folder, sequences, db):
    nonempty(folder / "features.pkl")
    msas = folder / "msas"
    if len(sequences) == 1:
        directories = [msas]
        template_hits = "pdb_hits.hhr"
    else:
        chains = load_json(msas / "chain_id_map.json")
        require(Counter(chain["sequence"] for chain in chains.values()) == Counter(sequences),
                f"{msas}: chain map does not match FASTA")
        # Identical chains share the first chain's alignments.
        first_chains = {}
        for chain_id, chain in sorted(chains.items()):
            first_chains.setdefault(chain["sequence"], chain_id)
        directories = [msas / chain_id for chain_id in first_chains.values()]
        template_hits = "pdb_hits.sto"
    alignment = "small_bfd_hits.sto" if db == "reduced_dbs" else "bfd_uniref_hits.a3m"
    for directory in directories:
        for name in ("uniref90_hits.sto", "mgnify_hits.sto", alignment):
            nonempty(directory / name)
        # A template search with no hits can legitimately return an empty Stockholm file.
        require((directory / template_hits).is_file(), f"Missing {directory / template_hits}")
        if len(set(sequences)) > 1:
            nonempty(directory / "uniprot_hits.sto")


def check_prediction(folder, models, lengths, native, relax):
    ranking = load_json(folder / "ranking_debug.json")
    order = ranking["order"]
    require(len(order) == len(models) and set(order) == models, f"{folder}: wrong ranked models")
    multimer = len(lengths) > 1
    confidence = ranking["iptm+ptm" if multimer else "plddts"]
    require(set(confidence) == models, f"{folder}: wrong confidence keys")
    maximum = 1 if multimer else 100
    require(all(finite_number(value) and 0 <= value <= maximum for value in confidence.values()),
            f"{folder}: invalid ranking confidence")
    require(all(confidence[a] >= confidence[b] for a, b in zip(order, order[1:])),
            f"{folder}: wrong ranking order")
    relaxed = set(order[:1]) if relax == "best" else models if relax == "all" else set()
    require({p.stem for p in folder.glob("relaxed_*.pdb")} == {f"relaxed_{m}" for m in relaxed},
            f"{folder}: wrong set of relaxed structures")
    if native and relaxed:
        require(set(load_json(folder / "relax_metrics.json")) == relaxed,
                f"{folder}: wrong relaxation metrics")
    timing_groups = {
        "process_features": models,
        "predict_and_compile": models,
        "predict_benchmark": models,
    }
    if relaxed:
        timing_groups["relax"] = relaxed
    for rank, model in enumerate(order):
        nonempty(folder / f"result_{model}.pkl")
        unrelaxed = folder / f"unrelaxed_{model}.pdb"
        check_pdb(unrelaxed, lengths)
        source = folder / f"relaxed_{model}.pdb" if model in relaxed else unrelaxed
        if model in relaxed:
            check_pdb(source, lengths)
        ranked = folder / f"ranked_{rank}.pdb"
        require(ranked.read_bytes() == source.read_bytes(), f"{ranked}: wrong structure for rank")
        if native:
            for name in {unrelaxed.stem, source.stem, ranked.stem}:
                nonempty(folder / f"{name}.cif")
    return {group: [f"{group}_{m}" for m in sorted(ids)] for group, ids in timing_groups.items()}


def compare(current, baseline, tolerance, minimum):
    for key in ("schema", "workload"):
        require(current[key] == baseline[key], f"Incompatible baseline: {key} differs")
    old_metrics = baseline["seconds"]
    require(set(old_metrics) == set(current["seconds"]), "Incompatible baseline metric names")
    regressions = []
    for name, value in current["seconds"].items():
        old = old_metrics[name]
        require(finite_number(old) and old >= 0, f"Invalid baseline timing: {name}={old}")
        delta = value - old
        if delta > max(old * tolerance / 100, minimum):
            regressions.append(f"{name}: {old:.3f}s -> {value:.3f}s")
    require(not regressions, "Performance regression:\n  " + "\n  ".join(regressions))


def main(args):
    root = args.output
    fasta = args.fasta.read_bytes()
    sequences = ["".join(entry.splitlines()[1:]).strip()
                 for entry in fasta.decode().strip().split(">")[1:]]
    multimer = args.preset == "multimer"
    require(all(sequences) and (len(sequences) > 1 if multimer else len(sequences) == 1),
            "Expected one FASTA record for monomer or at least two for multimer")
    lengths = sorted(map(len, sequences))
    suffix = {"multimer": "_multimer_v3", "monomer_ptm": "_ptm"}.get(args.preset, "")
    models = {f"model_{i}{suffix}_pred_{j}" for i in range(1, 6) for j in range(args.replicates)}
    if args.case.startswith("split-"):
        stages = [("msa", True, False, "none"), ("predict", False, True, args.relax)]
    else:
        stages = [("native", True, True, args.relax)]
        if args.case == "native-monomer":
            stages.append(("reuse", True, True, "none"))

    metrics = {}
    for stage, msa, prediction, relax in stages:
        folder = root / stage / args.fasta.stem
        if msa:
            check_msa(folder, sequences, args.db)
        groups = {"features": ["features"]} if msa else {}
        if prediction:
            groups.update(check_prediction(folder, models, lengths, stage != "predict", relax))
        timings = load_json(folder / "timings.json")
        expected = {key for keys in groups.values() for key in keys}
        require(set(timings) == expected, f"{folder}: wrong timing keys")
        require(all(finite_number(v) and v >= 0 for v in timings.values()),
                f"{folder}: invalid timing value")
        wall = float((root / f"{stage}.seconds").read_text())
        require(math.isfinite(wall) and wall > 0, f"{stage}: invalid wall time")
        metrics[f"{stage}.wall"] = wall
        for group, keys in groups.items():
            metrics[f"{stage}.{group}"] = sum(timings[key] for key in keys)

    result = {
        "schema": 1,
        "workload": {
            "case": args.case, "fasta_sha256": hashlib.sha256(fasta).hexdigest(),
            "preset": args.preset, "db": args.db, "relax": args.relax,
            "relax_backend": "none" if args.relax == "none" else "gpu",
            "replicates": args.replicates,
            "cpus": args.cpus, "seed": args.seed, "max_template_date": args.max_template_date,
            **{name: (root / f"{name}.txt").read_text().strip()
               for name in ("cpu", "gpu", "references")},
        },
        "seconds": metrics,
    }
    require(all(name.strip() for name in (result["workload"]["cpu"], result["workload"]["gpu"])),
            "Missing CPU or GPU identity")
    (root / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.baseline:
        compare(result, load_json(args.baseline), args.tolerance_percent, args.min_delta_seconds)
    print(f"PASS: {args.case}; metrics: {root / 'metrics.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("case")
    parser.add_argument("fasta", type=Path)
    parser.add_argument("preset", choices=("monomer", "monomer_casp14", "monomer_ptm", "multimer"))
    parser.add_argument("db", choices=("reduced_dbs", "full_dbs"))
    parser.add_argument("relax", choices=("none", "best", "all"))
    parser.add_argument("replicates", type=int)
    parser.add_argument("cpus", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("max_template_date")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--tolerance-percent", type=float, default=20)
    parser.add_argument("--min-delta-seconds", type=float, default=1)
    options = parser.parse_args()
    try:
        require(math.isfinite(options.tolerance_percent) and options.tolerance_percent >= 0 and
                math.isfinite(options.min_delta_seconds) and options.min_delta_seconds >= 0,
                "Regression thresholds must be finite and nonnegative")
        main(options)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
