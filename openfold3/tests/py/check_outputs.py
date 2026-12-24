#!/usr/bin/env python3
"""Validate the output directory of `run_openfold predict` against the query JSON.

Checks (per query / seed / sample): file layout, structure parses, chain and
residue counts match the input, coordinates are finite and physically sane,
confidence JSONs are finite and in range, timing.json, summary.txt, optional
latent outputs, and optional CA-RMSD against a reference structure.

Exit status is 1 when any check FAILs. WARN never changes the exit status.
Uses the stdlib only, plus numpy (RMSD) and torch (latent files) when present.
"""
import argparse
import gzip
import json
import math
import re
import statistics
import sys
from pathlib import Path

TOKEN = re.compile(r"""'.*?'(?=\s|$)|".*?"(?=\s|$)|\S+""")

POLYMER_RESNAMES = set(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL "
    "UNK A C G U N DA DC DG DT DN".split()
)
# Heavy-atom counts for CCD codes used by the test inputs
CCD_HEAVY_ATOMS = {"ATP": 31, "NAG": 15, "ZN": 1, "MG": 1, "NA": 1, "CL": 1}

AGG_REQUIRED = ("avg_plddt", "ptm", "sample_ranking_score", "has_clash")
LATENT_KEYS = ("si_trunk", "zij_trunk", "atom_positions_predicted")


class Report:
    def __init__(self):
        self.counts = {"PASS": 0, "WARN": 0, "FAIL": 0}

    def add(self, level, name, detail=""):
        self.counts[level] += 1
        print(f"[{level}] {name}" + (f": {detail}" if detail else ""), flush=True)

    def passed(self, name, detail=""):
        self.add("PASS", name, detail)

    def warn(self, name, detail=""):
        self.add("WARN", name, detail)

    def fail(self, name, detail=""):
        self.add("FAIL", name, detail)

    def check(self, cond, name, detail=""):
        (self.passed if cond else self.fail)(name, detail)
        return cond


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def all_finite(x):
    if isinstance(x, list):
        return all(all_finite(v) for v in x)
    return finite(x)


# ----------------------------------------------------------------- structures
def read_text(path):
    path = str(path)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        return fh.read()


def _unquote(tok):
    if len(tok) > 1 and tok[0] in "'\"" and tok[-1] == tok[0]:
        tok = tok[1:-1]
    return "" if tok in (".", "?") else tok


def parse_cif_atoms(text):
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() != "loop_":
            i += 1
            continue
        j = i + 1
        cols = []
        while j < len(lines) and lines[j].startswith("_"):
            cols.append(lines[j].split()[0])
            j += 1
        if not cols or not cols[0].startswith("_atom_site."):
            i = j
            continue
        tokens = []
        while j < len(lines) and not lines[j].startswith(("_", "loop_", "#", "data_")):
            tokens.extend(TOKEN.findall(lines[j]))
            j += 1
        n = len(cols)
        if n == 0 or len(tokens) % n:
            raise ValueError("malformed _atom_site loop")
        idx = {c.split(".", 1)[1]: k for k, c in enumerate(cols)}

        def get(row, *names):
            for nm in names:
                if nm in idx:
                    return _unquote(row[idx[nm]])
            return ""

        atoms, model = [], None
        for k in range(0, len(tokens), n):
            row = tokens[k : k + n]
            m = get(row, "pdbx_PDB_model_num")
            model = m if model is None else model
            if m != model:
                break
            atoms.append(
                {
                    "group": get(row, "group_PDB"),
                    "name": get(row, "auth_atom_id", "label_atom_id"),
                    "resname": get(row, "auth_comp_id", "label_comp_id"),
                    "chain": get(row, "auth_asym_id", "label_asym_id"),
                    "seq": get(row, "auth_seq_id", "label_seq_id"),
                    "icode": get(row, "pdbx_PDB_ins_code"),
                    "altloc": get(row, "label_alt_id"),
                    "element": get(row, "type_symbol").upper(),
                    "xyz": tuple(float(get(row, c)) for c in ("Cartn_x", "Cartn_y", "Cartn_z")),
                    "b": float(get(row, "B_iso_or_equiv") or "nan"),
                }
            )
        return atoms
    raise ValueError("no _atom_site loop found")


def parse_pdb_atoms(text):
    atoms = []
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM", "HETATM")):
            continue
        name = line[12:16].strip()
        atoms.append(
            {
                "group": line[:6].strip(),
                "name": name,
                "resname": line[17:20].strip(),
                "chain": line[21].strip(),
                "seq": line[22:26].strip(),
                "icode": line[26].strip(),
                "altloc": line[16].strip(),
                "element": (line[76:78].strip() or name[:1]).upper(),
                "xyz": (float(line[30:38]), float(line[38:46]), float(line[46:54])),
                "b": float(line[60:66]) if line[60:66].strip() else float("nan"),
            }
        )
    return atoms


def load_atoms(path):
    text = read_text(path)
    if str(path).endswith(".pdb"):
        return parse_pdb_atoms(text)
    return parse_cif_atoms(text)


def is_heavy(a):
    return a["element"] not in ("H", "D")


def summarize_chains(atoms):
    chains = {}
    for a in atoms:
        c = chains.setdefault(
            a["chain"], {"n_res": 0, "resnames": [], "last": None, "n_atoms": 0, "n_heavy": 0, "hetero": True}
        )
        key = (a["seq"], a["icode"], a["resname"])
        if key != c["last"]:
            c["n_res"] += 1
            c["resnames"].append(a["resname"])
            c["last"] = key
        c["n_atoms"] += 1
        c["n_heavy"] += is_heavy(a)
        c["hetero"] = c["hetero"] and a["group"] == "HETATM"
    for c in chains.values():
        c["kind"] = (
            "ligand"
            if c["hetero"] or (c["n_res"] == 1 and c["resnames"][0] not in POLYMER_RESNAMES)
            else "polymer"
        )
    return chains


def ca_trace(atoms, chain=None):
    """First CA of each residue (ATOM records only, first altloc), in file order."""
    out, seen = [], set()
    for a in atoms:
        if a["group"] != "ATOM" or a["name"] != "CA" or (chain and a["chain"] != chain):
            continue
        if a["altloc"] not in ("", "A"):
            continue
        key = (a["chain"], a["seq"], a["icode"])
        if key not in seen:
            seen.add(key)
            out.append(a["xyz"])
    return out


def dist(p, q):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(p, q)))


def kabsch_rmsd(P, Q):
    import numpy as np

    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    P = P - P.mean(0)
    Q = Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.sqrt(((P @ R.T - Q) ** 2).sum(1).mean()))


# --------------------------------------------------------------- expectations
def ligand_heavy_atoms(chain):
    if "ccd_codes" in chain:
        codes = chain["ccd_codes"]
        codes = [codes] if isinstance(codes, str) else codes
        counts = [CCD_HEAVY_ATOMS.get(c) for c in codes]
        return None if None in counts else sum(counts)
    try:
        from rdkit import Chem

        return Chem.MolFromSmiles(chain["smiles"]).GetNumHeavyAtoms()
    except Exception:
        return None


def expected_chains(query):
    out = []
    for ch in query["chains"]:
        ids = ch["chain_ids"]
        for _ in [ids] if isinstance(ids, str) else ids:
            if ch["molecule_type"] == "ligand":
                out.append({"kind": "ligand", "n_res": 1, "n_heavy": ligand_heavy_atoms(ch)})
            else:
                out.append({"kind": "polymer", "n_res": len(ch["sequence"]), "n_heavy": None})
    return out


# ------------------------------------------------------------------- checkers
def check_structure(path, expect, rep, label):
    """Returns (atoms, ok)."""
    try:
        atoms = load_atoms(path)
    except Exception as exc:
        rep.fail(f"{label}: structure parses", f"{path.name}: {exc}")
        return None, False
    ok = True
    if not atoms:
        rep.fail(f"{label}: structure has atoms", path.name)
        return None, False

    coords = [c for a in atoms for c in a["xyz"]]
    if not all(math.isfinite(c) for c in coords) or max(abs(c) for c in coords) > 1e4:
        rep.fail(f"{label}: coordinates finite and bounded")
        ok = False
    spread = max(statistics.pstdev([a["xyz"][k] for a in atoms]) for k in range(3))
    if spread < 1.0:
        rep.fail(f"{label}: coordinates not collapsed", f"max axis stdev {spread:.3f} A")
        ok = False

    chains = summarize_chains(atoms)
    obs_poly = sorted(c["n_res"] for c in chains.values() if c["kind"] == "polymer")
    exp_poly = sorted(e["n_res"] for e in expect if e["kind"] == "polymer")
    obs_lig = [c for c in chains.values() if c["kind"] == "ligand"]
    exp_lig = [e for e in expect if e["kind"] == "ligand"]
    if len(chains) != len(expect):
        rep.fail(f"{label}: chain count", f"expected {len(expect)}, got {len(chains)} {sorted(chains)}")
        ok = False
    if obs_poly != exp_poly:
        rep.fail(f"{label}: polymer residue counts", f"expected {exp_poly}, got {obs_poly}")
        ok = False
    if len(obs_lig) != len(exp_lig):
        rep.fail(f"{label}: ligand chain count", f"expected {len(exp_lig)}, got {len(obs_lig)}")
        ok = False
    else:
        exp_h = sorted(e["n_heavy"] for e in exp_lig if e["n_heavy"] is not None)
        obs_h = sorted(c["n_heavy"] for c in obs_lig)
        if len(exp_h) == len(exp_lig) and exp_h != obs_h:
            rep.warn(f"{label}: ligand heavy atoms", f"expected {exp_h}, got {obs_h}")

    bvals = [a["b"] for a in atoms]
    if not all(math.isfinite(b) and 0.0 <= b <= 100.0 for b in bvals):
        rep.warn(f"{label}: B-factor (pLDDT) column in [0, 100]")

    for cid, c in chains.items():
        if c["kind"] != "polymer":
            continue
        trace = ca_trace(atoms, cid)
        lo, hi = 3.6, 4.0
        if not trace:  # nucleic acid: sugar C4' spacing
            trace = [a["xyz"] for a in atoms if a["chain"] == cid and a["name"] == "C4'"]
            lo, hi = 4.0, 8.0
        if len(trace) < 3:
            continue
        step = statistics.median(dist(p, q) for p, q in zip(trace, trace[1:]))
        if not lo <= step <= hi:
            rep.fail(f"{label}: chain {cid} consecutive backbone distance", f"median {step:.2f} A not in [{lo}, {hi}]")
            ok = False
    return atoms, ok


def check_confidences(prefix, n_atoms, n_chains, full, rep, label):
    ok = True
    agg_path = Path(f"{prefix}_confidences_aggregated.json")
    if not agg_path.is_file() or agg_path.stat().st_size == 0:
        rep.fail(f"{label}: aggregated confidences present", agg_path.name)
        return None, False
    agg = json.loads(agg_path.read_text())
    for key in AGG_REQUIRED:
        v = agg.get(key)
        if key == "has_clash":
            good = isinstance(v, bool) or finite(v)
        else:
            good = finite(v)
        if not good:
            rep.fail(f"{label}: aggregated '{key}' finite", repr(v))
            ok = False
    if finite(agg.get("avg_plddt")) and not 0 <= agg["avg_plddt"] <= 100:
        rep.fail(f"{label}: avg_plddt in [0, 100]", repr(agg["avg_plddt"]))
        ok = False
    if finite(agg.get("ptm")) and not 0 <= agg["ptm"] <= 1:
        rep.fail(f"{label}: ptm in [0, 1]", repr(agg["ptm"]))
        ok = False
    if n_chains > 1:
        v = agg.get("iptm")
        if not (finite(v) and 0 <= v <= 1):
            rep.warn(f"{label}: iptm finite in [0, 1] for multi-chain query", repr(v))

    full_path = Path(f"{prefix}_confidences.json")
    if not full:
        if full_path.exists():
            rep.fail(f"{label}: full confidences suppressed", f"{full_path.name} exists")
            ok = False
        return agg, ok
    if not full_path.is_file() or full_path.stat().st_size == 0:
        rep.fail(f"{label}: full confidences present", full_path.name)
        return agg, False
    conf = json.loads(full_path.read_text())
    for key in ("plddt", "pae"):
        if key not in conf or not all_finite(conf[key]):
            rep.fail(f"{label}: '{key}' present and finite")
            ok = False
    if "pde" not in conf or not all_finite(conf["pde"]):
        rep.warn(f"{label}: 'pde' present and finite")
    pae = conf.get("pae")
    if isinstance(pae, list) and pae and (not isinstance(pae[0], list) or len(pae) != len(pae[0])):
        rep.fail(f"{label}: pae is a square matrix")
        ok = False
    if isinstance(conf.get("plddt"), list) and n_atoms is not None and len(conf["plddt"]) != n_atoms:
        rep.warn(f"{label}: plddt length vs atoms", f"{len(conf['plddt'])} vs {n_atoms}")
    return agg, ok


def check_latent(path, rep, label):
    if not path.is_file() or path.stat().st_size == 0:
        rep.fail(f"{label}: latent output present", path.name)
        return
    try:
        import torch
    except Exception:
        rep.warn(f"{label}: latent output keys", "torch not importable, only existence checked")
        return
    try:
        data = torch.load(path, map_location="cpu")
        missing = [k for k in LATENT_KEYS if k not in data]
        if missing:
            rep.fail(f"{label}: latent output keys", f"missing {missing}")
        else:
            rep.passed(f"{label}: latent output keys", ", ".join(LATENT_KEYS))
    except Exception as exc:
        rep.fail(f"{label}: latent output loads", str(exc))


def check_timing(path, rep, label):
    if not path.is_file():
        rep.warn(f"{label}: timing.json present")
        return None
    try:
        t = json.loads(path.read_text()).get("runtime_s")
    except Exception:
        t = None
    if not (finite(t) and t > 0):
        rep.warn(f"{label}: timing.json runtime_s positive", repr(t))
        return None
    return t


def check_summary(out, n_batches, rep):
    """summary.txt counts one entry per (query, seed) prediction batch."""
    path = out / "summary.txt"
    if not path.is_file():
        rep.fail("summary.txt written by rank 0")
        return
    text = path.read_text()

    def grab(label):
        m = re.search(rf"{label}:\s*(\d+)", text)
        return int(m.group(1)) if m else None

    total, ok, bad = grab("Total Queries Processed"), grab("Successful Queries"), grab("Failed Queries")
    rep.check(
        "COMPLETE" in text and total == n_batches and ok == n_batches and bad == 0,
        "summary.txt: all queries succeeded",
        f"total={total} successful={ok} failed={bad} expected={n_batches} (queries x seeds)",
    )


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="predict --output-dir")
    ap.add_argument("--query-json", required=True, type=Path)
    ap.add_argument("--num-seeds", type=int, default=1)
    ap.add_argument("--num-samples", type=int, default=5, help="diffusion samples per seed")
    ap.add_argument("--format", default="cif", choices=("cif", "pdb", "cif.gz"))
    ap.add_argument("--no-full-confidences", action="store_true")
    ap.add_argument("--expect-latent", action="store_true")
    ap.add_argument("--ref-cif", type=Path, help="reference structure for CA-RMSD (single-query runs)")
    ap.add_argument("--ref-chain", default="A")
    ap.add_argument("--max-rmsd", type=float, default=2.5, help="gate on mean CA-RMSD over all samples (A)")
    ap.add_argument("--min-plddt", type=float, default=60.0)
    ap.add_argument("--min-ptm", type=float, default=0.4)
    args = ap.parse_args()

    rep = Report()
    queries = json.loads(args.query_json.read_text())["queries"]
    out = args.out
    if not rep.check(out.is_dir(), "output directory exists", str(out)):
        return 1
    check_summary(out, len(queries) * args.num_seeds, rep)
    for meta in ("experiment_config.json", "model_config.json", "inference_query_set.json"):
        if not (out / meta).is_file():
            rep.warn(f"{meta} written at output root")

    runtimes, per_query_aggs = [], {}
    for name, query in queries.items():
        expect = expected_chains(query)
        qdir = out / name
        if not rep.check(qdir.is_dir(), f"{name}: query directory exists"):
            continue
        seed_dirs = sorted(qdir.glob("seed_*"))
        rep.check(len(seed_dirs) == args.num_seeds, f"{name}: seed directories", f"expected {args.num_seeds}, got {len(seed_dirs)}")
        structures = sorted(qdir.glob(f"seed_*/*_model.{args.format}"))
        rep.check(
            len(structures) == args.num_seeds * args.num_samples,
            f"{name}: structure files (*.{args.format})",
            f"expected {args.num_seeds * args.num_samples}, got {len(structures)}",
        )
        sample_rmsd, aggs = [], []
        for sdir in seed_dirs:
            seed = sdir.name[len("seed_") :]
            runtimes_t = check_timing(sdir / "timing.json", rep, f"{name}/{sdir.name}")
            if runtimes_t:
                runtimes.append(runtimes_t)
            if args.expect_latent:
                check_latent(sdir / f"{name}_seed_{seed}_latent_output.pt", rep, f"{name}/{sdir.name}")
            for i in range(1, args.num_samples + 1):
                prefix = sdir / f"{name}_seed_{seed}_sample_{i}"
                label = f"{name}/{sdir.name}/sample_{i}"
                spath = Path(f"{prefix}_model.{args.format}")
                if not spath.is_file() or spath.stat().st_size == 0:
                    rep.fail(f"{label}: structure present and non-empty", spath.name)
                    continue
                atoms, s_ok = check_structure(spath, expect, rep, label)
                agg, c_ok = check_confidences(
                    prefix, len(atoms) if atoms else None, len(expect), not args.no_full_confidences, rep, label
                )
                if agg:
                    aggs.append(agg)
                if s_ok and c_ok:
                    rep.passed(label, f"{len(atoms)} atoms, avg_plddt={agg['avg_plddt']:.1f}, ptm={agg['ptm']:.3f}")
                if args.ref_cif and atoms and len(queries) == 1:
                    ref = ca_trace(load_atoms(args.ref_cif), args.ref_chain)
                    chains = summarize_chains(atoms)
                    pred = ca_trace(atoms, next((k for k, c in chains.items() if c["kind"] == "polymer"), None))
                    if len(ref) != len(pred):
                        rep.fail(f"{label}: CA count vs reference", f"{len(pred)} vs {len(ref)}")
                    else:
                        sample_rmsd.append(kabsch_rmsd(pred, ref))
        per_query_aggs[name] = aggs

        if args.ref_cif and len(queries) == 1:
            try:
                if sample_rmsd:
                    mean_r = statistics.mean(sample_rmsd)
                    rep.check(
                        mean_r <= args.max_rmsd,
                        f"{name}: mean CA-RMSD vs {args.ref_cif.name}",
                        f"mean {mean_r:.2f} A (limit {args.max_rmsd}), best {min(sample_rmsd):.2f}, worst {max(sample_rmsd):.2f}, n={len(sample_rmsd)}",
                    )
                else:
                    rep.fail(f"{name}: CA-RMSD computed")
            except ImportError:
                rep.fail(f"{name}: CA-RMSD computed", "numpy not importable")
            if aggs:
                mp = statistics.mean(a["avg_plddt"] for a in aggs if finite(a.get("avg_plddt")))
                mt = statistics.mean(a["ptm"] for a in aggs if finite(a.get("ptm")))
                rep.check(mp >= args.min_plddt, f"{name}: mean avg_plddt", f"{mp:.1f} (min {args.min_plddt})")
                rep.check(mt >= args.min_ptm, f"{name}: mean ptm", f"{mt:.3f} (min {args.min_ptm})")

    if runtimes:
        print(f"[INFO] runtime_s per seed: min {min(runtimes):.1f}, mean {statistics.mean(runtimes):.1f}, max {max(runtimes):.1f}")
    c = rep.counts
    verdict = "FAIL" if c["FAIL"] else "PASS"
    print(f"RESULT: {verdict} ({c['PASS']} pass, {c['WARN']} warn, {c['FAIL']} fail)")
    return 1 if c["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
