#!/usr/bin/env python3
"""Decide whether one `run_openfold predict` run really ran predictions on N GPUs.

Primary evidence comes from py/of3_gpu_probe.py, a passive Lightning callback that
runs in every rank. For every predict batch it records the query, whether the batch
was real work or padding, whether the model returned an output, the device of the
model, the input batch and the predicted coordinates, the GPU's physical identity
(PCI address, UUID or node GPU id), the peak GPU memory allocated during the batch
and the wall-clock window.

PASS          the probe shows N ranks with world size N on N distinct physical GPUs,
              at least min(N, queries x seeds) distinct GPUs each produced a real
              prediction whose coordinates were computed on that GPU, and every
              query was predicted.
FAIL          the evidence contradicts multi-GPU use: wrong world size, two ranks on
              one GPU, model or outputs not on the rank's GPU, a prediction that
              errored, or a complete probe record (every rank started and finished)
              that shows too few GPUs doing real predictions or a query never
              predicted.
INCONCLUSIVE  probe data is missing or incomplete, so predictions cannot be tied to
              each expected GPU. Rank start-up alone (Lightning's 'Initializing
              distributed' lines) is never accepted as proof.

The Lightning log and the rocm-smi samples from gpu_monitor.sh are corroboration
only: they can add a FAIL (log world size != N) or a WARN, never a PASS.
Exit status: 0 PASS, 1 FAIL, 2 INCONCLUSIVE.
"""
import argparse
import json
import re
import sys
from pathlib import Path

MIB = 2**20
KEY_KINDS = ("pci", "uuid", "node_gpu_id", "local")


class Verdict:
    def __init__(self):
        self.fails, self.unknowns = [], []

    def ok(self, msg):
        print(f"[PASS] {msg}")

    def bad(self, msg):
        print(f"[FAIL] {msg}")
        self.fails.append(msg)

    def unknown(self, msg):
        print(f"[INCONCLUSIVE] {msg}")
        self.unknowns.append(msg)

    @staticmethod
    def warn(msg):
        print(f"[WARN] {msg}")

    @staticmethod
    def info(msg):
        print(f"[INFO] {msg}")

    @property
    def result(self):
        return "FAIL" if self.fails else "INCONCLUSIVE" if self.unknowns else "PASS"


# ------------------------------------------------------------------ probe data
def load_probe(d):
    recs = []
    for p in sorted(Path(d).glob("*.jsonl")) if Path(d).is_dir() else []:
        for line in p.read_text(errors="replace").splitlines():
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # truncated last line after a crash
    return recs


def valid_uuid(u):
    s = str(u or "").lower().replace("gpu-", "")
    return bool(s) and any(c not in "0-" for c in s)


def gpu_key(gpu, kind):
    host = gpu.get("hostname", "?")
    if kind == "pci" and gpu.get("pci"):
        return f"{host}/pci {gpu['pci']}"
    if kind == "uuid" and valid_uuid(gpu.get("uuid")):
        return f"uuid {gpu['uuid']}"
    if kind == "node_gpu_id" and gpu.get("node_gpu_id") not in (None, ""):
        return f"{host}/gpu {gpu['node_gpu_id']}"
    if kind == "local" and gpu.get("index") is not None:
        return f"{host}/cuda:{gpu['index']}"
    return None


def is_cuda(dev):
    return isinstance(dev, str) and dev.startswith("cuda")


def norm_pci(s):
    m = re.match(r"^(?:([0-9a-f]{4,8}):)?([0-9a-f]{2}):([0-9a-f]{2})(?:\.[0-7])?$", str(s).strip().lower())
    return f"{int(m.group(1) or '0', 16):04x}:{m.group(2)}:{m.group(3)}" if m else None


def max_gpu_concurrency(windows):
    """windows: [(key, t0, t1)] -> max number of distinct GPUs busy at the same instant."""
    events = sorted([(t0, 1, k) for k, t0, _ in windows] + [(t1, -1, k) for k, _, t1 in windows],
                    key=lambda e: (e[0], e[1]))
    active, peak = {}, 0
    for _, d, k in events:
        active[k] = active.get(k, 0) + d
        peak = max(peak, sum(1 for c in active.values() if c > 0))
    return peak


# ------------------------------------------------------------- rocm-smi data
def to_float(v):
    try:
        return float(re.sub(r"[^0-9.eE+-]", "", str(v)))
    except ValueError:
        return None


def parse_monitor(path):
    """{card: {"pci": str|None, "samples": [(vram_used_bytes|None, use_pct|None)]}}"""
    cards = {}
    for block in re.split(r"^### .*$", Path(path).read_text(errors="replace"), flags=re.M):
        lo, hi = block.find("{"), block.rfind("}")
        if lo < 0 or hi < lo:
            continue
        try:
            data = json.loads(block[lo : hi + 1])
        except json.JSONDecodeError:
            continue
        for card, fields in data.items():
            if not card.startswith("card") or not isinstance(fields, dict):
                continue
            c = cards.setdefault(card, {"pci": None, "samples": []})
            used = pct = None
            for key, val in fields.items():
                k = key.lower()
                if "vram" in k and "used" in k:
                    used = to_float(val)
                elif k.startswith("gpu use"):
                    pct = to_float(val)
                elif "pci bus" in k:
                    c["pci"] = norm_pci(val) or c["pci"]
            c["samples"].append((used, pct))
    return cards


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe-dir", required=True, help="OF3_PROBE_DIR used for the run")
    ap.add_argument("--query-json", required=True)
    ap.add_argument("--ngpus", type=int, required=True, help="devices (ranks) requested for the run")
    ap.add_argument("--num-seeds", type=int, default=1)
    ap.add_argument("--log", help="combined stdout/stderr of the run")
    ap.add_argument("--monitor", help="file written by gpu_monitor.sh")
    ap.add_argument("--label", default="run")
    ap.add_argument("--verdict-file", help="append a one-line verdict here")
    args = ap.parse_args()

    v = Verdict()
    n = args.ngpus
    queries = list(json.loads(Path(args.query_json).read_text())["queries"])
    items = len(queries) * args.num_seeds
    want = min(n, items)
    print(f"[INFO] {len(queries)} queries x {args.num_seeds} seed(s) = {items} predictions on {n} devices; "
          f"real predictions expected on {want} distinct GPU(s)")
    summary = {}

    # ---- Lightning log: start-up only, never proof of predictions
    if args.log and Path(args.log).is_file():
        log = Path(args.log).read_text(errors="replace")
        members = re.findall(r"Initializing distributed: GLOBAL_RANK: (\d+), MEMBER: (\d+)/(\d+)", log)
        worlds = sorted({int(w) for _, _, w in members})
        if members and worlds != [n]:
            v.bad(f"Lightning log reports world size {worlds}, expected {n}")
        elif members:
            v.info(f"Lightning log: ranks {sorted({int(r) for r, _, _ in members})} initialised with world size {n} "
                   "(start-up only; not counted as evidence)")
        else:
            v.info("Lightning log has no 'Initializing distributed' lines")
        if "probe not installed" in log:
            v.warn("the log says the GPU probe could not be installed")

    # ---- probe
    recs = load_probe(args.probe_dir)
    if not recs:
        v.unknown(f"no probe records in {args.probe_dir}: predictions cannot be tied to GPUs")
        return finish(v, args, summary)

    for e in [r for r in recs if r.get("event") == "probe_error"][:5]:
        v.warn(f"probe error on rank {e.get('rank')}: {e.get('error')}")

    starts = {}
    for r in recs:
        if r.get("event") == "start":
            starts.setdefault(int(r["global_rank"]), []).append(r)
    ends = {int(r["rank"]) for r in recs if r.get("event") == "end" and r.get("rank") is not None}
    batches = [r for r in recs if r.get("event") == "batch"]

    worlds = sorted({int(s["world_size"]) for ss in starts.values() for s in ss})
    if worlds and worlds != [n]:
        v.bad(f"probe: ranks report world size {worlds}, expected {n}")
    for rank, ss in sorted(starts.items()):
        if len(ss) > 1:
            v.bad(f"probe: global rank {rank} was started by {len(ss)} processes (ranks did not join one job)")
    extra = sorted(set(starts) - set(range(n)))
    if extra:
        v.bad(f"probe: unexpected global ranks {extra} for {n} devices")
    missing = sorted(set(range(n)) - set(starts))
    if missing:
        v.unknown(f"probe: no start record from ranks {missing}; cannot tie them to a GPU")
    unfinished = sorted(set(range(n)) - ends)
    complete = not missing and not unfinished
    if unfinished and not missing:
        v.warn(f"probe: ranks {unfinished} did not record the end of prediction")

    rank_gpu = {rank: ss[0]["gpu"] for rank, ss in starts.items()}
    for rank, gpu in sorted(rank_gpu.items()):
        if gpu.get("type") != "cuda":
            v.bad(f"rank {rank}: model on {gpu.get('device')}, not on a GPU")
    backends = sorted({str(ss[0].get("dist_backend")) for ss in starts.values()})
    envs = sorted({str(ss[0].get("cluster_environment")) for ss in starts.values()})
    v.info(f"distributed backend {backends}, cluster environment {envs}")

    # Physical GPU identity: strongest identifier every rank reported
    cuda_ranks = {r: g for r, g in rank_gpu.items() if g.get("type") == "cuda"}
    kind = next((k for k in KEY_KINDS if cuda_ranks and all(gpu_key(g, k) for g in cuda_ranks.values())), None)
    key_of = {r: gpu_key(g, kind) for r, g in cuda_ranks.items()} if kind else {}
    if cuda_ranks and kind is None:
        v.unknown("probe: no GPU identifier is available for every rank")
    elif kind == "local":
        vis = {json.dumps([g.get(x) for x in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")])
               for g in cuda_ranks.values()}
        if len(vis) > 1:
            v.unknown("probe: GPUs identified by local index only and ranks see different device lists; "
                      "distinct physical GPUs cannot be proven")
            key_of = {}
        else:
            v.info("GPUs identified by local device index (all ranks see the same device list)")
    by_key = {}
    for r, k in key_of.items():
        by_key.setdefault(k, []).append(r)
    for k, rs in sorted(by_key.items()):
        if len(rs) > 1:
            v.bad(f"ranks {sorted(rs)} all ran on the same GPU ({k})")
    if kind and len(by_key) == len(key_of) == n:
        v.ok(f"{n} ranks on {n} distinct GPUs (identified by {kind})")

    # ---- predictions
    per_rank = {r: {"real": [], "padding": 0, "peak": 0, "queries": []} for r in range(n)}
    confirmed, unconfirmed, windows = [], [], []
    seen = {}
    for b in batches:
        rank = b.get("rank")
        qs = ",".join(b.get("query_ids") or []) or "?"
        pr = per_rank.setdefault(rank, {"real": [], "padding": 0, "peak": 0, "queries": []})
        if b.get("repeated"):
            pr["padding"] += 1
            continue
        if b.get("valid") is False:
            v.bad(f"rank {rank}: query {qs} could not be featurised (valid_sample=False)")
            continue
        if not b.get("has_output"):
            v.bad(f"rank {rank}: query {qs} returned no output (predict_step error, see predict_err_rank{rank}.log)")
            continue
        mdev, odev, bdev = b.get("model_device"), b.get("output_device"), b.get("batch_device")
        rdev = (rank_gpu.get(rank) or {}).get("device")
        if not is_cuda(mdev) or (odev is not None and not is_cuda(odev)):
            v.bad(f"rank {rank}: query {qs} ran with model on {mdev}, coordinates on {odev}")
            continue
        if (odev is not None and odev != mdev) or (bdev is not None and bdev != mdev) or (rdev and rdev != mdev):
            v.bad(f"rank {rank}: query {qs} devices disagree (rank {rdev}, model {mdev}, batch {bdev}, coordinates {odev})")
            continue
        if odev is None or rank not in key_of:
            unconfirmed.append(f"rank {rank} query {qs}")
            continue
        delta = None
        if b.get("peak_alloc_bytes") is not None and b.get("alloc_before_bytes") is not None:
            delta = b["peak_alloc_bytes"] - b["alloc_before_bytes"]
            if delta <= 0:
                v.warn(f"rank {rank}: query {qs} allocated no GPU memory during the batch")
        confirmed.append(b)
        pr["real"].append(b)
        pr["peak"] = max(pr["peak"], b.get("peak_alloc_bytes") or 0)
        pr["queries"].append(qs)
        windows.append((key_of[rank], b["t_start"], b["t_end"]))
        for q, s in zip(b.get("query_ids") or [], b.get("seeds") or [None] * len(b.get("query_ids") or [])):
            seen.setdefault((q, s), set()).add(rank)
    if unconfirmed:
        v.unknown(f"{len(unconfirmed)} prediction(s) could not be tied to a GPU: {', '.join(unconfirmed[:4])}")

    t_ref = min([b["t_start"] for b in confirmed] or [0])
    print()
    print(f"{'rank':>4}  {'device':<8} {'GPU id':<32} {'real':>4} {'pad':>4} {'peak MiB':>9}  {'busy (s)':<15} queries")
    for rank in sorted(r for r in per_rank if r is not None):
        pr, gpu = per_rank[rank], rank_gpu.get(rank, {})
        win = f"{min(b['t_start'] for b in pr['real']) - t_ref:.0f}-{max(b['t_end'] for b in pr['real']) - t_ref:.0f}" if pr["real"] else "-"
        print(f"{rank:>4}  {str(gpu.get('device', '?')):<8} {str(key_of.get(rank, '?')):<32} {len(pr['real']):>4} "
              f"{pr['padding']:>4} {pr['peak'] / MIB:>9.0f}  {win:<15} {' '.join(pr['queries'])}")
    print()

    used = sorted({key_of[b["rank"]] for b in confirmed})
    pad_only = sorted(r for r, pr in per_rank.items() if r is not None and not pr["real"] and pr["padding"])
    if pad_only and want < n:
        v.info(f"ranks {pad_only} only received padding (expected: {items} predictions < {n} GPUs)")
    if len(used) >= want:
        v.ok(f"{len(used)} distinct GPU(s) produced real predictions (needed {want})")
    elif complete and not unconfirmed:
        idle = sorted(r for r in range(n) if not per_rank[r]["real"])
        v.bad(f"only {len(used)} distinct GPU(s) produced real predictions (needed {want}); ranks without real work: {idle}")
    else:
        v.unknown(f"only {len(used)} GPU(s) confirmed so far (needed {want}) and the probe record is incomplete")

    missing_q = [q for q in queries if len({s for (qq, s) in seen if qq == q}) < args.num_seeds]
    unknown_q = sorted({q for (q, _) in seen} - set(queries))
    if unknown_q:
        v.warn(f"predictions for queries not in {Path(args.query_json).name}: {unknown_q[:5]}")
    dup = sorted(f"{q}/seed {s}" for (q, s), rs in seen.items() if len(rs) > 1)
    if dup:
        v.warn(f"predicted on more than one rank: {dup[:5]}")
    if not missing_q:
        v.ok(f"every query was predicted on a GPU ({len(confirmed)} real predictions)")
    elif complete and not unconfirmed:
        v.bad(f"queries never predicted on a GPU: {missing_q[:8]}")
    else:
        v.unknown(f"queries without a confirmed GPU prediction: {missing_q[:8]}")

    conc = max_gpu_concurrency(windows)
    if want >= 2 and used:
        msg = f"up to {conc} GPUs were running predictions at the same time"
        (v.info if conc >= 2 else v.warn)(msg + ("" if conc >= 2 else " (GPUs worked one after another)"))
    summary.update(used=used, conc=conc, items=items)

    # ---- rocm-smi corroboration (never decides the verdict)
    if args.monitor and Path(args.monitor).is_file():
        cards = parse_monitor(args.monitor)
        by_pci = {c["pci"]: (name, c) for name, c in cards.items() if c["pci"]}
        if not cards:
            v.info("rocm-smi: no parseable samples")
        elif kind != "pci" or not by_pci:
            v.info(f"rocm-smi: {len(cards)} cards sampled but they cannot be matched to the ranks' GPUs "
                   "(needs PCI addresses on both sides); not used")
        else:
            for rank, k in sorted(key_of.items()):
                pci = rank_gpu[rank].get("pci")
                if pci not in by_pci:
                    v.warn(f"rocm-smi: no card with PCI {pci} (rank {rank})")
                    continue
                name, c = by_pci[pci]
                used_b = [u for u, _ in c["samples"] if u is not None]
                pcts = [p for _, p in c["samples"] if p is not None]
                rise = (max(used_b) - min(used_b)) / MIB if used_b else 0.0
                peak = max(pcts) if pcts else 0.0
                busy = rise > 256 or peak >= 10
                line = f"rocm-smi {name} (PCI {pci}, rank {rank}): VRAM rise {rise:.0f} MiB, peak use {peak:.0f}%"
                if per_rank.get(rank, {}).get("real") and not busy:
                    v.warn(line + " - no activity seen although the probe recorded predictions here")
                else:
                    v.info(line)
    return finish(v, args, summary)


def finish(v, args, summary):
    res = v.result
    if res == "PASS":
        used = summary.get("used", [])
        line = (f"{args.label}: PASS - {summary.get('items')} predictions ran on {len(used)} of {args.ngpus} GPUs "
                f"({'; '.join(used)}), up to {summary.get('conc')} at the same time")
    else:
        reasons = v.fails if res == "FAIL" else v.unknowns
        line = f"{args.label}: {res} - {reasons[0]}" + (f" (+{len(reasons) - 1} more)" if len(reasons) > 1 else "")
    print(f"RESULT: {line}")
    if args.verdict_file:
        with open(args.verdict_file, "a") as fh:
            fh.write(line + "\n")
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[res]


if __name__ == "__main__":
    sys.exit(main())
