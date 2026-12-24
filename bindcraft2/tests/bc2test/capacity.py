"""How large a complex fits on one MI250X GCD (64 GB), plus worker packing and multi-GCD scaling.

ladder   one single-GCD design process per GCD, each at a different padded size N, in waves of 8. A coarse
         wave brackets the limit, then refinement waves narrow it to one 32-residue length bucket.
packing  one process per GCD, each with a different workers-per-GCD (BINDCRAFT_WORKERS_PER_GPU) and size.
scaling  the same campaign on 1, 2, 4 and 8 GCDs (BINDCRAFT_GPU_IDS), for fan-out efficiency.

N is the padded residue count BindCraft2 plans with: pad32(longest target chain + pad32(binder length) * copies).
Memory depends on N, not on how it splits between target and binder, so the `target` axis (a tiled synthetic
target and an 80-residue binder) answers "how large a target can I run"; the `binder` axis (real hPDL1) answers
"how long a binder".
"""
import csv
import json
import os
import time
from pathlib import Path

from . import collect
from .cases import QUICK, SMALL_BINDER, Ctx, Spec, bind, bindcraft_command, clean_env, prepare_campaign
from .common import VramSampler, gpu_inventory, pad_to_bucket, popen_pinned, read_json, stop_process, write_json

BUCKET = 32
HPDL1 = '/app/bindcraft2/settings/target/structures/hPDL1.pdb'
HPDL1_LENGTH = 115
HOTSPOTS = 'A54,A56,A66,A115'
COARSE = [256, 384, 512, 640, 768, 896, 1024, 1280]
try:  # the installed planner's own numbers, so the comparison tracks upstream changes
    from bindcraft import design_workers as planner
    ACTIVATION_BYTES, RESIDENT_GB = planner.DESIGN_ACTIVATION_BYTES_PER_RESIDUE_PAIR, planner.DESIGN_MODEL_RESIDENT_GB
    SAFETY, HEADROOM_GB = planner.DESIGN_MEMORY_SAFETY_FACTOR, planner.GPU_MEMORY_HEADROOM_GB
except Exception:
    ACTIVATION_BYTES, RESIDENT_GB, SAFETY, HEADROOM_GB = 38000, 3.4, 2.0, 4.0
# Gates at zero so a short run is never stopped by a quality filter; used where no CPU preflight is available.
OPEN_GATES = {**QUICK, **{f'min_plddt_{stage}': 0 for stage in ('screen', 'refine', 'anneal', 'harden', 'mutate')},
              **{f'min_iptm_{stage}': 0 for stage in ('anneal', 'harden', 'mutate')}}


def planner_estimate_gb(n: int) -> float:
    return SAFETY * (RESIDENT_GB + ACTIVATION_BYTES * n ** 2 / 1e9)


def planner_ceiling_n(total_gb=64.0) -> int:
    n = 32
    while planner_estimate_gb(n + 32) <= total_gb - HEADROOM_GB:
        n += 32
    return n


def write_tiled_target(path: Path, length: int, source=HPDL1) -> int:
    """A single chain of `length` residues: hPDL1 repeated along x. For memory capacity only, not biology."""
    atoms = [line for line in Path(source).read_text().splitlines(keepends=True) if line.startswith('ATOM')]
    residues: dict = {}
    for line in atoms:
        residues.setdefault(int(line[22:26]), []).append(line)
    numbers = sorted(residues)
    xs = [float(line[30:38]) for line in atoms]
    step = max(xs) - min(xs) + 12.0
    span = numbers[-1] - numbers[0] + 1
    out, serial, residue_number = [], 0, 0
    copy = 0
    while residue_number < length:
        for number in numbers:
            if residue_number >= length:
                break
            residue_number += 1
            new_number = number + copy * span
            for line in residues[number]:
                serial += 1
                x = float(line[30:38]) + copy * step
                out.append(f'{line[:6]}{serial:5d}{line[11:22]}{new_number:4d}{line[26:30]}{x:8.3f}{line[38:]}')
        copy += 1
    out.append('END\n')
    Path(path).write_text(''.join(out))
    return length


def rung_geometry(axis: str, n: int, binder=80) -> dict:
    if axis == 'target':
        return {'target_len': n - pad_to_bucket(binder), 'binder_len': binder}
    return {'target_len': HPDL1_LENGTH, 'binder_len': n - pad_to_bucket(HPDL1_LENGTH)}


def rung_campaign(base: dict, rung_dir: Path, axis: str, n: int, binder: int) -> tuple[dict, dict]:
    """`base` carries the permissive gates (see ladder); the rung only sets the size, the target and a 2-trajectory budget."""
    geometry = rung_geometry(axis, n, binder)
    campaign = {**base, 'modality': 'binder', 'binder_lengths': [geometry['binder_len']] * 2, 'max_trajectories': 2, 'number_of_final_designs': 2}
    campaign.pop('target', None)
    if axis == 'target':
        target = rung_dir / 'synthetic_target.pdb'
        write_tiled_target(target, geometry['target_len'])
        campaign['targets'] = [{'name': f'tiled{geometry["target_len"]}', 'target_path': str(target), 'chains': 'A', 'hotspots': HOTSPOTS}]
    else:
        campaign['target'] = 'hPDL1'
    return campaign, geometry


def pin_env(gpu: dict, extra=None) -> dict:
    env = clean_env(extra)
    for name in ('HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'):
        env.pop(name, None)
    env['ROCR_VISIBLE_DEVICES'] = str(gpu['id']).removeprefix('ROCm-')
    return env


def classify(returncode, timed_out, facts) -> str:
    log = facts['log']
    if timed_out:
        return 'TIMEOUT'
    if returncode == 0 and facts['trajectory_rows'] >= 1 and not log['tracebacks'] and not log['lost_workers']:
        return 'OK'
    return 'OOM' if log['oom_messages'] or log['lost_workers'] else 'ERROR'


def route_of(facts) -> str:
    log = facts['log']
    return 'chunked' if log['chunked_fallbacks'] or log['attention_fallbacks'] else ('subbatch' if log['subbatch_narrowed'] else 'native')


def tail_error(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    errors = [line for line in lines if any(word in line for word in ('Error', 'RESOURCE_EXHAUSTED', 'out of memory', 'lost design worker'))]
    return (errors or lines or [''])[-1][:300]


def run_wave(out: Path, base: dict, axis: str, sizes: list, gpus: list, binder: int, timeout_s: float, sampler: VramSampler, extra_env=None) -> list:
    """Run one size per GCD at the same time and wait for all of them."""
    jobs = []
    for size, gpu in zip(sizes, gpus):
        rung_dir = out / 'rungs' / f'{axis}_N{size:04d}'
        rung_dir.mkdir(parents=True, exist_ok=True)
        campaign, geometry = rung_campaign(base, rung_dir, axis, size, binder)
        project = rung_dir / 'project'
        write_json(rung_dir / 'campaign.json', {**campaign, 'project_folder': str(project)})
        log = rung_dir / 'run.log'
        started = time.time()
        process, handle = popen_pinned([*bindcraft_command(), 'design', rung_dir / 'campaign.json'], log, pin_env(gpu, {'BINDCRAFT_WORKERS_PER_GPU': 1, **(extra_env or {})}), cwd=rung_dir)
        jobs.append({'size': size, 'gpu': gpu, 'dir': rung_dir, 'project': project, 'log': log, 'process': process, 'handle': handle, 'started': started, 'geometry': geometry, 'timed_out': False})
        print(f'  wave: N={size} on {gpu.get("id")} (target {geometry["target_len"]}, binder {geometry["binder_len"]})', flush=True)
    deadline = time.time() + timeout_s
    while any(job['process'].poll() is None for job in jobs):
        if time.time() > deadline:
            for job in jobs:
                if job['process'].poll() is None:
                    job['timed_out'] = True
                    stop_process(job['process'], grace=20)
        time.sleep(5)
    results = []
    for index, job in enumerate(jobs):
        job['handle'].close()
        ended = time.time()
        facts = collect.collect_project(job['project'], job['log'].read_text(errors='replace'))
        label = f'gcd{index}'
        first = facts['timing'].get('trajectory_cold_s_mean')
        outcome = classify(job['process'].returncode, job['timed_out'], facts)
        results.append({
            'axis': axis, 'n_padded': job['size'], 'target_residues': job['geometry']['target_len'], 'binder_length': job['geometry']['binder_len'],
            'real_residues': job['geometry']['target_len'] + job['geometry']['binder_len'], 'gcd': job['gpu'].get('id'), 'outcome': outcome,
            'wall_s': round(ended - job['started'], 1), 'first_trajectory_s': first, 'route': route_of(facts),
            'vram_peak_delta_gib': round(sampler.peak_delta(label, job['started'], ended), 2), 'vram_peak_gib': round(sampler.peak(label, job['started'], ended), 2),
            'planner_estimate_gb': round(planner_estimate_gb(job['size']), 1), 'trajectory_rows': facts['trajectory_rows'], 'refold_rows': facts['refold_rows'], 'accepted': facts['accepted'],
            'tracebacks': facts['log']['tracebacks'], 'oom_messages': facts['log']['oom_messages'], 'detail': '' if outcome == 'OK' else tail_error(job['log'].read_text(errors='replace')),
        })
        print(f'  N={job["size"]}: {outcome} route={results[-1]["route"]} peak={results[-1]["vram_peak_delta_gib"]} GiB first_traj={first}s', flush=True)
    return results


def bracket(results: list) -> tuple[int, int]:
    ok = [row['n_padded'] for row in results if row['outcome'] == 'OK']
    largest_ok = max(ok, default=0)
    failing = [row['n_padded'] for row in results if row['outcome'] != 'OK' and row['n_padded'] > largest_ok]
    return largest_ok, min(failing, default=0)


def pick_even(candidates: list, count: int) -> list:
    if len(candidates) <= count:
        return candidates
    return sorted({candidates[round((index + 1) * len(candidates) / (count + 1)) - 1] for index in range(count)})


def next_sizes(results: list, count: int, cap: int) -> list:
    tried = {row['n_padded'] for row in results}
    largest_ok, first_fail = bracket(results)
    if largest_ok and first_fail:
        return pick_even([n for n in range(largest_ok + BUCKET, first_fail, BUCKET) if n not in tried], count)
    if largest_ok:  # nothing failed yet: climb
        return [n for n in (largest_ok + 128 * step for step in range(1, count + 1)) if n <= cap and n not in tried]
    below = [n for n in range(BUCKET * 4, first_fail, BUCKET) if n not in tried]  # nothing passed: descend
    return pick_even(below, count)


def derived_limits(largest_ok: int) -> dict:
    return {
        'max_target_residues_by_binder_length': {str(length): largest_ok - pad_to_bucket(length) for length in (20, 60, 80, 100, 150, 200, 300)},
        'max_binder_length_by_target_residues': {str(target): max(0, (largest_ok - target) // BUCKET * BUCKET) for target in (115, 200, 300, 400, 500, 600, 800)},
    }


def write_rung_table(out: Path, results: list) -> None:
    columns = ['axis', 'n_padded', 'target_residues', 'binder_length', 'real_residues', 'outcome', 'route', 'refold_rows', 'vram_peak_delta_gib', 'vram_peak_gib', 'planner_estimate_gb', 'first_trajectory_s', 'wall_s', 'gcd', 'detail']
    with open(out / 'capacity_rungs.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(sorted(results, key=lambda row: (row['axis'], row['n_padded'])))


def print_table(results: list) -> None:
    print('\n  N_padded  target  binder  outcome  route     peakGiB  est_GB  first_traj_s')
    for row in sorted(results, key=lambda row: row['n_padded']):
        print(f"  {row['n_padded']:8d}  {row['target_residues']:6d}  {row['binder_length']:6d}  {row['outcome']:7s}  {row['route']:8s}  {row['vram_peak_delta_gib']:7.1f}  {row['planner_estimate_gb']:6.1f}  {row['first_trajectory_s']}")


def ladder_base(ctx: Ctx, design_only: bool):
    """Campaign settings shared by every rung: quick budget, gates opened from a CPU-resolved copy of the binder settings."""
    if design_only:
        return {**OPEN_GATES, 'trajectory_only': True}
    campaign, _ = prepare_campaign(ctx, Spec(bind(modality='binder')), label='ladder', trajectories=2)
    return campaign


def ladder(out: Path, axis='target', binder=80, coarse=None, max_waves=4, cap=2048, rung_timeout_min=150, deadline=None, design_only=False) -> bool:
    ctx = Ctx(f'capacity_ladder_{axis}' + ('_design' if design_only else ''), out, minutes=rung_timeout_min)
    gpus = gpu_inventory()
    ctx.check('GCDs visible', bool(gpus), f'{len(gpus)} visible')
    base = ladder_base(ctx, design_only) if gpus else None
    if not gpus or base is None:
        return ctx.finish()
    sizes = [n for n in (coarse or COARSE)][:len(gpus)]
    results: list = []
    with VramSampler({f'gcd{i}': gpu['render_minor'] for i, gpu in enumerate(gpus)}, interval=2.0, csv_path=out / 'vram.csv') as sampler:
        for wave in range(1, max_waves + 1):
            if not sizes:
                break
            remaining = (deadline - time.time()) if deadline else float('inf')
            if remaining < rung_timeout_min * 60 * 0.5 and wave > 1:
                print(f'  stopping before wave {wave}: only {remaining / 60:.0f} min of the allocation left', flush=True)
                break
            print(f'== wave {wave}: N = {sizes}', flush=True)
            results += run_wave(out, base, axis, sizes, gpus, binder, min(rung_timeout_min * 60, max(remaining, 600)), sampler)
            write_json(out / 'capacity.json', {'axis': axis, 'rungs': results})
            largest_ok, first_fail = bracket(results)
            if largest_ok and first_fail and first_fail - largest_ok <= BUCKET:
                break
            sizes = next_sizes(results, len(gpus), cap)
    write_rung_table(out, results)
    print_table(results)
    largest_ok, first_fail = bracket(results)
    native = [row['n_padded'] for row in results if row['outcome'] == 'OK' and row['route'] == 'native']
    largest_native = max((n for n in native if all(r['outcome'] == 'OK' and r['route'] == 'native' for r in results if r['n_padded'] <= n)), default=0)
    total_gib = max((row['vram_peak_gib'] for row in results), default=0)
    refolded = max((row['n_padded'] for row in results if row['outcome'] == 'OK' and row['refold_rows']), default=0)
    summary = {'axis': axis, 'stages': 'trajectory only' if design_only else 'trajectory, MPNN redesign, refold', 'largest_ok_n': largest_ok, 'largest_refolded_n': refolded, 'first_failing_n': first_fail, 'largest_native_n': largest_native, 'resolved': bool(first_fail and first_fail - largest_ok <= BUCKET),
               'planner_ceiling_n': planner_ceiling_n(), 'peak_vram_gib_seen': total_gib, **derived_limits(largest_ok)}
    write_json(out / 'capacity.json', {'axis': axis, 'summary': summary, 'rungs': results})
    ctx.check('at least one size ran', largest_ok > 0, f'largest OK N = {largest_ok}')
    ctx.check('limit bracketed to one length bucket', summary['resolved'], f'largest OK {largest_ok}, first failing {first_fail}', soft=True)
    non_monotonic = [row['n_padded'] for row in results if row['outcome'] == 'OK' and row['n_padded'] > (first_fail or 10 ** 9)]
    ctx.check('outcomes monotonic in N', not non_monotonic, f'OK above a failure: {non_monotonic}', soft=True)
    ctx.put('floor', 'largest_ok_n', largest_ok)
    ctx.put('floor', 'largest_native_n', largest_native)
    if not design_only:
        ctx.put('floor', 'largest_refolded_n', refolded)
    ctx.put('exact', 'planner_ceiling_n', summary['planner_ceiling_n'])
    for row in results:
        if row['n_padded'] in COARSE:
            key = f'N{row["n_padded"]:04d}'
            ctx.put('floor', f'ok.{key}', int(row['outcome'] == 'OK'))
            if row['outcome'] == 'OK':
                ctx.put('memory', f'vram_peak_delta_gib.{key}', row['vram_peak_delta_gib'])
                ctx.put('timing', f'first_trajectory_s.{key}', row['first_trajectory_s'])
    print(json.dumps({'LARGEST_OK_N': largest_ok, 'FIRST_FAILING_N': first_fail, 'LARGEST_NATIVE_N': largest_native, 'LARGEST_REFOLDED_N': refolded}))
    return ctx.finish()


# --- packing and scaling ------------------------------------------------------------------------------------

def pipeline_campaign(base: dict, trajectories: int) -> dict:
    return {**base, 'modality': 'binder', 'target': 'hPDL1', 'binder_lengths': list(SMALL_BINDER), 'sequence_candidates': 2,
            'max_trajectories': trajectories, 'number_of_final_designs': trajectories}


def packing(out: Path, plan=None, timeout_min=120, deadline=None) -> bool:
    """plan: list of (binder_length, workers_per_gcd); one entry per GCD."""
    ctx = Ctx('capacity_packing', out, minutes=timeout_min)
    gpus = gpu_inventory()
    base = ladder_base(ctx, design_only=False) if gpus else None
    if base is None:
        ctx.check('GCDs visible and settings resolved', False)
        return ctx.finish()
    plan = (plan or [(64, 1), (64, 2), (64, 4), (64, 7), (384, 1), (384, 2), (384, 3), (384, 4)])[:len(gpus)]
    ctx.check('GCDs visible', len(gpus) >= len(plan) > 0, f'{len(gpus)} visible, {len(plan)} planned')
    if len(gpus) < len(plan) or not plan:
        return ctx.finish()
    jobs = []
    with VramSampler({f'gcd{i}': gpu['render_minor'] for i, gpu in enumerate(gpus)}, interval=2.0, csv_path=out / 'vram.csv') as sampler:
        for index, ((length, workers), gpu) in enumerate(zip(plan, gpus)):
            rung = out / 'rungs' / f'L{length:03d}_W{workers}'
            rung.mkdir(parents=True, exist_ok=True)
            campaign = pipeline_campaign(base, 6 * workers) | {'binder_lengths': [length, length]}
            write_json(rung / 'campaign.json', {**campaign, 'project_folder': str(rung / 'project')})
            process, handle = popen_pinned([*bindcraft_command(), 'design', rung / 'campaign.json'], rung / 'run.log', pin_env(gpu, {'BINDCRAFT_WORKERS_PER_GPU': workers}), cwd=rung)
            jobs.append((index, length, workers, rung, process, handle, time.time()))
            print(f'  packing: binder {length} x {workers} workers on {gpu["id"]}', flush=True)
        end = time.time() + timeout_min * 60
        while any(job[4].poll() is None for job in jobs) and time.time() < end:
            time.sleep(5)
        timed_out = {job[0] for job in jobs if job[4].poll() is None}
        for job in jobs:
            stop_process(job[4], grace=20)
            job[5].close()
        rows = []
        for index, length, workers, rung, process, handle, started in jobs:
            facts = collect.collect_project(rung / 'project', (rung / 'run.log').read_text(errors='replace'))
            n = pad_to_bucket(HPDL1_LENGTH + pad_to_bucket(length))
            key = f'N{n:04d}_W{workers}'
            outcome = classify(process.returncode, index in timed_out, facts)
            peak = sampler.peak_delta(f'gcd{index}', started)
            rows.append({'n_padded': n, 'workers_per_gcd': workers, 'outcome': outcome, 'workers_planned': facts['log']['fan_out_workers'], 'trajectories': facts['trajectory_rows'],
                         'trajectories_per_hour': facts['throughput']['trajectories_per_hour'], 'warm_trajectory_s': facts['timing']['trajectory_warm_s_mean'],
                         'vram_peak_delta_gib': round(peak, 2), 'vram_gib_per_worker': round(peak / max(workers, 1), 2), 'planner_estimate_gb_per_worker': round(planner_estimate_gb(n), 1)})
            ctx.check(f'{key}: campaign finished', outcome == 'OK', rows[-1]['trajectories'], soft=True)
            ctx.put('exact', f'planned_workers.{key}', facts['log']['fan_out_workers'])
            ctx.put('throughput', f'trajectories_per_hour.{key}', facts['throughput']['trajectories_per_hour'])
            ctx.put('memory', f'vram_peak_delta_gib.{key}', round(peak, 2))
    write_json(out / 'packing.json', rows)
    print('\n  N_padded  workers  outcome  traj/h   warm_s   peakGiB  GiB/worker  planner_GB/worker')
    for row in rows:
        print(f"  {row['n_padded']:8d}  {row['workers_per_gcd']:7d}  {row['outcome']:7s}  {row['trajectories_per_hour']}  {row['warm_trajectory_s']}  {row['vram_peak_delta_gib']:7.1f}  {row['vram_gib_per_worker']:10.1f}  {row['planner_estimate_gb_per_worker']}")
    return ctx.finish()


def scaling(out: Path, counts=(1, 2, 4, 8), timeout_min=60) -> bool:
    ctx = Ctx('capacity_scaling', out, minutes=timeout_min)
    gpus = gpu_inventory()
    base = ladder_base(ctx, design_only=False) if gpus else None
    if base is None:
        ctx.check('GCDs visible and settings resolved', False)
        return ctx.finish()
    counts = [count for count in counts if count <= len(gpus)]
    ctx.check('GCDs visible', bool(counts), f'{len(gpus)} visible')
    base = None
    for count in counts:
        label = f'gcds{count}'
        project = out / label
        write_json(out / f'{label}.campaign.json', {**pipeline_campaign(base, 8 * count), 'project_folder': str(project)})
        ids = ','.join(str(index) for index in range(count))
        started = time.time()
        process, handle = popen_pinned([*bindcraft_command(), 'design', out / f'{label}.campaign.json'], out / f'{label}.log', clean_env({'BINDCRAFT_WORKERS_PER_GPU': 1, 'BINDCRAFT_GPU_IDS': ids}), cwd=out)
        try:
            process.wait(timeout=timeout_min * 60)
        except Exception:
            stop_process(process, grace=20)
        handle.close()
        facts = collect.collect_project(project, (out / f'{label}.log').read_text(errors='replace'))
        rate = facts['throughput']['trajectories_per_hour']
        ctx.check(f'{label}: finished with the planned worker count', process.returncode == 0 and facts['log']['fan_out_workers'] in (1, count), f"exit {process.returncode}, workers {facts['log']['fan_out_workers']}")
        ctx.put('throughput', f'trajectories_per_hour.{label}', rate)
        ctx.put('timing', f'wall_s.{label}', round(time.time() - started, 1))
        if count == 1 and rate:
            base = rate
        if base and rate:
            efficiency = rate / (base * count)
            ctx.put('throughput', f'scaling_efficiency_percent.{label}', round(efficiency * 100, 1))
            print(f'  {count} GCD(s): {rate} trajectories/h, efficiency {efficiency * 100:.0f}% of linear', flush=True)
    return ctx.finish()


def dry_run(axis='target', binder=80, coarse=None) -> None:
    print(f'planner ceiling at 64 GB: N = {planner_ceiling_n()}')
    print('  N_padded  target  binder  planner_estimate_GB')
    for n in (coarse or COARSE):
        geometry = rung_geometry(axis, n, binder)
        print(f"  {n:8d}  {geometry['target_len']:6d}  {geometry['binder_len']:6d}  {planner_estimate_gb(n):8.1f}")
