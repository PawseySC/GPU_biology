"""Command line for the BindCraft2 regression suite. Run inside the container: python -m bc2test <command>."""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import capacity, cases, compare
from .common import read_json, write_json


def cmd_list(args) -> int:
    rows = [row for row in cases.load_case_table() if not args.tier or row['tier'] == args.tier]
    for row in rows:
        print(f"{row['name']}\t{row['tier']}\tgpus={row['gpus']}\tcpus={row['cpus']}\t{row['minutes']:g}min\t{row['description']}")
    return 0


def cmd_run(args) -> int:
    return 0 if cases.run_case(args.case, Path(args.out)) else 1


def preflight_one(name: str, root: Path) -> tuple[str, str, str]:
    """Resolve the real settings on the CPU and check that both the plain and the relaxed campaign are accepted."""
    spec = cases.SPECS[name]
    ctx = cases.Ctx(f'preflight_{name}', root / name)
    campaign, flags = cases.prepare_campaign(ctx, spec)
    if campaign is None:
        detail = ctx.checks[-1]['detail']
        return name, ('XFAIL' if spec.xfail and spec.xfail in detail else 'FAIL'), detail
    settings, text = cases.resolve_settings(ctx, campaign, flags, 'relaxed')
    if settings is None or 'campaign refused' in text:
        return name, 'FAIL', 'relaxed campaign refused: ' + (text.strip().splitlines() or [''])[-1]
    return name, ('XPASS' if spec.xfail else 'PASS'), f"{settings.get('modality')} | models {settings.get('design_models')} | lengths {settings.get('binder_lengths')}"


def cmd_preflight(args) -> int:
    names = args.case or sorted(cases.SPECS)
    root = Path(args.work or tempfile.mkdtemp(prefix='bc2preflight_'))
    print(f'preflight of {len(names)} campaign(s) on the CPU (work dir {root})', flush=True)
    failed = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for name, status, detail in pool.map(lambda name: preflight_one(name, root), names):
            failed += status == 'FAIL'
            print(f'{status}: {name}: {detail}', flush=True)
    if not args.keep and not args.work:
        shutil.rmtree(root, ignore_errors=True)
    return 1 if failed else 0


def cmd_capacity(args) -> int:
    out = Path(args.out)
    if args.mode == 'plan':
        capacity.dry_run(args.axis, args.binder)
        return 0
    if out.exists() and any(out.iterdir()):
        print(f'refusing to reuse {out}', file=sys.stderr)
        return 2
    deadline = float(args.deadline_epoch) if args.deadline_epoch else (float(os.environ['SLURM_JOB_END_TIME']) if os.environ.get('SLURM_JOB_END_TIME') else None)
    if args.mode == 'ladder':
        ok = capacity.ladder(out, axis=args.axis, binder=args.binder, max_waves=args.max_waves, cap=args.max_n, rung_timeout_min=args.rung_timeout_min,
                             deadline=deadline, design_only=args.design_only)
    elif args.mode == 'packing':
        ok = capacity.packing(out, timeout_min=args.rung_timeout_min, deadline=deadline)
    else:
        ok = capacity.scaling(out, timeout_min=args.rung_timeout_min)
    return 0 if ok else 1


def tolerances_from(args) -> compare.Tolerances:
    tolerances = compare.Tolerances.from_environment()
    for name in ('tolerance_percent', 'min_delta_seconds', 'memory_tolerance_percent', 'memory_min_delta_gib', 'quality_abs'):
        if getattr(args, name, None) is not None:
            setattr(tolerances, name, getattr(args, name))
    tolerances.strict_env = tolerances.strict_env or args.strict_env
    return tolerances


def cmd_compare(args) -> int:
    results, ok = compare.compare_roots(Path(args.baseline), Path(args.current), args.case or None, tolerances_from(args), allow_missing=args.allow_missing)
    print(compare.format_results(results))
    print('PASS: no regressions against the baseline' if ok else 'FAIL: regressions against the baseline')
    return 0 if ok else 1


def cmd_baseline(args) -> int:
    source, target = Path(args.source), Path(args.baseline)
    copied, skipped = [], []
    for path in sorted(source.glob('*/metrics.json')):
        data = read_json(path)
        if data.get('status') not in ('PASS', 'XFAIL', 'XPASS') and not args.include_failed:
            skipped.append(path.parent.name)
            continue
        destination = target / path.parent.name / 'metrics.json'
        if destination.exists() and not args.force:
            print(f'refusing to overwrite {destination} (use --force)', file=sys.stderr)
            return 2
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        capacity_file = path.parent / 'capacity.json'
        if capacity_file.is_file():
            shutil.copyfile(capacity_file, destination.parent / 'capacity.json')
        copied.append(path.parent.name)
    print(f'baseline {target}: {len(copied)} case(s) stored' + (f'; skipped failing: {", ".join(skipped)}' if skipped else ''))
    return 0 if copied else 1


KEY_METRICS = ('campaign.accepted', 'campaign.wall_s', 'campaign.trajectory_cold_s_mean', 'campaign.trajectory_warm_s_mean', 'campaign.trajectories_per_hour',
               'campaign.vram_peak_gib_max_gcd')


def cmd_report(args) -> int:
    root = Path(args.results)
    print(f'{"case":28s} {"status":6s} {"min":>6s}  key metrics')
    for path in sorted(root.glob('*/metrics.json')):
        data = read_json(path)
        flat = {f'{group}.{key}': value for group in ('counts', 'timing', 'memory', 'throughput', 'floor') for key, value in data.get(group, {}).items()}
        shown = {key.split('.', 1)[1]: value for key, value in flat.items() if key.split('.', 1)[1] in KEY_METRICS}
        extras = {key: value for key, value in flat.items() if key.startswith('floor.')}
        print(f'{data["case"]:28s} {data["status"]:6s} {data["case_seconds"] / 60:6.1f}  {json.dumps({**shown, **extras})}')
        for check in data.get('checks', []):
            if check['status'] != 'PASS':
                print(f'    {check["status"]}: {check["name"]} - {check["detail"]}')
    for path in sorted(root.glob('**/capacity.json')):
        summary = read_json(path).get('summary')
        if summary:
            print(f'\n{path.parent.name}: {json.dumps({key: value for key, value in summary.items() if not isinstance(value, dict)})}')
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='bc2test', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    command = commands.add_parser('list', help='list the cases')
    command.add_argument('--tier')
    command.set_defaults(handler=cmd_list)

    command = commands.add_parser('run', help='run one case')
    command.add_argument('case')
    command.add_argument('--out', required=True)
    command.set_defaults(handler=cmd_run)

    command = commands.add_parser('preflight', help='check on the CPU that every case campaign is accepted by BindCraft2')
    command.add_argument('--case', action='append')
    command.add_argument('--jobs', type=int, default=4)
    command.add_argument('--work')
    command.add_argument('--keep', action='store_true')
    command.set_defaults(handler=cmd_preflight)

    command = commands.add_parser('capacity', help='input-size ladder, worker packing or multi-GCD scaling on a GPU node')
    command.add_argument('mode', choices=['ladder', 'packing', 'scaling', 'plan'])
    command.add_argument('--out', default='capacity_results')
    command.add_argument('--axis', choices=['target', 'binder'], default='target')
    command.add_argument('--binder', type=int, default=80, help='binder length held fixed on the target axis')
    command.add_argument('--max-waves', type=int, default=4)
    command.add_argument('--max-n', type=int, default=2048)
    command.add_argument('--rung-timeout-min', type=float, default=150)
    command.add_argument('--deadline-epoch', help='stop starting waves near this time (defaults to SLURM_JOB_END_TIME)')
    command.add_argument('--design-only', action='store_true', help='trajectory stage only (skips MPNN and refolding)')
    command.set_defaults(handler=cmd_capacity)

    command = commands.add_parser('compare', help='compare results with a baseline; exit 1 on regression')
    command.add_argument('--baseline', required=True)
    command.add_argument('--current', required=True)
    command.add_argument('--case', action='append')
    command.add_argument('--allow-missing', action='store_true', help='cases without a baseline warn instead of fail')
    command.add_argument('--strict-env', action='store_true')
    for name in ('tolerance_percent', 'min_delta_seconds', 'memory_tolerance_percent', 'memory_min_delta_gib', 'quality_abs'):
        command.add_argument('--' + name.replace('_', '-'), dest=name, type=float)
    command.set_defaults(handler=cmd_compare)

    command = commands.add_parser('baseline', help='store the metrics of a passing results directory as a baseline')
    command.add_argument('--from', dest='source', required=True)
    command.add_argument('--baseline', required=True)
    command.add_argument('--force', action='store_true')
    command.add_argument('--include-failed', action='store_true')
    command.set_defaults(handler=cmd_baseline)

    command = commands.add_parser('report', help='one-screen summary of a results directory')
    command.add_argument('results')
    command.set_defaults(handler=cmd_report)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == '__main__':
    sys.exit(main())
