"""Case implementations. `cases.tsv` lists the cases (name, tier, resources); this file runs them.

Every case writes `metrics.json` into its own directory through `Ctx.finish()`. Metrics are grouped by how
the comparer treats them (see compare.py): workload, exact, counts, timing, memory, throughput, quality.
"""
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import collect
from .common import Step, VramSampler, as_float, capture_environment, gpu_inventory, popen_pinned, read_json, run_step, stop_process, write_json

HERE = Path(__file__).resolve().parent
SCHEMA = 1

# Short budget that still walks every stage: trajectory -> MPNN -> refold -> rank.
QUICK = {
    'screen_steps': 10, 'refine_steps': 5, 'anneal_steps': 8, 'harden_steps': 3, 'mutate_steps': 4,
    'design_models': 1, 'validation_recycles': 1, 'sequence_candidates': 3, 'campaign_seed': 20240601,
}
STAGES = ('screen', 'refine', 'anneal', 'harden', 'mutate')
SMALL_BINDER = [56, 64]  # one 32-residue length bucket, so one compile per model

PROPERTY_CASES = {
    'prop_forced_targeting': ('forced_targeting', {'target': 'hIL7RA'}),
    'prop_humanize': ('humanize', {}),
    'prop_protease_stable': ('protease_stable', {}),
    'prop_disulfide_staple': ('disulfide_staple', {}),
    'prop_mixed_topology': ('mixed_topology', {}),
    'prop_termini_accessible': ('termini_accessible', {}),
    'prop_termini_together': ('termini_together', {}),
    'prop_hard_target': ('hard_target', {}),
    'prop_large_complex': ('large_complex', {}),
}


@dataclass
class Spec:
    campaign: dict
    trajectories: int = 2
    flags: list = field(default_factory=list)  # extra `bindcraft design` arguments
    env: dict = field(default_factory=dict)
    post: bool = False
    relax: bool = True
    min_accepted: int = 1
    keep_modality_models: bool = False  # leave design_models/validation_recycles to the modality preset
    deterministic: bool = False
    xfail: str = ''  # (substring of the failure, reason): a known defect; the case reports XFAIL until it is fixed


# BindCraft 2 v1.0.4 (revision ab73805) adds confidence_floor to the loss/filter params it resolves, then rejects those
# same params as unrecognized, so the induced_fit and fold_switch modalities are refused before any GPU work.
CONFIDENCE_FLOOR_BUG = 'confidence_floor'


def bind(target='hPDL1', **extra):
    return {'target': target, 'binder_lengths': list(SMALL_BINDER), **extra}


SPECS = {
    'binder_default': Spec(bind(modality='binder'), trajectories=3, post=True),
    'vhh': Spec(bind(modality='VHH') | {'binder_lengths': None}),
    'arp': Spec(bind(modality='ARP') | {'binder_lengths': None}),
    'scfv': Spec(bind(modality='scFv') | {'binder_lengths': None}),
    'fab': Spec(bind(modality='Fab') | {'binder_lengths': None}),
    'peptide': Spec(bind(modality='peptide') | {'binder_lengths': [12, 16]}),
    'cyclic_peptide': Spec(bind(modality='cyclic_peptide') | {'binder_lengths': [10, 14]}),
    'homo_oligomer': Spec(bind(modality='homo_oligomer', copies=3) | {'binder_lengths': [40, 48]}),
    'multidomain': Spec(bind(modality='multidomain') | {'binder_lengths': [120, 128]}),
    'large_binder': Spec(bind(modality='large_binder') | {'binder_lengths': [260, 288]}),
    'induced_fit': Spec(bind(modality='induced_fit') | {'binder_lengths': [60, 64], 'induced_fit_monomer_steps': 10, 'induced_fit_monomer_chunk': 5}, xfail=CONFIDENCE_FLOOR_BUG),
    'fold_switch': Spec(bind(modality='fold_switch') | {'binder_lengths': [120, 128]}, xfail=CONFIDENCE_FLOOR_BUG),
    'multitarget_ortholog': Spec(bind(target=['hPDL1', 'mPDL1'], campaign_name='orthologs')),
    'detarget_pd1': Spec(bind(target=['hPDL1', 'hPD1']) | {f'max_detarget_iptm_{stage}': 0.5 for stage in STAGES + ('final',)}),
    'target_hil2r': Spec(bind(target='hIL2R', weights_target_rigidity=1.0, min_receptor_chains_contacted_final=2)),
    'target_dynorphin': Spec(bind(target='dynorphin_a', crop_fasta_sequence=[13, 13], weights_com_distance=0.1, losses={'com_distance': {'params': {'radius_ratio': 0.7}}})),
    'target_custom': Spec({
        'modality': 'binder', 'binder_lengths': list(SMALL_BINDER),
        'targets': [{'name': 'PDL1custom', 'target_path': '/app/bindcraft2/settings/target/structures/hPDL1.pdb', 'chains': 'A', 'hotspots': 'A54,A56,A66,A115'}],
    }, flags=['--metadata', '@metadata.json']),
    'trajectory_only': Spec(bind(trajectory_only=True), trajectories=3, min_accepted=0),
    'parameter_sweep': Spec(bind(parameter_sweep=True), trajectories=3),
    'packing_workers': Spec(bind(), trajectories=8, env={'BINDCRAFT_WORKERS_PER_GPU': '4'}),
    'fanout_gcds': Spec(bind(), trajectories=24, env={'BINDCRAFT_WORKERS_PER_GPU': '1'}),
    'determinism': Spec(bind(modality='binder'), trajectories=2, flags=['--core', 'benchmark'], deterministic=True),
    'resume': Spec(bind(modality='binder'), trajectories=2),
}
for _case, (_flag, _extra) in PROPERTY_CASES.items():
    SPECS[_case] = Spec(bind(**_extra) | ({} if _flag == 'humanize' else {_flag: True}), flags=['--humanize'] if _flag == 'humanize' else [])


# --- permissive gates ---------------------------------------------------------------------------------

# Gates BindCraft2 reads as a fraction of 0 to 1 (a value above 1 is refused as a percentage).
FRACTION_SETTINGS = frozenset({
    'betasheet_reopt_trigger', 'max_coldspot_contact_final', 'max_exposed_loop_fraction_final', 'max_helix_fraction_final', 'max_interdomain_contact_final',
    'max_off_epitope_contact_final', 'max_off_paratope_contact_final', 'max_surface_hydrophobicity_final', 'min_framework_packing_final',
    'min_hotspot_contact_final', 'min_scaffold_sequence_retained_final'})
try:
    from bindcraft.settings import FRACTION_THRESHOLD_SETTINGS
    FRACTION_SETTINGS = FRACTION_SETTINGS | frozenset(FRACTION_THRESHOLD_SETTINGS)
except Exception:
    pass


def to_number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def permissive_overrides(settings: dict) -> dict:
    """Overrides that make every gate in the *resolved* settings pass, so short runs reach the ranked stage.

    Works from campaign_metadata.json settings (inf is written as the string "Infinity")."""
    out: dict = {}
    for key, value in settings.items():
        number = None if isinstance(value, bool) else to_number(value)
        if number is None or not key.startswith(('min_', 'max_')):
            continue
        suffix = key.rsplit('_', 1)[-1]
        if suffix != 'final' and suffix not in STAGES and not key.startswith('max_detarget_iptm'):
            continue
        if key.startswith('min_'):
            out[key] = -1.0 if 'cosine' in key else 0
        elif key in FRACTION_SETTINGS or any(word in key for word in ('iptm', 'plddt', 'fraction', 'ipae')):
            out[key] = 1.0
        else:
            out[key] = 1e9
    filters = {}
    for name, entry in (settings.get('filters') or {}).items():
        threshold = to_number(entry.get('threshold')) if isinstance(entry, dict) else None
        if threshold is None or threshold in (float('inf'), float('-inf')):
            continue
        fraction = name.endswith('_Fraction')
        higher = entry.get('higher', True)
        # `higher` and `mandatory` are written out: an override merges onto the core entry, which modality-installed filters lack
        filters[name] = {'threshold': (0.0 if fraction else -1e9) if higher else (1.0 if fraction else 1e9), 'higher': higher, 'mandatory': False}
    if filters:
        out['filters'] = filters
    return out


# --- context ----------------------------------------------------------------------------------------------

def bindcraft_command() -> list:
    return [shutil.which('bindcraft')] if shutil.which('bindcraft') else [sys.executable, '-m', 'bindcraft.cli']


def clean_env(extra=None, cpu=False) -> dict:
    env = {name: value for name, value in os.environ.items() if name != 'BINDCRAFT_WORKER_ID'}
    if not os.environ.get('BC2_WARM_CACHE'):
        env.pop('JAX_COMPILATION_CACHE_DIR', None)  # cold cache per project folder keeps timings comparable
    else:
        env['JAX_COMPILATION_CACHE_DIR'] = os.environ['BC2_WARM_CACHE']
    if cpu:
        for name in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'):
            env.pop(name, None)
        env['JAX_PLATFORMS'] = 'cpu'
    env.update({name: str(value) for name, value in (extra or {}).items()})
    return env


class Ctx:
    def __init__(self, name: str, out: Path, minutes: float = 60, quick=True):
        self.name, self.out, self.minutes = name, Path(out), float(minutes)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = self.out / 'case.log'
        self.checks: list = []
        self.groups = {key: {} for key in ('workload', 'exact', 'floor', 'counts', 'timing', 'memory', 'throughput', 'quality')}
        self.deterministic = False
        self.xfail = ''
        self.notes: dict = {}
        self.started = time.monotonic()
        self.profile = os.environ.get('BC2_PROFILE', 'quick')
        self.gpus = {f"gcd{index}": gpu['render_minor'] for index, gpu in enumerate(gpu_inventory())}

    def check(self, name, ok, detail='', soft=False):
        status = 'PASS' if ok else ('WARN' if soft else 'FAIL')
        self.checks.append({'name': name, 'status': status, 'detail': str(detail)[:400]})
        print(f'  [{status}] {name}' + (f' - {detail}' if detail and not ok else ''), flush=True)
        return ok

    def put(self, group, key, value):
        if value is not None:
            self.groups[group][key] = value

    def step(self, name, command, env=None, timeout=None, cwd=None) -> Step:
        step = run_step(name, command, self.log, env=env, cwd=cwd, timeout=(timeout or self.minutes * 60))
        self.put('timing', f'step.{name}_s', round(step.seconds, 2))
        return step

    def bindcraft(self, name, args, env=None, timeout=None) -> Step:
        return self.step(name, [*bindcraft_command(), *args], env=env or clean_env(), timeout=timeout)

    def finish(self) -> bool:
        failed = [check for check in self.checks if check['status'] == 'FAIL']
        known = bool(self.xfail and failed and any(self.xfail in check['detail'] for check in failed))
        status = ('XFAIL' if known else 'FAIL') if failed else ('XPASS' if self.xfail else 'PASS')
        data = {
            'schema': SCHEMA, 'case': self.name, 'status': status, 'deterministic': self.deterministic, 'profile': self.profile,
            'case_seconds': round(time.monotonic() - self.started, 1), 'checks': self.checks, 'environment': {**capture_environment(), **self.notes}, **self.groups,
        }
        write_json(self.out / 'metrics.json', data)
        reasons = ", ".join(check["name"] for check in failed)
        print({'PASS': f'PASS: {self.name}', 'XPASS': f'XPASS: {self.name} (known defect is fixed: drop xfail and re-baseline)',
               'XFAIL': f'XFAIL: {self.name} (known defect, {reasons})'}.get(status, f'FAIL: {self.name} ({reasons})'), flush=True)
        return status != 'FAIL'


# --- campaign building and running -----------------------------------------------------------------------

def build_campaign(spec: Spec, ctx: Ctx, trajectories=None, extra=None) -> dict:
    campaign = {**QUICK}
    if spec.keep_modality_models or ctx.profile == 'modality':
        campaign.pop('design_models'), campaign.pop('validation_recycles')
    campaign.update({key: value for key, value in spec.campaign.items() if value is not None})
    budget = trajectories or spec.trajectories
    campaign.update({'max_trajectories': budget, 'number_of_final_designs': budget})
    campaign.update(extra or {})
    return campaign


def resolve_settings(ctx: Ctx, campaign: dict, flags: list, label: str):
    """Resolve the final settings on the CPU by launching the real CLI and reading campaign_metadata.json."""
    scratch = ctx.out / f'{label}_resolve'
    scratch.mkdir(parents=True, exist_ok=True)
    path = scratch / 'campaign.json'
    write_json(path, {**campaign, 'project_folder': str(scratch / 'project')})
    log = scratch / 'resolve.log'
    process, handle = popen_pinned([*bindcraft_command(), 'design', path, *flags], log, clean_env(cpu=True), cwd=scratch)
    metadata = scratch / 'project' / 'campaign_metadata.json'
    deadline = time.time() + 600
    while time.time() < deadline and process.poll() is None and not metadata.exists():
        time.sleep(0.5)
    time.sleep(1.0)
    stop_process(process, grace=5)
    handle.close()
    text = log.read_text(errors='replace')
    try:
        settings = read_json(metadata)['settings']
    except (OSError, ValueError, KeyError):
        settings = None
    return settings, text


def resolved_flags(ctx: Ctx, spec: Spec) -> list:
    flags = []
    for flag in spec.flags:
        if isinstance(flag, str) and flag.startswith('@'):
            path = ctx.out / flag[1:]
            write_json(path, {'author': 'bc2test', 'project': f'bc2test {ctx.name}', 'run_note': 'regression suite'})
            flag = str(path)
        flags.append(flag)
    return flags


def prepare_campaign(ctx: Ctx, spec: Spec, label='campaign', trajectories=None, extra=None):
    """Return (campaign dict with permissive gates applied, CLI flags) or (None, flags) when preflight refuses."""
    campaign, flags = build_campaign(spec, ctx, trajectories, extra), resolved_flags(ctx, spec)
    if spec.relax:
        settings, text = resolve_settings(ctx, campaign, flags, label)
        ok = ctx.check(f'{label}: preflight accepts the campaign', settings is not None and 'campaign refused' not in text, text.strip().splitlines()[-1] if text.strip() else 'no output')
        if not ok:
            return None, flags
        relax = permissive_overrides(settings)
        merged_filters = {**(campaign.get('filters') or {}), **relax.pop('filters', {})}
        campaign.update(relax)
        if merged_filters:
            campaign['filters'] = merged_filters
    return campaign, flags


@dataclass
class Run:
    step: Step
    project: Path
    facts: dict
    sampler: VramSampler | None = None


def run_campaign(ctx: Ctx, label: str, campaign: dict, flags: list, env_extra=None, project=None, timeout=None) -> Run:
    project = Path(project or ctx.out / label)
    write_json(ctx.out / f'{label}.campaign.json', {**campaign, 'project_folder': str(project)})
    env = clean_env(env_extra)
    command = [*bindcraft_command(), 'design', str(ctx.out / f'{label}.campaign.json'), *flags]
    sampler = VramSampler(ctx.gpus, interval=2.0, csv_path=ctx.out / f'{label}.vram.csv') if ctx.gpus else None
    if sampler:
        sampler.__enter__()
    try:
        step = run_step(label, command, ctx.log, env=env, cwd=ctx.out, timeout=timeout or ctx.minutes * 60)
    finally:
        if sampler:
            sampler.__exit__(None, None, None)
    facts = collect.collect_project(project, step.output())
    identity = {key: value for key, value in campaign.items() if key != 'project_folder'}
    identity['_flags'] = [os.path.basename(str(flag)) for flag in flags]
    facts['campaign_sha'] = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return Run(step, project, facts, sampler)


def record_campaign(ctx: Ctx, label: str, run: Run, spec: Spec, expected_workers=None, expected_trajectories=None):
    facts, step = run.facts, run.step
    expected_trajectories = expected_trajectories or spec.trajectories
    ctx.check(f'{label}: exit code 0', step.ok, f'exit {step.returncode}{" (timed out)" if step.timed_out else ""}')
    log = facts['log']
    ctx.check(f'{label}: no Python traceback or lost worker', not (log['tracebacks'] or log['lost_workers']), f"{log['tracebacks']} traceback(s), {log['lost_workers']} lost worker(s)")
    ctx.check(f'{label}: no out-of-memory message', not log['oom_messages'], f"{log['oom_messages']} message(s)", soft=True)
    ctx.check(f'{label}: result files written', all(facts['files'][name] for name in ('trajectories_csv', 'summary_csv', 'metadata', 'state')), json.dumps(facts['files']))
    ctx.check(f'{label}: trajectory rows == {expected_trajectories}', facts['trajectory_rows'] == expected_trajectories, f"found {facts['trajectory_rows']}")
    if spec.min_accepted:
        ctx.check(f'{label}: >= {spec.min_accepted} design accepted', facts['accepted'] >= spec.min_accepted, f"accepted {facts['accepted']}, outcomes {facts['refold_outcomes']}, terminated {facts['terminated']}")
        ctx.check(f'{label}: ranked table and structures agree', facts['ranked_rows'] == facts['ranked_cifs'] == facts['accepted'], f"rows {facts['ranked_rows']}, cifs {facts['ranked_cifs']}, accepted {facts['accepted']}")
    ctx.check(f'{label}: revision recorded', bool(facts['metadata']['revision']), facts['metadata']['version'])
    ctx.notes['bindcraft_revision'] = facts['metadata']['revision'] or ''
    if expected_workers:
        ctx.check(f'{label}: fan-out used {expected_workers} workers', log['fan_out_workers'] == expected_workers, f"planner reported {log['fan_out_workers']}")
    suffix = f'{label}.' if label != 'campaign' else ''
    ctx.put('exact', f'{suffix}exit_code', step.returncode)
    ctx.put('exact', f'{suffix}trajectory_rows', facts['trajectory_rows'])
    ctx.put('exact', f'{suffix}fan_out_workers', log['fan_out_workers'])
    ctx.put('exact', f'{suffix}columns', json.dumps(facts['columns'], sort_keys=True))
    ctx.put('exact', f'{suffix}checkpoints', json.dumps(facts['metadata']['checkpoints'], sort_keys=True))
    ctx.put('workload', f'{suffix}campaign_sha', facts['campaign_sha'])
    for key in ('accepted', 'refold_rows', 'ranked_rows', 'compiled_trajectories'):
        ctx.put('counts', f'{suffix}{key}', facts[key])
    for key, value in facts['terminated'].items():
        ctx.put('counts', f'{suffix}terminated.{key}', value)
    for key in ('subbatch_narrowed', 'chunked_fallbacks', 'desperation_rungs'):
        ctx.put('counts', f'{suffix}log.{key}', log[key])
    ctx.put('timing', f'{suffix}wall_s', round(step.seconds, 2))
    for key, value in facts['timing'].items():
        ctx.put('timing', f'{suffix}{key}', value)
    ctx.put('throughput', f'{suffix}trajectories_per_hour', facts['throughput']['trajectories_per_hour'])
    for key, value in facts['quality'].items():
        ctx.put('quality', f'{suffix}{key}', value)
    if run.sampler:
        peaks = {label_: run.sampler.peak_delta(label_) for label_ in run.sampler.gpus}
        means = {label_: run.sampler.mean_delta(label_) for label_ in run.sampler.gpus}
        ctx.put('memory', f'{suffix}vram_peak_gib_max_gcd', round(max(peaks.values(), default=0.0), 2))
        ctx.put('memory', f'{suffix}vram_mean_gib_max_gcd', round(max(means.values(), default=0.0), 2))
        ctx.put('memory', f'{suffix}vram_peak_gib_sum', round(sum(peaks.values()), 2))
    cache = run.project / 'compile_cache'
    if cache.is_dir() and not os.environ.get('BC2_KEEP_CACHE'):
        shutil.rmtree(cache, ignore_errors=True)


def run_post_tools(ctx: Ctx, project: Path, facts: dict):
    """rank / filter / campaign_output / score / archive on a finished campaign."""
    base = ctx.bindcraft('rank_list', ['rank', str(project), '--list'])
    ctx.check('rank --list', base.ok and len(base.output().strip().splitlines()) > 2, f'exit {base.returncode}')
    ranked = ctx.bindcraft('rank', ['rank', str(project), '--on', 'pLDDT'])
    ctx.check('rank --on pLDDT writes ranked_by_pLDDT.csv', ranked.ok and (project / '3_Ranked' / 'ranked_by_pLDDT.csv').is_file(), f'exit {ranked.returncode}')
    filtered = ctx.bindcraft('filter', ['filter', str(project), '--where', 'i_pTM>=0'])
    ctx.check('filter --where writes a filtered table', filtered.ok and any(project.glob('2_Refolded/filtered*.csv')), f'exit {filtered.returncode}')
    summary = ctx.bindcraft('campaign_output', ['campaign_output', str(project)])
    ctx.check('campaign_output rebuilds summary', summary.ok and 'summary rows' in summary.output(), f'exit {summary.returncode}')
    cifs = sorted((project / '3_Ranked').glob('*.cif'))
    if cifs:
        scored = ctx.bindcraft('score', ['score', str(cifs[0]), '--binder', 'B', '--target', 'A'])
        text = scored.output()
        ok = scored.ok and '"Binder_Sequence"' in text
        ctx.check('score reproduces metrics for a ranked structure', ok, f'exit {scored.returncode}')
    before = sum(path.stat().st_size for path in project.rglob('*') if path.is_file())
    archived = ctx.bindcraft('archive', ['archive', str(project)])
    ctx.check('archive', archived.ok, f'exit {archived.returncode}')
    restored = ctx.bindcraft('unarchive', ['unarchive', str(project)])
    ctx.check('unarchive restores the trajectory folders', restored.ok and (project / '1_Trajectories' / '!_Trajectories.csv').is_file(), f'exit {restored.returncode}')
    after = sum(path.stat().st_size for path in project.rglob('*') if path.is_file())
    ctx.check('campaign folder intact after archive round trip', abs(after - before) <= max(1024 * 64, before * 0.05), f'{before} -> {after} bytes', soft=True)


# --- GPU-free CLI cases ----------------------------------------------------------------------------------

SUBCOMMANDS = ['design', 'score', 'rank', 'filter', 'campaign_output', 'archive', 'unarchive', 'fetch-weights']
REFUSALS = [
    ('unknown_target', {'target': 'nope'}, [], 'unknown target'),
    ('unknown_setting', {'target': 'hPDL1', 'bogus_setting': 1}, [], 'unrecognized campaign settings'),
    ('descending_lengths', {'target': 'hPDL1', 'binder_lengths': [100, 60]}, [], 'did not parse'),
    ('unknown_modality', {'target': 'hPDL1'}, ['--modality', 'nonsense'], 'unknown modality'),
    ('percentage_threshold', {'target': 'hPDL1', 'filters': {'Binder_Helix_Fraction': {'threshold': 50}}}, [], 'fraction of 0 to 1'),
    ('missing_target_file', {'targets': [{'name': 'x', 'target_path': '/nonexistent/x.pdb', 'chains': 'A'}]}, [], None),
]


def case_cli_help(ctx: Ctx):
    cpu = clean_env(cpu=True)
    top = ctx.bindcraft('help', ['--help'], env=cpu)
    ctx.check('bindcraft --help', top.ok and 'usage' in top.output().lower(), f'exit {top.returncode}')
    for name in SUBCOMMANDS:
        step = ctx.bindcraft(f'help_{name}', [name, '--help'], env=cpu)
        ctx.check(f'bindcraft {name} --help', step.ok, f'exit {step.returncode}')
    ctx.put('exact', 'subcommands_checked', len(SUBCOMMANDS))


def case_cli_registry(ctx: Ctx):
    expected = read_json(HERE.parent / 'expected_registry.json')
    cpu = clean_env(cpu=True)
    for listing, wanted in expected.items():
        step = ctx.bindcraft(f'list_{listing}', ['design', f'--list-{listing}'], env=cpu)
        found = sorted(line.strip() for line in step.output().splitlines() if line.strip() and not line.startswith('$'))
        if listing == 'settings':
            ctx.check(f'--list-{listing} has >= {wanted["minimum"]} entries', step.ok and len(found) >= wanted['minimum'], f'{len(found)} found')
            ctx.check('--list-settings includes the settings the suite relies on', set(wanted['required']) <= set(found), f"missing {sorted(set(wanted['required']) - set(found))}")
            ctx.put('exact', 'settings_count', len(found))
        else:
            ctx.check(f'--list-{listing} matches the expected registry', step.ok and found == sorted(wanted), f'missing {sorted(set(wanted) - set(found))}, extra {sorted(set(found) - set(wanted))}')
            ctx.put('exact', f'{listing}_count', len(found))
    check = ctx.step('selfcheck_rocm', [sys.executable, '-m', 'bindcraft.selfcheck', 'rocm'], env=clean_env(cpu=True))
    ctx.check('selfcheck rocm: modules and checkpoints present', check.ok, check.output()[-300:])
    ctx.put('counts', 'selfcheck_warnings', sum(1 for line in check.output().splitlines() if line.strip().startswith('shadowed API name')))
    quick = ctx.step('selfcheck_shipped', [sys.executable, '-m', 'bindcraft.selfcheck', 'rocm', '--shipped-only'], env=clean_env(cpu=True))
    ctx.check('selfcheck rocm --shipped-only', quick.ok, quick.output()[-300:])


def case_cli_refusals(ctx: Ctx):
    cpu = clean_env(cpu=True)
    for name, campaign, flags, message in REFUSALS:
        path = ctx.out / f'refusal_{name}.json'
        write_json(path, {**campaign, 'project_folder': str(ctx.out / f'refusal_{name}')})
        step = ctx.bindcraft(f'refusal_{name}', ['design', str(path), *flags], env=cpu, timeout=300)
        text = step.output()
        ctx.check(f'refusal {name}: exit code 2 and "campaign refused:"', step.returncode == 2 and 'campaign refused:' in text, f'exit {step.returncode}')
        if message:
            ctx.check(f'refusal {name}: reason names the problem', message in text, message)
        ctx.put('exact', f'refusal.{name}.exit_code', step.returncode)
    ctx.check('refusal missing_json_file', ctx.bindcraft('refusal_missing_json', ['design', str(ctx.out / 'absent.json')], env=cpu).returncode == 2)
    # resume=false against a folder that already holds output
    folder = ctx.out / 'occupied'
    folder.mkdir(exist_ok=True)
    (folder / '.campaign_state.json').write_text('{}')
    write_json(ctx.out / 'refusal_occupied.json', {'target': 'hPDL1', 'resume': False, 'project_folder': str(folder)})
    step = ctx.bindcraft('refusal_occupied', ['design', str(ctx.out / 'refusal_occupied.json')], env=cpu, timeout=300)
    ctx.check('refusal resume=false on a non-empty folder', step.returncode == 2 and 'already holds campaign output' in step.output(), f'exit {step.returncode}', soft=True)


# --- GPU probes ----------------------------------------------------------------------------------------------

def case_gpu_probe(ctx: Ctx):
    step = ctx.step('probe', [sys.executable, '-m', 'bc2test.probe'], env={**os.environ, 'PYTHONPATH': str(HERE.parent)})
    lines = [line for line in step.output().splitlines() if line.startswith('{')]
    ctx.check('probe ran', step.ok and bool(lines), f'exit {step.returncode}')
    if not lines:
        return
    result = json.loads(lines[-1])
    ctx.check('JAX uses the ROCm/GPU backend', result['platform'] in ('rocm', 'gpu', 'cuda'), result['platform'])
    ctx.check('at least one GCD visible to JAX', result['device_count'] >= 1, result['device_count'])
    ctx.put('exact', 'jax_device_count', result['device_count'])
    ctx.put('exact', 'device_kind', result['device_kind'])
    ctx.put('exact', 'platform', result['platform'])
    ctx.put('memory', 'bytes_limit_gib', result['bytes_limit_gib'])
    for key in ('gemm_bf16_tflops', 'gemm_f32_tflops', 'copy_gb_per_s'):
        ctx.put('throughput', key, result[key])
    ctx.put('timing', 'first_jit_s', result['first_jit_s'])
    for tool, command in (('rocminfo', ['rocminfo']), ('amd_smi', ['amd-smi', 'static', '--asic'])):
        ctx.step(f'env_{tool}', command, timeout=120)


def case_gpu_planner(ctx: Ctx):
    script = (
        'import json\n'
        'from bindcraft.settings import load_settings\n'
        'from bindcraft import design_workers as dw\n'
        'settings = load_settings({"target": "hPDL1"})\n'
        'out = {"gpus": dw.visible_design_gpus(), "memory_gb": dw.design_gpu_memory_gb(), "names": dw.design_card_names(), "plans": {}}\n'
        'for n in (192, 320, 512, 640, 768, 832, 896, 1024):\n'
        '    plan = dw.plan_design_workers(settings, residue_count=n)\n'
        '    per_gpu = {}\n'
        '    for w in plan: per_gpu[w["gpu"]] = per_gpu.get(w["gpu"], 0) + 1\n'
        '    out["plans"][str(n)] = {"workers": len(plan), "max_per_gpu": max(per_gpu.values(), default=0), "estimate_gb": round(dw.estimate_design_memory_gb(n), 2)}\n'
        'print(json.dumps(out))\n')
    step = ctx.step('planner', [sys.executable, '-c', script], env=clean_env())
    lines = [line for line in step.output().splitlines() if line.startswith('{')]
    ctx.check('planner ran', step.ok and bool(lines), f'exit {step.returncode}')
    if not lines:
        return
    result = json.loads(lines[-1])
    total = max((values[1] for values in result['memory_gb'].values()), default=0.0)
    ctx.check('planner sees GPU memory via sysfs', total >= 16, f'{total:.1f} GiB per GCD')
    ctx.check('planner never plans zero workers', all(plan['workers'] >= 1 for plan in result['plans'].values()))
    previous = None
    for size, plan in result['plans'].items():
        ctx.put('exact', f'planner.N{size}.max_workers_per_gcd', plan['max_per_gpu'])
        ctx.put('exact', f'planner.N{size}.estimate_gb', plan['estimate_gb'])
        if previous is not None:
            ctx.check(f'planner packs no more workers per GCD at N={size} than at smaller N', plan['max_per_gpu'] <= previous)
        previous = plan['max_per_gpu']
    ctx.put('exact', 'visible_gcds', len(result['gpus']))
    ctx.put('memory', 'gcd_total_gib', round(total, 2))


# --- multi-step campaign cases ----------------------------------------------------------------------------

def case_campaign(ctx: Ctx, spec: Spec, expected_workers=None):
    campaign, flags = prepare_campaign(ctx, spec)
    if campaign is None:
        return
    run = run_campaign(ctx, 'campaign', campaign, flags, env_extra=spec.env)
    record_campaign(ctx, 'campaign', run, spec, expected_workers=expected_workers)
    ctx.deterministic = spec.deterministic
    if spec.post and run.step.ok and run.facts['accepted']:
        run_post_tools(ctx, run.project, run.facts)


def case_trajectory_only(ctx: Ctx, spec: Spec):
    campaign, flags = prepare_campaign(ctx, spec)
    if campaign is None:
        return
    run = run_campaign(ctx, 'campaign', campaign, flags, env_extra=spec.env)
    record_campaign(ctx, 'campaign', run, spec)
    ctx.check('trajectory_only skipped MPNN and refolding', run.facts['refold_rows'] == 0 and run.facts['ranked_rows'] == 0, f"refold rows {run.facts['refold_rows']}, ranked {run.facts['ranked_rows']}")


def case_packing(ctx: Ctx, spec: Spec):
    campaign, flags = prepare_campaign(ctx, spec)
    if campaign is None:
        return
    run = run_campaign(ctx, 'campaign', campaign, flags, env_extra=spec.env)
    record_campaign(ctx, 'campaign', run, spec, expected_workers=int(spec.env['BINDCRAFT_WORKERS_PER_GPU']))
    ctx.check('packed workers shared the trajectories', len(run.facts['workers_seen']) >= 2, f"workers that wrote rows: {run.facts['workers_seen']}")
    ctx.check('one worker log per worker', len(list((run.project / 'workers').glob('*_worker_*.log'))) >= int(spec.env['BINDCRAFT_WORKERS_PER_GPU']), soft=True)
    ctx.put('counts', 'workers_that_wrote_rows', len(run.facts['workers_seen']))


def case_fanout(ctx: Ctx, spec: Spec):
    visible = len(ctx.gpus)
    ctx.check('job sees 8 GCDs (request --gres=gpu:8)', visible == 8, f'{visible} visible')
    campaign, flags = prepare_campaign(ctx, spec)
    if campaign is None or not visible:
        return
    run = run_campaign(ctx, 'campaign', campaign, flags, env_extra=spec.env)
    record_campaign(ctx, 'campaign', run, spec, expected_workers=visible)
    ctx.check('every GCD hosted a worker', run.facts['log']['fan_out_gpus'] == visible, f"{run.facts['log']['fan_out_gpus']} GPUs in the plan")
    ctx.check('workers shared the trajectories', len(run.facts['workers_seen']) >= max(2, visible // 2), f"workers that wrote rows: {run.facts['workers_seen']}", soft=True)
    busy = [label for label, peak in ((label, run.sampler.peak_delta(label)) for label in run.sampler.gpus) if peak > 0.5] if run.sampler else []
    ctx.check('VRAM was in use on every GCD', len(busy) == visible, f'{len(busy)} busy', soft=True)
    ctx.put('counts', 'workers_that_wrote_rows', len(run.facts['workers_seen']))


def case_determinism(ctx: Ctx, spec: Spec):
    campaign, flags = prepare_campaign(ctx, spec)
    if campaign is None:
        return
    first = run_campaign(ctx, 'run_a', campaign, flags, env_extra=spec.env)
    record_campaign(ctx, 'run_a', first, spec)
    second = run_campaign(ctx, 'run_b', campaign, flags, env_extra=spec.env)
    record_campaign(ctx, 'run_b', second, spec)
    ctx.deterministic = True
    same_hash = first.facts['trajectory_hashes'] == second.facts['trajectory_hashes']
    ctx.check('same seed gives the same trajectory recipes', same_hash and bool(first.facts['trajectory_hashes']), f"{first.facts['trajectory_hashes']} vs {second.facts['trajectory_hashes']}")
    identical = first.facts['ranked_sequences'] == second.facts['ranked_sequences']
    ctx.check('same seed gives the same ranked sequences', identical, 'GPU floating point can differ; compare i_pTM drift below', soft=True)
    drift = [abs(first.facts['quality'][key] - second.facts['quality'][key]) for key in first.facts['quality'] if key in second.facts['quality']]
    ctx.put('exact', 'ranked_sequences_identical', int(identical))
    ctx.put('quality', 'rerun_max_abs_drift', round(max(drift, default=0.0), 4))
    ctx.put('timing', 'cold_vs_second_wall_ratio', round(first.step.seconds / max(second.step.seconds, 1e-9), 3))


def case_resume(ctx: Ctx, spec: Spec):
    campaign, flags = prepare_campaign(ctx, spec, trajectories=2)
    if campaign is None:
        return
    first = run_campaign(ctx, 'first', campaign, flags, project=ctx.out / 'project')
    record_campaign(ctx, 'first', first, spec, expected_trajectories=2)
    again = run_campaign(ctx, 'again', campaign, flags, project=ctx.out / 'project')
    ctx.check('rerun with the same settings exits 0', again.step.ok, f'exit {again.step.returncode}')
    ctx.check('rerun adds no trajectories', again.facts['trajectory_rows'] == first.facts['trajectory_rows'], f"{first.facts['trajectory_rows']} -> {again.facts['trajectory_rows']}")
    ctx.check('rerun starts no trajectory block', '=== trajectory' not in again.step.output())
    ctx.put('timing', 'resume_noop_wall_s', round(again.step.seconds, 2))
    bigger = {**campaign, 'max_trajectories': 4, 'number_of_final_designs': 4}
    extended = run_campaign(ctx, 'extended', bigger, flags, project=ctx.out / 'project')
    ctx.check('raising the budget carries on to 4 trajectories', extended.step.ok and extended.facts['trajectory_rows'] == 4, f"exit {extended.step.returncode}, rows {extended.facts['trajectory_rows']}")
    ctx.check('earlier trajectories are kept', set(first.facts['trajectory_hashes']) <= set(extended.facts['trajectory_hashes']))
    state = ctx.out / 'project' / '.campaign_state.json'
    if state.exists():
        state.unlink()
    recovered = run_campaign(ctx, 'recovered', bigger, flags, project=ctx.out / 'project')
    ctx.check('counters recover from result rows when .campaign_state.json is gone', recovered.step.ok and recovered.facts['trajectory_rows'] == 4 and '=== trajectory' not in recovered.step.output(), f"rows {recovered.facts['trajectory_rows']}")
    ctx.put('exact', 'resume.final_trajectory_rows', recovered.facts['trajectory_rows'])
    ctx.put('counts', 'resume.accepted_after_extension', extended.facts['accepted'])
    ctx.put('timing', 'resume_extended_wall_s', round(extended.step.seconds, 2))
    shutil.rmtree(ctx.out / 'project' / 'compile_cache', ignore_errors=True)


SPECIAL = {
    'cli_help': lambda ctx: case_cli_help(ctx),
    'cli_registry': lambda ctx: case_cli_registry(ctx),
    'cli_refusals': lambda ctx: case_cli_refusals(ctx),
    'gpu_probe': lambda ctx: case_gpu_probe(ctx),
    'gpu_planner': lambda ctx: case_gpu_planner(ctx),
    'trajectory_only': lambda ctx: case_trajectory_only(ctx, SPECS['trajectory_only']),
    'packing_workers': lambda ctx: case_packing(ctx, SPECS['packing_workers']),
    'fanout_gcds': lambda ctx: case_fanout(ctx, SPECS['fanout_gcds']),
    'determinism': lambda ctx: case_determinism(ctx, SPECS['determinism']),
    'resume': lambda ctx: case_resume(ctx, SPECS['resume']),
}


def load_case_table(path: Path | None = None) -> list[dict]:
    rows = []
    for line in (path or HERE.parent / 'cases.tsv').read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        name, tier, gpus, cpus, minutes, description = (line.split('\t') + [''] * 6)[:6]
        rows.append({'name': name, 'tier': tier, 'gpus': int(gpus), 'cpus': int(cpus), 'minutes': float(minutes), 'description': description})
    return rows


def run_case(name: str, out: Path) -> bool:
    table = {row['name']: row for row in load_case_table()}
    if name not in table:
        raise SystemExit(f'unknown case {name!r}; see `bc2test list`')
    ctx = Ctx(name, out, minutes=table[name]['minutes'])
    ctx.xfail = SPECS[name].xfail if name in SPECS else ''
    print(f'== {name}: {table[name]["description"]}', flush=True)
    try:
        if name in SPECIAL:
            SPECIAL[name](ctx)
        else:
            case_campaign(ctx, SPECS[name])
    except Exception as failure:  # a harness error must still leave a metrics.json
        import traceback
        ctx.check('harness raised no exception', False, ''.join(traceback.format_exception_only(type(failure), failure)).strip())
        traceback.print_exc()
    return ctx.finish()
