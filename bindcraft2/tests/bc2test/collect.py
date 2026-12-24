"""Read a finished (or failed) BindCraft2 campaign folder and its console log into metrics."""
import csv
import hashlib
import json
import re
from pathlib import Path

from .common import as_float

TRAJECTORIES = Path('1_Trajectories') / '!_Trajectories.csv'
REFOLDED = Path('2_Refolded') / '!_Refolded.csv'
RANKED = Path('3_Ranked') / '!_Ranked.csv'

# Summary rows kept as quality metrics: (scope, metric). `accepted` scope = final ranked designs.
QUALITY_METRICS = [('accepted', name) for name in ('i_pTM', 'pLDDT', 'pTM', 'i_pAE', 'Unbound_Binder_pLDDT', 'Target_pLDDT', 'Binder_RMSD')]

LOG_PATTERNS = {
    'preflight_lines': r'^campaign preflight:',
    'refused': r'^campaign refused:',
    'tracebacks': r'^Traceback \(most recent call last\)',
    'lost_workers': r'campaign lost design worker',
    'oom_messages': r'RESOURCE_EXHAUSTED|[Oo]ut of memory|out of memory',
    'subbatch_narrowed': r'trying a narrower shard',
    'chunked_fallbacks': r'using the chunked route for this shape instead',
    'attention_fallbacks': r'attention .* at \d+ padded residues; using the',
    'desperation_rungs': r'^desperation: rung',
    'compile_without_lock': r'compiling without the lock',
}


def read_csv(path: Path) -> list[dict]:
    try:
        with open(path, newline='') as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def parse_timing(cell: str) -> dict:
    return {name: value for name, _, value in (pair.partition('=') for pair in (cell or '').split(';')) if name}


def histogram(rows, column) -> dict:
    counts: dict = {}
    for row in rows:
        key = (row.get(column) or '').strip() or '-'
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def columns_digest(path: Path) -> str:
    try:
        with open(path, newline='') as handle:
            header = handle.readline().strip()
    except OSError:
        return ''
    return hashlib.sha256(header.encode()).hexdigest()[:12]


def read_summary(project: Path) -> dict:
    values = {}
    for row in read_csv(project / 'summary.csv'):
        mean = as_float(row.get('mean'))
        if mean is not None:
            values[f"{row['scope']}.{row['metric']}"] = mean
    return values


def parse_log(text: str) -> dict:
    facts = {name: len(re.findall(pattern, text, flags=re.M)) for name, pattern in LOG_PATTERNS.items()}
    facts['tracebacks'] -= len(re.findall(r'No AMD GPUs were found, skipping ROCm plugin initialization', text))  # printed on GPU-less hosts only
    fan_out = re.search(r'campaign fan-out: (\d+) design workers on GPUs ([\d,]+)', text)
    facts['fan_out_workers'] = int(fan_out.group(1)) if fan_out else 1
    facts['fan_out_gpus'] = len(set(fan_out.group(2).split(','))) if fan_out else 1
    done = re.search(r'campaign done: (\d+) accepted design\(s\) after (\d+) trajector', text)
    facts['done_accepted'] = int(done.group(1)) if done else None
    facts['done_trajectories'] = int(done.group(2)) if done else None
    facts['stopped_early'] = len(re.findall(r'^campaign stopped', text, flags=re.M))
    target = re.search(r'target (\S+) \(\w+\) \| (\d+) residues', text)
    facts['target_residues'] = int(target.group(2)) if target else None
    return facts


def collect_project(project: Path, log_text: str = '') -> dict:
    """Facts about one project folder. Missing pieces give empty values rather than errors."""
    project = Path(project)
    trajectories = read_csv(project / TRAJECTORIES)
    refolded = read_csv(project / REFOLDED)
    ranked = read_csv(project / RANKED)
    stamps = [parse_timing(row.get('Timing', '')) for row in trajectories]
    design_seconds = [(as_float(stamp.get('design'), 0.0), stamp.get('compiled') == '1') for stamp in stamps if stamp]
    reprediction = [as_float(parse_timing(row.get('Timing', '')).get('reprediction'), 0.0) for row in refolded]
    all_stamps = [stamp for stamp in stamps + [parse_timing(row.get('Timing', '')) for row in refolded] if stamp.get('start')]
    starts = [as_float(stamp['start']) for stamp in all_stamps]
    ends = [as_float(stamp['start']) + as_float(stamp.get('design') or stamp.get('reprediction'), 0.0) for stamp in all_stamps]
    wall = (max(ends) - min(starts)) if starts else 0.0
    cold = [seconds for seconds, compiled in design_seconds if compiled]
    warm = [seconds for seconds, compiled in design_seconds if not compiled]
    metadata = {}
    try:
        metadata = json.loads((project / 'campaign_metadata.json').read_text())
    except (OSError, ValueError):
        pass
    state = {}
    try:
        state = json.loads((project / '.campaign_state.json').read_text())
    except (OSError, ValueError):
        pass
    summary = read_summary(project)
    ranked_cifs = sorted(path.name for path in (project / '3_Ranked').glob('*.cif')) if (project / '3_Ranked').is_dir() else []
    facts = {
        'files': {
            'trajectories_csv': (project / TRAJECTORIES).is_file(), 'refolded_csv': (project / REFOLDED).is_file(),
            'ranked_csv': (project / RANKED).is_file(), 'summary_csv': (project / 'summary.csv').is_file(),
            'metadata': (project / 'campaign_metadata.json').is_file(), 'state': (project / '.campaign_state.json').is_file(),
        },
        'trajectory_rows': len(trajectories),
        'terminated': histogram(trajectories, 'terminated'),
        'refold_rows': len(refolded),
        'refold_outcomes': histogram(refolded, 'outcome'),
        'ranked_rows': len(ranked),
        'ranked_cifs': len(ranked_cifs),
        'accepted': int(state.get('accepted', summary.get('campaign.accepted_designs', len(ranked)))),
        'workers_seen': sorted({stamp.get('worker', '') for stamp in stamps if stamp}),
        'compiled_trajectories': len(cold),
        'columns': {'trajectories': columns_digest(project / TRAJECTORIES), 'refolded': columns_digest(project / REFOLDED), 'ranked': columns_digest(project / RANKED)},
        'timing': {
            'campaign_wall_s': round(wall, 2),
            'design_s_total': round(sum(seconds for seconds, _ in design_seconds), 2),
            'reprediction_s_total': round(sum(reprediction), 2),
            'trajectory_cold_s_mean': round(sum(cold) / len(cold), 2) if cold else None,
            'trajectory_warm_s_mean': round(sum(warm) / len(warm), 2) if warm else None,
        },
        'throughput': {'trajectories_per_hour': round(len(trajectories) / wall * 3600, 2) if wall > 0 and trajectories else None},
        'quality': {f'{scope}.{name}': summary[f'{scope}.{name}'] for scope, name in QUALITY_METRICS if f'{scope}.{name}' in summary},
        'summary': summary,
        'ranked_sequences': [row.get('Binder_Sequence', '') for row in ranked],
        'trajectory_hashes': sorted(row.get('hash', '') for row in trajectories),
        'metadata': {
            'revision': metadata.get('revision'), 'version': metadata.get('version'), 'settings_digest': metadata.get('settings_digest'),
            'checkpoints': {Path(path).name: digest for path, digest in (metadata.get('checkpoints') or {}).items()},
            'resolved': metadata.get('resolved') or {},
        },
    }
    facts['log'] = parse_log(log_text)
    return facts


def flatten(prefix: str, value, out: dict) -> dict:
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(f'{prefix}.{key}' if prefix else str(key), item, out)
    else:
        out[prefix] = value
    return out
