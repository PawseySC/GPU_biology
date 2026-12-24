"""Compare metrics.json files against a baseline. Rules by metric group:

workload     must be identical (same inputs); a mismatch means the baseline is stale, so it fails
exact        must be identical (exit codes, counts the planner fixes, file layout, checkpoint hashes)
floor        must not fall below the baseline (largest input size that ran)
counts       identical, but only when both runs are deterministic (single worker, fixed seed)
timing       regression if the value rises by more than BOTH tolerance_percent and min_delta_seconds
memory       regression if the value rises by more than BOTH memory_tolerance_percent and memory_min_delta_gib
throughput   regression if the value falls by more than throughput_tolerance_percent (and min_delta_rate)
quality      absolute difference above quality_abs fails, only when both runs are deterministic
environment  differences are warnings (timings may not be comparable); --strict-env turns them into failures
"""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

ENVIRONMENT_KEYS = ('image_bytes', 'image_mtime', 'gpu_names', 'jax', 'jaxlib', 'jax_rocm_plugin', 'bindcraft_revision', 'cpu_model')


@dataclass
class Tolerances:
    tolerance_percent: float = 20.0
    min_delta_seconds: float = 5.0
    memory_tolerance_percent: float = 10.0
    memory_min_delta_gib: float = 0.5
    throughput_tolerance_percent: float = 20.0
    min_delta_rate: float = 0.5
    quality_abs: float = 0.05
    strict_env: bool = False

    @classmethod
    def from_environment(cls) -> 'Tolerances':
        def number(name, default):
            return float(os.environ.get(name, default))
        return cls(number('BC2_TOLERANCE_PERCENT', 20), number('BC2_MIN_DELTA_SECONDS', 5), number('BC2_MEMORY_TOLERANCE_PERCENT', 10),
                   number('BC2_MEMORY_MIN_DELTA_GIB', 0.5), number('BC2_THROUGHPUT_TOLERANCE_PERCENT', 20), number('BC2_MIN_DELTA_RATE', 0.5),
                   number('BC2_QUALITY_ABS_TOL', 0.05), os.environ.get('BC2_STRICT_ENV', '') == '1')


@dataclass
class Result:
    case: str
    regressions: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.regressions


def percent(current, baseline) -> str:
    return f'{(current - baseline) / baseline * 100:+.1f}%' if baseline else 'n/a'


def compare_metrics(baseline: dict, current: dict, tolerances: Tolerances | None = None) -> Result:
    tol = tolerances or Tolerances()
    result = Result(current.get('case', baseline.get('case', '?')))
    if baseline.get('schema') != current.get('schema'):
        result.regressions.append(f"schema {baseline.get('schema')} vs {current.get('schema')}: re-baseline")
        return result
    good = ('PASS', 'XPASS')
    if current.get('status') == 'XFAIL' and baseline.get('status') == 'XFAIL':
        result.notes.append('known defect still present (XFAIL in both runs)')
        return result
    if current.get('status') == 'XPASS' and baseline.get('status') == 'XFAIL':
        result.notes.append('known defect is fixed: remove xfail and re-baseline')
        return result
    if current.get('status') not in good:
        failed = [check['name'] for check in current.get('checks', []) if check.get('status') == 'FAIL']
        result.regressions.append(f'case failed its own checks: {", ".join(failed) or current.get("status")}')
    deterministic = bool(baseline.get('deterministic') and current.get('deterministic'))
    for group in ('workload', 'exact', 'floor', 'counts', 'timing', 'memory', 'throughput', 'quality'):
        base_group, current_group = baseline.get(group, {}), current.get(group, {})
        for key, base_value in sorted(base_group.items()):
            label = f'{group}.{key}'
            if key not in current_group:
                (result.regressions if group in ('workload', 'exact', 'floor', 'timing', 'memory', 'throughput') else result.notes).append(f'{label} missing from the current run (baseline {base_value})')
                continue
            value = current_group[key]
            if group in ('workload', 'exact') or (group == 'counts' and deterministic):
                if value != base_value:
                    result.regressions.append(f'{label} changed: baseline {base_value} -> current {value}' + (' (workload changed: re-baseline)' if group == 'workload' else ''))
            elif group == 'floor':
                if value < base_value:
                    result.regressions.append(f'{label} fell: baseline {base_value:g} -> current {value:g}')
                elif value > base_value:
                    result.notes.append(f'{label} rose: baseline {base_value:g} -> current {value:g}')
            elif group == 'counts':
                if value != base_value:
                    result.notes.append(f'{label} differs (non-deterministic case): {base_value} -> {value}')
            elif group == 'timing':
                if value - base_value > base_value * tol.tolerance_percent / 100 and value - base_value > tol.min_delta_seconds:
                    result.regressions.append(f'{label} slower: baseline {base_value:g}s -> current {value:g}s ({percent(value, base_value)})')
                elif base_value - value > base_value * tol.tolerance_percent / 100 and base_value - value > tol.min_delta_seconds:
                    result.notes.append(f'{label} faster: baseline {base_value:g}s -> current {value:g}s ({percent(value, base_value)})')
            elif group == 'memory':
                if value - base_value > base_value * tol.memory_tolerance_percent / 100 and value - base_value > tol.memory_min_delta_gib:
                    result.regressions.append(f'{label} higher: baseline {base_value:g} GiB -> current {value:g} GiB ({percent(value, base_value)})')
            elif group == 'throughput':
                if base_value - value > base_value * tol.throughput_tolerance_percent / 100 and base_value - value > tol.min_delta_rate:
                    result.regressions.append(f'{label} lower: baseline {base_value:g} -> current {value:g} ({percent(value, base_value)})')
            elif group == 'quality' and deterministic:
                if abs(value - base_value) > tol.quality_abs:
                    result.regressions.append(f'{label} moved: baseline {base_value:g} -> current {value:g} (|delta| > {tol.quality_abs})')
        for key in sorted(set(current_group) - set(base_group)):
            result.notes.append(f'{group}.{key} is new (not in the baseline)')
    base_env, current_env = baseline.get('environment', {}), current.get('environment', {})
    for key in ENVIRONMENT_KEYS:
        if base_env.get(key) not in (None, '') and base_env.get(key) != current_env.get(key):
            message = f'environment.{key} differs: {base_env.get(key)} -> {current_env.get(key)}'
            (result.regressions if tol.strict_env else result.warnings).append(message)
    return result


def load_metrics(root: Path, case: str):
    path = Path(root) / case / 'metrics.json'
    return json.loads(path.read_text()) if path.is_file() else None


def compare_roots(baseline_root: Path, current_root: Path, cases: list | None = None, tolerances: Tolerances | None = None, allow_missing=False) -> tuple[list, bool]:
    names = cases or sorted(path.parent.name for path in Path(current_root).glob('*/metrics.json'))
    results, ok = [], True
    for name in names:
        current = load_metrics(current_root, name)
        baseline = load_metrics(baseline_root, name)
        if current is None:
            results.append(Result(name, regressions=['no metrics.json in the current results']))
        elif baseline is None:
            results.append(Result(name, warnings=['no baseline for this case'] if allow_missing else [], regressions=[] if allow_missing else ['no baseline for this case (use `bc2test baseline` first)']))
        else:
            results.append(compare_metrics(baseline, current, tolerances))
        ok &= results[-1].ok
    return results, ok


def format_results(results: list) -> str:
    lines = []
    for result in results:
        lines += [f'REGRESSION: {result.case}: {message}' for message in result.regressions]
        lines += [f'WARN: {result.case}: {message}' for message in result.warnings]
        lines += [f'note: {result.case}: {message}' for message in result.notes]
        lines.append(f'{"PASS" if result.ok else "FAIL"}: {result.case}')
    return '\n'.join(lines)
