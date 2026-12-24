"""Unit tests for the harness itself. They need no GPU and no BindCraft run.

    python3 -m unittest discover -s tests/unit -v                      # from bindcraft2/, host python
    apptainer exec <sif> env PYTHONPATH=$PWD/tests python -m unittest discover -s tests/unit -v   # inside the image
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from bc2test import capacity, cases, collect, compare  # noqa: E402

PROJECT = HERE / 'data' / 'project'  # a trimmed real binder campaign (1 trajectory, 2 refolds, 1 accepted)
HPDL1 = Path(capacity.HPDL1)


def metrics(**groups):
    base = {'schema': 1, 'case': 'demo', 'status': 'PASS', 'deterministic': False, 'checks': [], 'environment': {}}
    base.update({key: {} for key in ('workload', 'exact', 'floor', 'counts', 'timing', 'memory', 'throughput', 'quality')})
    base.update(groups)
    return base


class CollectTests(unittest.TestCase):
    def test_project_facts(self):
        facts = collect.collect_project(PROJECT)
        self.assertEqual((facts['trajectory_rows'], facts['refold_rows'], facts['ranked_rows'], facts['ranked_cifs'], facts['accepted']), (1, 2, 1, 1, 1))
        self.assertTrue(all(facts['files'].values()))
        self.assertIn('accepted.i_pTM', facts['quality'])
        self.assertEqual(len(facts['ranked_sequences']), 1)
        self.assertTrue(facts['metadata']['checkpoints'])

    def test_empty_folder_gives_empty_facts(self):
        with tempfile.TemporaryDirectory() as folder:
            facts = collect.collect_project(Path(folder))
        self.assertEqual((facts['trajectory_rows'], facts['accepted'], facts['ranked_cifs']), (0, 0, 0))
        self.assertFalse(any(facts['files'].values()))

    def test_log_parsing(self):
        gpu_less = 'Traceback (most recent call last):\n  ...\nJax plugin configuration error: No AMD GPUs were found, skipping ROCm plugin initialization\n'
        self.assertEqual(collect.parse_log(gpu_less)['tracebacks'], 0)
        real = gpu_less + 'Traceback (most recent call last):\nValueError: boom\n'
        self.assertEqual(collect.parse_log(real)['tracebacks'], 1)
        log = collect.parse_log('campaign fan-out: 8 design workers on GPUs 0,1,2,3\ncampaign done: 5 accepted design(s) after 9 trajectories\nRESOURCE_EXHAUSTED: oom\n')
        self.assertEqual((log['fan_out_workers'], log['fan_out_gpus'], log['done_accepted'], log['done_trajectories'], log['oom_messages']), (8, 4, 5, 9, 1))


class CompareTests(unittest.TestCase):
    def regressions(self, baseline, current, **tolerance):
        return compare.compare_metrics(baseline, current, compare.Tolerances(**tolerance)).regressions

    def test_identical_passes(self):
        base = metrics(workload={'sha': 'a'}, exact={'exit': 0}, floor={'largest_ok_n': 768}, timing={'wall_s': 100.0}, memory={'peak_gib': 20.0})
        self.assertEqual(self.regressions(base, base), [])

    def test_workload_and_exact_must_match(self):
        base = metrics(workload={'sha': 'a'}, exact={'workers': 8})
        self.assertEqual(len(self.regressions(base, metrics(workload={'sha': 'b'}, exact={'workers': 8}))), 1)
        self.assertEqual(len(self.regressions(base, metrics(workload={'sha': 'a'}, exact={'workers': 4}))), 1)

    def test_floor_may_rise_but_not_fall(self):
        base = metrics(floor={'largest_ok_n': 768})
        self.assertEqual(len(self.regressions(base, metrics(floor={'largest_ok_n': 736}))), 1)
        result = compare.compare_metrics(base, metrics(floor={'largest_ok_n': 800}))
        self.assertTrue(result.ok and any('rose' in note for note in result.notes))

    def test_timing_needs_both_percent_and_absolute(self):
        base = metrics(timing={'wall_s': 100.0, 'short_s': 2.0})
        self.assertEqual(self.regressions(base, metrics(timing={'wall_s': 119.0, 'short_s': 2.0})), [])  # under 20 %
        self.assertEqual(len(self.regressions(base, metrics(timing={'wall_s': 130.0, 'short_s': 2.0}))), 1)
        self.assertEqual(self.regressions(base, metrics(timing={'wall_s': 100.0, 'short_s': 4.0})), [])  # +100 % but under 5 s

    def test_memory_and_throughput(self):
        self.assertEqual(len(self.regressions(metrics(memory={'peak_gib': 20.0}), metrics(memory={'peak_gib': 23.0}))), 1)
        self.assertEqual(self.regressions(metrics(memory={'peak_gib': 20.0}), metrics(memory={'peak_gib': 21.0})), [])
        self.assertEqual(len(self.regressions(metrics(throughput={'per_hour': 10.0}), metrics(throughput={'per_hour': 7.0}))), 1)

    def test_counts_and_quality_only_gate_deterministic_runs(self):
        base = metrics(counts={'accepted': 3}, quality={'accepted.i_pTM': 0.80})
        current = metrics(counts={'accepted': 2}, quality={'accepted.i_pTM': 0.60})
        self.assertEqual(self.regressions(base, current), [])
        self.assertEqual(len(self.regressions({**base, 'deterministic': True}, {**current, 'deterministic': True})), 2)

    def test_missing_metric_is_a_regression_for_gated_groups(self):
        self.assertEqual(len(self.regressions(metrics(timing={'wall_s': 10.0}), metrics())), 1)

    def test_own_failure_is_a_regression(self):
        failing = metrics(status='FAIL', checks=[{'name': 'campaign exits 0', 'status': 'FAIL', 'detail': ''}])
        self.assertIn('campaign exits 0', self.regressions(metrics(), failing)[0])

    def test_xfail_transitions(self):
        passed, expected, fixed = metrics(), metrics(status='XFAIL'), metrics(status='XPASS')
        self.assertTrue(compare.compare_metrics(expected, expected).ok)
        result = compare.compare_metrics(expected, fixed)
        self.assertTrue(result.ok and 'fixed' in result.notes[0])
        self.assertFalse(compare.compare_metrics(passed, expected).ok)  # PASS -> XFAIL is a regression

    def test_environment_difference_warns_unless_strict(self):
        base, current = metrics(environment={'jax': '0.11.0'}), metrics(environment={'jax': '0.12.0'})
        result = compare.compare_metrics(base, current)
        self.assertTrue(result.ok and result.warnings)
        self.assertFalse(compare.compare_metrics(base, current, compare.Tolerances(strict_env=True)).ok)

    def test_schema_mismatch(self):
        self.assertIn('re-baseline', self.regressions(metrics(), {**metrics(), 'schema': 2})[0])

    def test_compare_roots(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for side, wall in (('base', 100.0), ('now', 200.0)):
                (root / side / 'demo').mkdir(parents=True)
                (root / side / 'demo' / 'metrics.json').write_text(json.dumps(metrics(timing={'wall_s': wall})))
            (root / 'now' / 'orphan').mkdir()
            (root / 'now' / 'orphan' / 'metrics.json').write_text(json.dumps(metrics()))
            results, ok = compare.compare_roots(root / 'base', root / 'now')
            self.assertFalse(ok)
            by_case = {result.case: result for result in results}
            self.assertFalse(by_case['demo'].ok)
            self.assertIn('no baseline', by_case['orphan'].regressions[0])
            self.assertTrue(compare.compare_roots(root / 'base', root / 'now', ['orphan'], allow_missing=True)[1])
            self.assertIn('REGRESSION: demo', compare.format_results(results))


class FinishTests(unittest.TestCase):
    def finish(self, xfail, detail=''):
        with tempfile.TemporaryDirectory() as folder:
            ctx = cases.Ctx('demo', Path(folder), minutes=1)
            ctx.xfail = xfail
            ctx.check('campaign accepted', not detail, detail)
            ok = ctx.finish()
            return ok, json.loads((Path(folder) / 'metrics.json').read_text())['status']

    def test_statuses(self):
        self.assertEqual(self.finish(''), (True, 'PASS'))
        self.assertEqual(self.finish('', 'boom'), (False, 'FAIL'))
        self.assertEqual(self.finish('confidence_floor', 'refused: confidence_floor'), (True, 'XFAIL'))
        self.assertEqual(self.finish('confidence_floor', 'some other error'), (False, 'FAIL'))
        self.assertEqual(self.finish('confidence_floor'), (True, 'XPASS'))


class PermissiveOverrideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = json.loads((PROJECT / 'campaign_metadata.json').read_text())['settings']
        cls.overrides = cases.permissive_overrides(cls.settings)

    def test_stage_and_final_gates_are_opened(self):
        self.assertEqual(self.overrides['min_iptm_final'], 0)
        self.assertEqual(self.overrides['min_plddt_screen'], 0)
        self.assertNotIn('max_trajectories', self.overrides)  # not a gate

    def test_fraction_gates_stay_at_or_below_one(self):
        for key in set(self.overrides) & cases.FRACTION_SETTINGS:
            self.assertLessEqual(self.overrides[key], 1.0, key)
        for name, entry in self.overrides['filters'].items():
            if name.endswith('_Fraction'):
                self.assertLessEqual(entry['threshold'], 1.0, name)

    def test_filter_overrides_carry_higher_and_mandatory(self):
        # the campaign's `filters` block replaces the core entry; a bare threshold left unmeasured filters mandatory with higher=True
        filters = self.overrides['filters']
        self.assertTrue(filters)
        for name, entry in filters.items():
            self.assertIs(entry['mandatory'], False, name)
            self.assertIn('higher', entry, name)
        self.assertIs(filters['Backbone_Clashes']['higher'], False)  # the core entry has no `mandatory` key at all
        self.assertEqual(filters['Backbone_Clashes']['threshold'], 1e9)

    def test_booleans_and_infinite_filters_are_skipped(self):
        out = cases.permissive_overrides({'min_plddt_final': True, 'filters': {'F': {'threshold': 'Infinity', 'higher': False}}})
        self.assertEqual(out, {})


class CaseTableTests(unittest.TestCase):
    def test_table_matches_implementations(self):
        rows = cases.load_case_table()
        names = [row['name'] for row in rows]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), set(cases.SPECS) | set(cases.SPECIAL))
        for row in rows:
            self.assertIn(row['tier'], {'cli', 'gpu', 'func', 'prop', 'scale'}, row['name'])
            self.assertGreaterEqual(row['gpus'], 1, row['name'])
            self.assertGreater(row['minutes'], 0, row['name'])

    def test_registry_file_parses(self):
        registry = json.loads((HERE.parent / 'expected_registry.json').read_text())
        self.assertTrue(registry)

    def test_shell_scripts_read_the_same_columns(self):
        text = (HERE.parent / 'bc2_regression.sbatch').read_text()
        self.assertIn('read -r case_name tier gpus cpus', text)


class CapacityTests(unittest.TestCase):
    def test_planner_ceiling_matches_the_documented_832(self):
        self.assertEqual(capacity.planner_ceiling_n(64.0), 832)
        self.assertGreater(capacity.planner_estimate_gb(1024), 64)

    def test_geometry_is_bucketed(self):
        self.assertEqual(capacity.rung_geometry('target', 512, 80), {'target_len': 512 - 96, 'binder_len': 80})
        self.assertEqual(capacity.rung_geometry('binder', 512), {'target_len': 115, 'binder_len': 512 - 128})
        self.assertEqual(capacity.derived_limits(768)['max_target_residues_by_binder_length']['80'], 768 - 96)

    def row(self, n, outcome):
        return {'n_padded': n, 'outcome': outcome}

    def test_classify(self):
        facts = {'trajectory_rows': 1, 'log': {'tracebacks': 0, 'lost_workers': 0, 'oom_messages': 0}}
        self.assertEqual(capacity.classify(0, False, facts), 'OK')
        self.assertEqual(capacity.classify(0, True, facts), 'TIMEOUT')
        self.assertEqual(capacity.classify(1, False, {**facts, 'log': {**facts['log'], 'oom_messages': 1}}), 'OOM')
        self.assertEqual(capacity.classify(1, False, facts), 'ERROR')
        self.assertEqual(capacity.classify(0, False, {**facts, 'trajectory_rows': 0}), 'ERROR')

    def test_bracket_and_next_sizes(self):
        rows = [self.row(256, 'OK'), self.row(512, 'OK'), self.row(1024, 'OOM')]
        self.assertEqual(capacity.bracket(rows), (512, 1024))
        picked = capacity.next_sizes(rows, 3, 2048)
        self.assertTrue(picked and all(512 < n < 1024 and n % 32 == 0 for n in picked))
        self.assertEqual(capacity.next_sizes([self.row(256, 'OK')], 3, 2048), [384, 512, 640])  # nothing failed yet: climb
        self.assertEqual(capacity.next_sizes([self.row(256, 'OK')], 3, 512), [384, 512])  # the cap holds
        below = capacity.next_sizes([self.row(256, 'OOM')], 2, 2048)  # nothing passed: descend
        self.assertTrue(below and all(n < 256 for n in below))
        self.assertEqual(capacity.next_sizes([self.row(512, 'OK'), self.row(544, 'OOM')], 3, 2048), [])  # converged

    def residues(self, path):
        seen = []
        for line in Path(path).read_text().splitlines():
            if line.startswith('ATOM') and (line[21], int(line[22:26])) not in seen:
                seen.append((line[21], int(line[22:26])))
        return seen

    def test_tiled_target_has_exact_length_without_overlap(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'tiny.pdb'
            lines = []
            for number, x in ((1, 0.0), (2, 3.8), (3, 7.6)):
                for atom, dx in (('N', 0.0), ('CA', 1.0)):
                    lines.append(f'ATOM  {len(lines) + 1:5d}  {atom:<3s} GLY A{number:4d}    {x + dx:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           {atom[0]}\n')
            source.write_text(''.join(lines) + 'END\n')
            target = Path(folder) / 'tiled.pdb'
            self.assertEqual(capacity.write_tiled_target(target, 8, source=source), 8)
            residues = self.residues(target)
            self.assertEqual((len(residues), len(set(residues))), (8, 8))
            serials = [int(line[6:11]) for line in target.read_text().splitlines() if line.startswith('ATOM')]
            self.assertEqual(serials, sorted(set(serials)))
            xs = {int(line[22:26]): float(line[30:38]) for line in target.read_text().splitlines() if line.startswith('ATOM') and line[12:16].strip() == 'CA'}
            self.assertGreater(xs[4] - xs[3], 10.0)  # copies are separated along x

    @unittest.skipUnless(HPDL1.is_file(), 'hPDL1.pdb is only inside the image')
    def test_tiled_real_target(self):
        with tempfile.TemporaryDirectory() as folder:
            for length in (115, 416, 1024):
                path = Path(folder) / f't{length}.pdb'
                capacity.write_tiled_target(path, length)
                self.assertEqual(len(self.residues(path)), length)


if __name__ == '__main__':
    shutil.rmtree(HERE.parent / 'bc2test' / '__pycache__', ignore_errors=True)
    unittest.main()
