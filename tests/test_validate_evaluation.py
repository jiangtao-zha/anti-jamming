import csv
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import call, patch

import numpy as np

import validate_evaluation as evaluation
from utils.test_contract import FORBIDDEN_ALGORITHM_KEYS


class EvaluationInputTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.output_dir = Path(stack.enter_context(TemporaryDirectory()))
        rng = np.random.default_rng(7)
        self.template = rng.normal(size=16).astype(complex)
        self.target = np.zeros(128, dtype=complex)
        self.target[40:56] = self.template
        self.received = self.target + 0.1 * rng.normal(size=128)
        self.config = {
            'C': 1.0, 'Fs': 1.0, 'N': 128, 'M': 1, 'pulse_samples': 16,
            'target_start_idx': 40, 'target_idx': 48, 'target_dist': 17,
            'jam_info': {'label': 'fixture'},
        }
        stack.enter_context(patch.object(evaluation, 'JAMMERS', ['fixture']))
        stack.enter_context(patch.object(evaluation, 'get_phase1_radar_params', return_value=self.config))
        stack.enter_context(patch.object(evaluation, 'RadarEnvironment', return_value=SimpleNamespace(
            generate_target_signal=lambda: self.template,
        )))
        stack.enter_context(patch.object(evaluation.JammerLoader, 'load', return_value=SimpleNamespace(
            generate=lambda **_: {'received': self.received, 'target': self.target},
        )))

    def test_candidate_inputs_and_identity_are_isolated(self):
        observed_inputs = []

        def mutate(inputs):
            inputs['Srt_matrix'][0, 0] += 1
            inputs['St_base'][0] += 100
            return inputs['Srt_matrix'], inputs['St_base']

        def observe(inputs):
            self.assertFalse(FORBIDDEN_ALGORITHM_KEYS.intersection(inputs))
            np.testing.assert_array_equal(inputs['St_base'], self.template)
            observed_inputs.append(inputs['Srt_matrix'][0].copy())
            return inputs['Srt_matrix'], inputs['St_base']

        def lookup(name):
            return {'mutate': mutate, 'observe': observe}[name]

        candidates = ['Identity', 'mutate', 'adapt_filter', 'observe']
        stub_types = {name: name for name in candidates[1:]}
        stub_params = {name: {} for name in candidates[1:]}
        original_received = self.received.copy()
        original_target = self.target.copy()
        original_template = self.template.copy()
        with (
            patch.object(evaluation, 'ALGORITHMS', candidates),
            patch.object(evaluation, 'ALGORITHM_TYPES', stub_types),
            patch.object(evaluation, 'ALGORITHM_PARAMS', stub_params),
            patch.object(evaluation, 'get_antijam_func', side_effect=lookup) as get_adapter,
        ):
            rows, summary, _ = evaluation.run_matrix(self.output_dir, seeds=[7])

        self.assertEqual(len(observed_inputs), 8)
        for received, target in zip(observed_inputs[::2], observed_inputs[1::2]):
            np.testing.assert_array_equal(received, original_received)
            np.testing.assert_array_equal(target, original_target)
        np.testing.assert_array_equal(self.received, original_received)
        np.testing.assert_array_equal(self.target, original_target)
        np.testing.assert_array_equal(self.template, original_template)
        self.assertNotIn(call('adapt_filter'), get_adapter.call_args_list)
        self.assertTrue(all(row['oracle_input_status'] == 'PASS' for row in rows))
        baseline_rows = [row for row in rows if row['algorithm'] in ('Identity', 'observe')]
        self.assertTrue(all(row['interface_ok'] and row['delta_sinr_db'] == 0 for row in baseline_rows))
        blocked = [row for row in summary if row['Algorithm'] == 'adapt_filter']
        self.assertEqual(len(blocked), 4)
        self.assertTrue(all(row['Conclusion'] == 'Blocked oracle-risk' for row in blocked))
        with (self.output_dir / 'oracle_check.csv').open(newline='') as file:
            audits = list(csv.DictReader(file))
        self.assertEqual(len(audits), 4)
        self.assertTrue(all(row['target_idx_in_radar_par'] == 'False' for row in audits))
        self.assertTrue(all(row['oracle_input_status'] == 'PASS' for row in audits))

    def test_reintroduced_truth_stops_before_dispatch(self):
        build_input = evaluation._whitelist_radar_par

        def leak(config, received, template):
            return {**build_input(config, received, template), 'target_idx': config['target_idx']}

        with (
            patch.object(evaluation, '_whitelist_radar_par', side_effect=leak),
            patch.object(evaluation, 'get_antijam_func') as get_adapter,
        ):
            with self.assertRaisesRegex(ValueError, 'target_idx'):
                evaluation.run_matrix(self.output_dir, seeds=[7])
        get_adapter.assert_not_called()
        self.assertFalse((self.output_dir / 'metrics.csv').exists())

    def test_extra_preset_uses_frozen_parameters_and_leaves_defaults_intact(self):
        dispatched = []

        def variant(inputs, **params):
            self.assertFalse(FORBIDDEN_ALGORITHM_KEYS.intersection(inputs))
            dispatched.append(params)
            return inputs['Srt_matrix'], inputs['St_base']

        with (
            patch.object(evaluation, 'ALGORITHMS', ['Identity']),
            patch.object(evaluation, 'get_antijam_func', return_value=variant) as get_adapter,
        ):
            rows, _, _ = evaluation.run_matrix(
                self.output_dir / 'extended', seeds=[7], extra_actions={'WLN preset': ('WLN', {'par1': 0.6})}
            )
            defaults, _, _ = evaluation.run_matrix(self.output_dir / 'defaults', seeds=[7])
            with self.assertRaisesRegex(ValueError, 'overlaps a reference action'):
                evaluation.run_matrix(self.output_dir / 'duplicate', seeds=[7], extra_actions={
                    'Identity': ('WLN', {'par1': 0.6}),
                })

        self.assertEqual(get_adapter.call_args_list, [call('WLN')] * 4)
        self.assertEqual(dispatched, [{'par1': 0.6}] * 8)
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(row['evaluation_status'] == 'PASS' for row in rows))
        self.assertEqual([row['algorithm'] for row in defaults], ['Identity'] * 4)

    def test_audited_matrix_checks_actual_inputs_and_records_equivalent_outputs(self):
        def passthrough(inputs):
            return inputs['Srt_matrix'], inputs['St_base']

        whitelist = evaluation._whitelist_radar_par

        def changed_input(config, received, template):
            inputs = whitelist(config, received, template)
            inputs['Srt_matrix'][0, 0] += 1
            return inputs

        contract = {'jammer_comparable': True, 'measured_jsr_db': 0.0}
        with (
            patch.object(evaluation, 'ALGORITHMS', ['Identity']),
            patch.object(evaluation, '_jammer_contract', return_value=contract),
        ):
            rows, _, _ = evaluation.run_matrix(
                self.output_dir / 'paired', [7], extra_actions={'pass': (passthrough, {})}, audit_inputs=True,
            )
            for original, candidate in zip(rows[::2], rows[1::2], strict=True):
                for field in ('config_sha256', 'trial_sha256', 'output_sha256'):
                    self.assertEqual(len(original[field]), 64)
                    self.assertEqual(original[field], candidate[field])
            with patch.object(evaluation, '_whitelist_radar_par', side_effect=changed_input):
                with self.assertRaisesRegex(ValueError, 'differs from common observation'):
                    evaluation.run_matrix(self.output_dir / 'changed', [7], audit_inputs=True)
