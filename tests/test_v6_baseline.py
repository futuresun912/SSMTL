"""Validate frozen replay settings, validation-only epoch selection and sample budgets."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments import v6_baseline as replay
from experiments.v2_summary import check, read, values
from experiments.v5_audit import validate_scores
from experiments.v5_shallow import config_of


def archived(name):
    rows = check(read(replay.ROOT / 'results' / f'v6_baseline_{name}.jsonl'), replay.SEEDS)
    dataset = name.split('_')[0]
    n = 1000 if name in replay.REGRESSION else replay.SETTINGS[dataset][0]
    for row in rows:
        if (row['dataset'] != dataset or
                (row['n_train'], row['n_val'], row['n_test']) != (3*n//5, n//5, n//5)):
            raise ValueError('Dataset or original sample budget mismatch')
    return rows


class Baseline(unittest.TestCase):
    def test_matrix_presets(self):
        for name in replay.REGRESSION:
            rows = archived(name)
            frozen = replay.preset(name)
            for row in rows:
                self.assertEqual(config_of(row), frozen)
                self.assertEqual((row['mode'], row['variant'], row['h'], row['phi']),
                                 ('full', 'full', 2, 2.))
                self.assertEqual(row['converged'], 1)
                self.assertAlmostEqual(row['row_zero'], 1.-row['active_rows']/row['features'])
                self.assertTrue(0. <= row['row_zero'] <= row['entry_zero'] <= 1.)
            for metric in ('nmse', 'mae', 'ev'):
                values(rows, metric)  # Raises on non-finite entries.

    def test_image_and_sensor(self):
        for name in replay.DEEP:
            for row in archived(name):
                validate_scores(row, replay.SETTINGS[name][1])
                self.assertTrue(row['direct'])
                self.assertEqual((row['gamma1'], row['gamma2'], row['phi']), (1e-6, 1e-5, 2.))
                winner = max(row['history'], key=lambda h: h['val_acc'] + h['val_auc'])
                self.assertEqual({k: row[k] for k in winner}, winner)

    def test_cover_allocation(self):
        natural, sqrt = map(archived, replay.COVER)
        for a, b in zip(natural, sqrt):
            self.assertEqual(a['validation_counts'], b['validation_counts'])
            self.assertEqual(a['counts'], [437, 585, 74, 5, 20, 36, 43])
            self.assertEqual(b['counts'], [344, 397, 141, 37, 74, 99, 108])
            self.assertEqual(sum(a['validation_counts']), 400)
            np.testing.assert_array_equal(a['prior'], np.zeros(7))
            np.testing.assert_allclose(b['prior'], replay.cover.prior_shift(
                b['validation_counts'], b['counts']).numpy())
            for row, design in ((a, 'natural'), (b, 'sqrt')):
                validate_scores(row, 7)
                self.assertEqual((row['method'], row['design']), ('full', design))
                self.assertEqual({k: row[k] for k in vars(replay.cover.REG)},
                                 vars(replay.cover.REG))
                winner = max(row['history'], key=lambda h: h['auc'])
                self.assertEqual((row['val_auc'], row['best_epoch']),
                                 (winner['auc'], winner['epoch']))

    def test_cover_stops_before_control_and_refit(self):
        def experiment(x, y, seed, design):
            yield dict(method='full', counts=[1200], seed=seed, design=design)
            self.fail('Should not evaluate other arms')

        with TemporaryDirectory() as folder, patch.object(replay.cover, 'experiment', experiment):
            np.savez(Path(folder) / 'cover.npz', X=[1], y=[0])
            row, = replay.evaluate(Path(folder), 'cover_natural', seeds=[123])
            self.assertEqual(row['design'], 'natural')
            self.assertEqual(row['n_train'], 1200)
