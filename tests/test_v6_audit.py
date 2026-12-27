"""Rebuild V6 tables, guard checkpoint provenance and check reproduction commands."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from experiments import v6_audit as audit, v6_confirm as confirm, v6_sampling as sampling
from experiments import v6_controls as controls
from experiments.v2_summary import ROOT, read, values
from experiments.v6_cover import SEEDS
from experiments.v6_reproduce import commands

OUT = ROOT / 'results'


class Archive(unittest.TestCase):
    def assert_table(self, name, generated):
        stored = read(OUT / f'v6_{name}.csv')
        self.assertEqual(len(stored), len(generated))
        self.assertTrue(stored)
        for i, (ref, row) in enumerate(zip(stored, generated)):
            self.assertEqual(ref.keys(), row.keys())
            for key, value in row.items():
                where = f'{name} row {i}, {key}'
                if isinstance(value, str):
                    self.assertEqual(ref[key], value, where)
                else:
                    self.assertAlmostEqual(float(ref[key]), value, places=11, msg=where)

    def test_main_and_supplementary_tables(self):
        main, summary = audit.build(OUT)
        self.assert_table('comparison', main)
        self.assert_table('cover_summary', summary)
        extra, arms = audit.supplementary(OUT, main)
        self.assert_table('extensions_comparison', extra)
        self.assert_table('extensions_summary', arms)
        self.assertEqual(len(main), 18 * len(audit.DESIGNS) * len(audit.COHORTS))
        self.assertEqual(len(extra), 18 * 2 * 2 * len(audit.COHORTS))
        for row in summary + arms:
            self.assertLessEqual(row['simultaneous'], min(row['all_strict'], row['both_scores']))
            self.assertLessEqual(max(row['all_strict'], row['both_scores']), row['runs'])

    def test_confirmation_table(self):
        rows = read(OUT / 'v6_confirm.jsonl')
        self.assert_table('confirm_summary', confirm.summarize(rows))
        self.assertTrue(set(SEEDS).isdisjoint(confirm.SEEDS))
        with self.assertRaises(ValueError):
            confirm.summarize(rows[:-1])
        duplicate = rows[:-1] + [rows[0]]
        with self.assertRaises(ValueError):
            confirm.summarize(duplicate)

    def test_paired_controls(self):
        ref = confirm.summarize(read(OUT / 'v6_confirm.jsonl'))
        for design in controls.DESIGNS:
            rows = controls.summarize(OUT,design)
            self.assert_table('controls_'+design, rows)
            self.assertEqual(len(rows), (len(controls.CONTROLS)+1)*len(audit.POLICIES))
            full = [r for r in rows if r['arm']=='full']
            paired = [dict(r,arm='full') for r in ref
                      if r['design']==design and r['arm']=='smooth']
            self.assertEqual(full,paired)

    def test_tampered_checkpoints(self):
        original = read(OUT / 'v6_cover_natural.jsonl')[0]
        audit.validate_run(original, 'natural')
        for change in ('selection', 'layers', 'penalty', 'history', 'leak', 'trend', 'extra'):
            with self.subTest(change=change), self.assertRaises(ValueError):
                row = deepcopy(original)
                if change == 'selection':
                    row['selection']['joint'] += 1
                elif change == 'layers':
                    chosen = row['results'][str(row['selection']['joint'])]
                    chosen['layers'][0]['net_r'] *= -1.
                elif change == 'penalty':
                    row['penalties'][0]['row'] += 1.e-6
                elif change == 'history':
                    row['history'].pop()
                elif change == 'leak':
                    row['history'][0]['test_auc'] = .99
                elif change == 'trend':
                    row['history'][0]['trends'] = (row['history'][0]['trends'] + 1) % 5
                else:
                    row['results']['999'] = next(iter(row['results'].values()))
                audit.validate_run(row, 'natural')

    def test_development_records(self):
        pilot = read(OUT / 'v6_cover_dev.jsonl')
        self.assertCountEqual([(x['design'], x['seed']) for x in pilot],
                              product(('natural', 'sqrt'), range(8301, 8307)))
        for row in pilot:
            self.assertEqual(set(row), {'seed','design','initial','history','selection'})
            audit.check_history(row)
        designs = read(OUT / 'v6_sampling_dev.csv')
        self.assertCountEqual([(x['design'], int(x['seed'])) for x in designs],
                              product(sampling.DESIGNS, sampling.DEV))
        self.assertTrue(set(sampling.DEV).isdisjoint(SEEDS + confirm.SEEDS))
        for row in designs:
            self.assertFalse(any('test' in k for k in row))
            self.assertEqual(sum(int(row[f'n_{k}']) for k in range(1,8)), 1200)

    def test_inference_records(self):
        rows = read(OUT / 'v6_inference.csv')
        self.assertCountEqual([(int(r['seed']), int(r['n']), int(r['repeat'])) for r in rows],
                              product(SEEDS[:3], (1,32,400), range(5)))
        err = values(rows, 'max_error')
        self.assertTrue(np.all((0 <= err) & (err <= 2.e-6)))
        for mode, clock in product(('fast','reference'), ('cpu','wall')):
            self.assertTrue(np.all(values(rows, mode+'_'+clock) > 0.))

    def test_reproduce_arguments(self):
        data, out = Path('sample pools'), Path('new runs')
        train, verify = [list(commands(data, out, flag)) for flag in (False, True)]
        for cmd in train + verify:
            self.assertEqual(cmd[:2], [sys.executable, '-m'])
            self.assertEqual(cmd[-2:], ['--out', str(out)])
            if cmd[2] == 'experiments.v6_audit':
                self.assertNotIn('--data-dir', cmd)
                self.assertIn('--extensions', cmd)
            else:
                self.assertEqual(cmd[cmd.index('--data-dir')+1], str(data))
                if cmd in verify:
                    self.assertIn('--summary', cmd)
        self.assertEqual(train[-1], verify[-1])
        self.assertEqual(train[-1][2], 'experiments.v6_audit')
        self.assertEqual([c[c.index('--method')+1] for c in train if '--method' in c],
                         ['smooth','refit'])
        self.assertIn('experiments.v6_inference', [c[2] for c in train])
        self.assertNotIn('experiments.v6_inference', [c[2] for c in verify])
