"""Verify the stored claims and reject corrupted experiment records."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stdout
import io

from experiments.v2_summary import ROOT, read, save
from experiments.v8_audit import check_table, verify, validate
from experiments.v8_stable import summarize
from experiments.v8_reproduce import commands

RESULTS = ROOT/'results'


class Archive(unittest.TestCase):
    def test_complete_archive_and_each_comparison(self):
        with redirect_stdout(io.StringIO()):
            tables = verify(RESULTS,check_only=True)
        rows = tables['comparison']
        self.assertEqual(len(rows),2*4*3*18)
        for row in rows:
            hi = row['metric'] in ('acc','auc','ev')
            self.assertEqual(row['meets'],int(row['mean']>=float(row['paper']) if hi
                                               else row['mean']<=float(row['paper'])))
            self.assertEqual(row['runs'],20 if row['cohort']=='combined' else 10)
            voice = row['dataset']=='parkinsons' and row['voice']=='recalibrated'
            self.assertEqual(row['first_seed'],(13201 if voice else 13101)+10*(row['cohort']=='second'))

    def test_summary_mismatch(self):
        with TemporaryDirectory() as td:
            path = Path(td)/'a.csv'
            save(path,[dict(name='natural',auc=.95)])
            for row in (dict(name='natural',auc=.96),dict(name='active',auc=.95),dict(auc=.95)):
                with self.assertRaises(ValueError):
                    check_table(path,[row])

    def test_primary_integrity(self):
        row = read(RESULTS/'v8_cover_natural.jsonl')[1]
        validate(row,'natural')
        for patch in (dict(auc=row['pooled_auc']),dict(seed=13301),dict(prior=[1.]*7),
                      dict(split='validation'),dict(val_counts=row['eval_counts']),
                      dict(config={}),dict(counts=[1200]*7)):
            with self.assertRaises(ValueError):
                validate(dict(row,**patch),'natural')
        row['layers'][0]['neuron_zero'] += .00001
        with self.assertRaises(ValueError):
            validate(row,'natural')

    def test_bounded_sequence(self):
        rows = read(RESULTS/'v8_stable.jsonl')
        i = next(i for i,r in enumerate(rows) if r['selected']>0)
        for patch in (dict(selected=0),dict(history=rows[i]['history'][:-1]),dict(results={})):
            bad = rows.copy()
            bad[i] = dict(rows[i],**patch)
            with self.assertRaises(ValueError):
                summarize(bad)
        bad = deepcopy(rows)
        bad[i]['history'][0]['test_auc'] = .999
        with self.assertRaises(ValueError):
            summarize(bad)
        for bad in (rows[1:],rows+[rows[0]],rows[:-1]+[rows[0]]):
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_data_free_verification(self):
        (cmd,) = commands('unused',RESULTS,True)
        self.assertIn('--check',cmd)
        self.assertNotIn('unused',cmd)
        full = list(commands('data',RESULTS))
        self.assertEqual(full[-1][2],'experiments.v8_audit')
        self.assertEqual(sum('--acquired' in args for args in full),1)
