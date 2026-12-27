"""Validate completeness and summarize both ten-seed COVER series."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def summarize(out):
    predictions, structure = [], []
    for design in ('paired', 'balanced', 'extra'):
        with (out / f'v2_cover_{design}.jsonl').open() as f:
            rows = list(map(json.loads, f))
        if len(rows) != 20 or any(row["design"] != design for row in rows):
            raise ValueError(f"Missing or mislabeled {design} experiments")
        for series, start in (('previous', 2023), ('fresh', 3101)):
            group = [row for row in rows if row['series'] == series]
            if sorted(row['seed'] for row in group) != list(range(start, start+10)):
                raise ValueError(f"Missing or repeated seed for {design}, {series}")
            for row in group:
                if (row['n_train'], row['n_val'], row['n_test']) != (
                        6000 if design == 'extra' else 1200, 400, 400):
                    raise ValueError("Incorrect train/validation/test counts")
                if any(row[f"sparse_val_{k}"] < row[f"val_{k}"] - .001 for k in ('auc', 'acc')):
                    raise ValueError("Validation guard failed")
            record = dict(design=design, series=series, n_train=group[0]["n_train"], runs=len(group))
            pred = dict(record)
            for key in ('acc', 'auc', 'top1', 'raw_acc', 'raw_auc', 'preprojection_acc',
                        'preprojection_auc', 'total_fit_seconds', 'transform_seconds'):
                values = [r[key] for r in group]
                pred[key], pred[key+'_sd'] = mean(values), stdev(values)
            for key in ('neuron_zero', 'weight_zero'):
                sources = [50, 50, 25] if key == 'neuron_zero' else [54*50, 50*50, 50*25]
                values = [sum(s*layer[key] for s, layer in zip(sources, row['layers'])) / sum(sources)
                          for row in group]
                pred[key], pred[key+'_sd'] = mean(values), stdev(values)
            predictions.append(pred)
            for stage in ('before_layers', 'layers'):
                for i in range(3):
                    entry = dict(record, stage=stage, layer=i+1)
                    for key in ('neuron_zero', 'weight_zero', 'net_r', 'unit_r'):
                        values = [r[stage][i][key] for r in group if r[stage][i][key] is not None]
                        entry[key] = mean(values) if values else None
                        entry[key+'_sd'] = stdev(values) if len(values) > 1 else None
                    structure.append(entry)
    for name, values in [('summary', predictions), ('layers', structure)]:
        with (out / f'v2_cover_{name}.csv').open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=values[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results'))
    summarize(p.parse_args().out)
