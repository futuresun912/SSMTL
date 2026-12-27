"""Summarize the complete 2 x 2 x 3 paired COVER experiment and render plots."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

from .v3_structure import ARMS, SEEDS


TARGETS = {'neuron_zero': 1, 'weight_zero': -1, 'net_r': 1, 'unit_r': -1}
METRICS = (*TARGETS, 'unit0_r', 'norm_weighted_unit_r', 'net_within', 'net_between',
           'permuted_net_r', 'excess_net_r', 'relative_net_difference',
           'relative_neuron_difference')
OPERATORS = {'feature': ('net_difference_sum', 'neuron_difference_sum'),
             'task': ('neuron_norm_sum', 'weight_norm_sum')}
CONFIGS = [(shared, origin) for shared in (False, True) for origin in (1, 0)]


def write(path, records):
    with path.open('w', newline='') as f:
        table = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        table.writeheader()
        table.writerows(records)


def stats(records, keys):
    summary = {}
    for key in keys:
        vals = [r[key] for r in records if r[key] is not None]
        summary[key] = mean(vals) if vals else None
        summary[key+'_sd'] = stdev(vals) if len(vals) > 1 else None
        summary[key+'_n'] = len(vals)
    return summary


def follows(a, b, c, direction):
    return direction*(b-a) > 0 and direction*(c-b) > 0


def trends(rows, meta):
    for name, direction in TARGETS.items():
        series = [[layer[name] for layer in row['layers']] for row in rows]
        if any(len(vals) != 3 or None in vals for vals in series):
            raise ValueError('The four primary metrics require three valid measurements per seed')
        averages = [mean(vals) for vals in zip(*series)]
        yield dict(**meta, metric=name, direction='up' if direction > 0 else 'down', n=len(rows),
                   strict_runs=sum(follows(*v, direction) for v in series),
                   strict_means=follows(*averages, direction),
                   first_to_last_runs=sum(direction*(v[-1]-v[0]) > 0 for v in series))


def aggregate(records):
    expected = {(shared, origin, arm, seed) for shared, origin in CONFIGS
                for arm in ARMS for seed in SEEDS}
    index = {(r['shared'], r['origin'], r['variant'], r['seed']): r for r in records}
    if set(index) != expected or len(index) != len(records):
        raise ValueError('Expected exactly one record for every paired fit')
    layers, directions, contrasts, performance = [], [], [], []
    penalties, pairs = [], []
    for shared, origin in CONFIGS:
        for arm in ARMS:
            rows = [index[shared, origin, arm, seed] for seed in SEEDS]
            meta = dict(shared=shared, origin=origin, variant=arm)
            directions.extend(trends(rows, meta))
            performance.append(dict(**meta, **stats(rows, ('acc', 'auc', 'top1', 'seconds'))))
            for layer in range(3):
                raw = [r['layers'][layer] for r in rows]
                layers.append(dict(**meta, layer=layer+1, **stats(raw, METRICS)))
                tasks = raw[0]['tasks']
                for k, (a, b) in enumerate(combinations(range(tasks), 2)):
                    cell = [dict(net_r=v['net_by_pair'][k], unit0_r=v['unit0_by_pair'][k])
                            for v in raw]
                    pairs.append(dict(**meta, layer=layer+1, task_a=a, task_b=b,
                                      **stats(cell, ('net_r', 'unit0_r'))))
                if arm == 'full':
                    continue
                for key in OPERATORS[arm]:
                    full = [index[shared, origin, 'full', seed]['layers'][layer][key]
                            for seed in SEEDS]
                    control = [v[key] for v in raw]
                    if min(control) <= 0:
                        raise ValueError('A zero operator value gives an undefined ratio')
                    ratios = [a/b for a, b in zip(full, control)]
                    penalties.append(dict(shared=shared, origin=origin, baseline=arm,
                                          layer=layer+1, operator=key, n=len(ratios),
                                          full_mean=mean(full), control_mean=mean(control),
                                          full_over_control=mean(ratios), ratio_sd=stdev(ratios),
                                          full_lower=sum(r < 1 for r in ratios)))
                for key in TARGETS:
                    diffs = [index[shared, origin, 'full', seed]['layers'][layer][key] - v[key]
                             for seed, v in zip(SEEDS, raw)]
                    contrasts.append(dict(shared=shared, origin=origin, baseline=arm,
                                          layer=layer+1, metric=key, n=len(diffs),
                                          full_minus_baseline=mean(diffs), sd=stdev(diffs),
                                          full_greater=sum(d > 0 for d in diffs)))
    return dict(layers=layers, trends=directions, contrasts=contrasts, scores=performance,
                penalties=penalties, pairs=pairs)


def plot(layers, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    styles = {'full': ('#005c81', 'o'), 'feature': ('#c0521f', 's'), 'task': ('#538049', '^')}
    titles = ('Zero neurons', 'Zero weights', 'Layer Pearson r', 'Neuron Pearson r')
    ranges = ((-.03, .55), (-.03, .65), (-.06, .92), (-.06, .92))
    fig, axes = plt.subplots(4, 4, figsize=(13, 9.5), sharex=True, sharey='col')
    fig.subplots_adjust(left=.15, right=.983, top=.84, bottom=.09, hspace=.22, wspace=.28)
    for row, (shared, origin) in enumerate(CONFIGS):
        for col, key in enumerate(TARGETS):
            ax = axes[row, col]
            ax.spines[['right', 'top', 'left']].set_visible(False)
            ax.spines['bottom'].set_color('#bbc5ce')
            ax.tick_params(length=0, labelsize=9, labelcolor='#394752')
            ax.grid(axis='y', color='#e0e5ea', lw=.9)
            ax.set_axisbelow(True)
            ax.set_xticks([1, 2, 3])
            ax.set_xlim(.83, 3.17)
            ax.set_ylim(*ranges[col])
            if col < 2:
                ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            if row == 0:
                ax.set_title(titles[col], weight='bold', size=12, pad=9, color='#243647')
            if col == 0:
                label = ('Identical' if shared else 'Independent') + f'\nStart at {origin}'
                ax.set_ylabel(label, rotation=0, ha='right', va='center', weight='bold',
                              labelpad=15, size=10, color='#243647')
            for arm, (color, marker) in styles.items():
                vals = [x for x in layers if (x['shared'], x['origin'], x['variant']) ==
                        (shared, origin, arm)]
                ax.errorbar([1, 2, 3], [x[key] for x in vals],
                            yerr=[x[key+'_sd'] for x in vals],
                            color=color, marker=marker, label=arm.title(), ms=5, lw=1.8,
                            capsize=3, elinewidth=1, zorder=5 if arm == 'full' else 3)
    fig.text(.035, .952, 'COVER   /   Layer trends under matched training', size=19,
             color='#142d41', weight='bold')
    fig.text(.035, .91, 'Each row specifies the hidden initialization and first layer exponent. '
             'Bars span one sample SD over five splits.', size=10, color='#394752')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc='upper right', frameon=False,
               bbox_to_anchor=(.99, .982))
    fig.text(.565, .03, 'Hidden layer', ha='center', color='#243647', weight='bold')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pairs(pairs, path):
    """Heatmaps for the primary configuration. Missing comparisons remain blank."""
    import matplotlib.pyplot as plt
    import numpy as np

    data = [p for p in pairs if not p['shared'] and p['origin'] == 1]
    fig, axes = plt.subplots(3, 6, figsize=(13, 7))
    fig.subplots_adjust(left=.115, right=.915, top=.82, bottom=.105, wspace=.26, hspace=.29)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#e2e7eb')
    for i, arm in enumerate(ARMS):
        for j, ax in enumerate(axes[i]):
            layer = (j % 3) + 1
            key = 'net_r' if j < 3 else 'unit0_r'
            matrix = np.full((7, 7), np.nan)
            for p in data:
                if p['layer'] == layer and p['variant'] == arm:
                    a, b = p['task_a'], p['task_b']
                    matrix[a, b] = matrix[b, a] = p[key]
            im = ax.imshow(matrix, vmin=-1, vmax=1, cmap=cmap, interpolation='nearest')
            ax.set_xticks(range(7))
            ax.set_yticks(range(7))
            ax.tick_params(length=0, labelsize=7, labelcolor='#394752', pad=2,
                           labelbottom=i == 2, labelleft=j in (0, 3))
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title('Layer '+str(layer), color='#243647', size=10)
            if j == 0:
                ax.set_ylabel(arm.title(), rotation=0, labelpad=16, ha='right',
                              va='center', color='#243647', weight='bold')
    bar = fig.colorbar(im, cax=fig.add_axes([.932, .20, .012, .51]))
    bar.ax.tick_params(length=0, labelsize=9)
    bar.outline.set_visible(False)
    fig.text(.95, .735, 'Pearson r', ha='center', fontsize=10, color='#243647')
    fig.text(.04, .945, 'COVER   /   Task-pair correlations', size=18, weight='bold',
             color='#142d41')
    for x, title in ((.31, 'All weights in the layer'), (.73, 'Incoming weights of neuron 0')):
        fig.text(x, .878, title, size=12, ha='center', weight='bold', color='#243647')
    fig.text(.04, .036, 'Independent initialization, first exponent 1. Each cell averages valid '
             'splits. Gray marks the diagonal or no valid comparison.', size=10, color='#394752')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize(out, *, render=True):
    data = [json.loads(r) for r in (out / 'v3_structure.jsonl').read_text().splitlines()]
    tables = aggregate(data)
    for label, records in tables.items():
        write(out / f'v3_structure_{label}.csv', records)
    if render:
        plot(tables['layers'], out / 'v3_structure.png')
        plot_pairs(tables['pairs'], out / 'v3_structure_pairs.png')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results'))
    p.add_argument('--skip-plot', action='store_true')
    args = p.parse_args()
    summarize(args.out, render=not args.skip_plot)
