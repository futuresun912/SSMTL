"""Secondary Parkinsons precision check with the same V4 and V5 settings.

The 40 additional draws were requested after seeing the primary block.
No hyperparameters change and the primary 10 draws remain intact.
"""
import argparse
from pathlib import Path
from threadpoolctl import threadpool_limits

from .v2_summary import check, read, save, values
from .v5_shallow import candidates, config_of, load_pool, paths, SEEDS, select, variants

EXTRA = tuple(range(8111, 8151))


def summarize(folder):
    dev, test = paths(folder, 'parkinsons')
    frozen = {'full': select('parkinsons', read(dev)), 'v4': next(candidates('parkinsons'))}
    primary = [r for r in read(test) if r['variant'] in frozen]
    extra = read(folder/'v5_shallow_stability.csv')
    return aggregate(primary, extra, frozen)


def aggregate(primary, extra, frozen):
    output = []
    for block, runs, seeds in [('primary', primary, SEEDS), ('extra', extra, EXTRA),
                               ('combined', primary+extra, SEEDS+EXTRA)]:
        if len(runs) != 2*len(seeds):
            raise ValueError('Unexpected stability study size')
        for arm, config in frozen.items():
            rows = check([r for r in runs if r['variant'] == arm], seeds)
            if any(r['dataset'] != 'parkinsons' or config_of(r) != config or
                   r['mode'] != 'full' or int(r['h']) != 2 or not int(r['converged'])
                   for r in rows):
                raise ValueError('Expected the same converged full configurations')
            result = dict(block=block, variant=arm, runs=len(rows))
            for k in ('nmse', 'mae', 'ev', 'row_zero', 'entry_zero'):
                x = values(rows, k)
                result[k], result[k+'_sd'] = x.mean(), x.std(ddof=1)
            if arm == 'full':
                full_nmse = values(rows, 'nmse')
            delta = values(rows, 'nmse')-full_nmse
            result.update(variant_minus_full_nmse=delta.mean(), paired_sd=delta.std(ddof=1),
                          full_wins=int((delta > 1.e-5).sum()), full_losses=int((delta < -1.e-5).sum()))
            output.append(result)
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('runs/v5'))
    args = p.parse_args()
    name = 'parkinsons'
    config = select(name, read(paths(args.out, name)[0]))
    arms = [('full', config), ('v4', next(candidates(name)))]
    with threadpool_limits(limits=1):
        pool = load_pool(args.data_dir, name)
        rows = []
        for seed in EXTRA:
            rows.extend(variants(name, pool, seed, arms))
            print(seed, flush=True)
    save(args.out/'v5_shallow_stability.csv', rows)
    save(args.out/'v5_shallow_stability_summary.csv', summarize(args.out))
