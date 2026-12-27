"""Run the V5 studies in dependency order, assuming the seven pools already exist in data/."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

STEPS = {
    'shallow': ('shallow --dev','shallow','shallow_summary','shallow_fusion',
                'shallow_stability','shallow_refit','shallow_refit_others'),
    'deep': ('deep','deep --direct --seeds 8101 8102 8103','refit','benchmark'),
    'cover': ('cover_dev','cover','cover --replication'),
    'joint': ('joint','calibration'),
    'structure': ('structure --dev','structure','structure --replication',
                  'structure --sensitivity','structure_summary'),
    'synthetic': ('synthetic','synthetic_summary','synthetic --refine',
                  'synthetic_summary --refine'),
    'audit': ('audit',),
}


def commands(studies, out):
    for name in studies:
        for step in STEPS[name]:
            module, *opts = step.split()
            yield [sys.executable,'-m','experiments.v5_'+module,*opts,'--out',str(out)]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/v5'))
    p.add_argument('--studies',choices=tuple(STEPS),nargs='+',default=tuple(STEPS))
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    for cmd in commands(args.studies,args.out):
        print(' '.join(cmd),flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True, env=env)
