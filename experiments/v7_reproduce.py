"""Run the V7 archive or verify it using split records only."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

STEPS = ('base','structure --dev','structure','cover --dev','cover','pair',
         'geometric','geometric --figures','active --dev','active','active --summary','benchmark',
         'cached','benchmark --cached','audit')
CHECK = ('base --summary','structure --dev --summary','structure --summary',
         'active --summary','benchmark --summary','cached --summary',
         'benchmark --cached --summary','audit')


def commands(data_dir,out,verify=False):
    for item in CHECK if verify else STEPS:
        module,*args = item.split()
        if module!='audit':
            args.extend(['--data-dir',str(data_dir)])
        yield [sys.executable,'-m','experiments.v7_'+module,*args,'--out',str(out)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('runs/v7'))
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args = parser.parse_args()
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    for cmd in commands(args.data_dir,args.out,args.verify):
        print(' '.join(cmd),flush=True)
        if not args.dry_run:
            subprocess.run(cmd,check=True,env=env)
