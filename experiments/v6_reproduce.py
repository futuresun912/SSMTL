"""Run the V6 archive or verify it using split records only."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

STEPS = ('baseline','voice','raw --dev','raw','sampling','cover',
         'extensions --method smooth','extensions --method refit','confirm','controls','inference','audit --extensions')
CHECK = ('voice --summary','raw --dev --summary','raw --summary','confirm --summary','controls --summary','audit --extensions')


def commands(data_dir,out,verify=False):
    for item in CHECK if verify else STEPS:
        module,*args = item.split()
        if module!='audit':
            args.extend(['--data-dir',str(data_dir)])
        yield [sys.executable,'-m','experiments.v6_'+module,*args,'--out',str(out)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('runs/v6'))
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args = parser.parse_args()
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    for cmd in commands(args.data_dir,args.out,args.verify):
        print(' '.join(cmd),flush=True)
        if not args.dry_run:
            subprocess.run(cmd,check=True,env=env)
