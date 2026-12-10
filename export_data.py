"""Export saved split to readable CSV files without modifying the trained artifact."""
import argparse
import csv
from pathlib import Path
from common import DATA, ROOT, limit_threads
limit_threads()
import numpy as np

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',type=Path,default=DATA); p.add_argument('--out',type=Path,default=ROOT/'data'); a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with np.load(a.data) as d:
        for split in ('train','test'):
            path=a.out/f'{split}_samples.csv'
            with path.open('w',newline='',encoding='utf-8') as f:
                w=csv.writer(f); w.writerow(['source_index','label']+[f'pixel_{i:02d}' for i in range(64)])
                w.writerows([int(idx),int(label),*map(int,x)] for idx,label,x in zip(d[f'{split}_indices'],d[f'y_{split}'],d[f'X_{split}']))
            print(path)
