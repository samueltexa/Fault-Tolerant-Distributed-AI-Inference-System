"""Generate report-ready charts directly from measured JSON/CSV files."""
import argparse
import csv
import json
from pathlib import Path
from common import MODEL, ROOT, limit_threads
limit_threads()
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save(fig,path):
    fig.tight_layout(); fig.savefig(path,dpi=180,bbox_inches='tight'); plt.close(fig)


def generate(run):
    charts=run/'charts'; charts.mkdir(exist_ok=True)
    # Prefer training metadata saved alongside the benchmark when available.
    meta=run/'model_metrics.json'
    if not meta.exists(): meta=MODEL.with_suffix('.json')
    model=json.loads(meta.read_text()); protocol=json.loads((run/'protocol.json').read_text())
    if model['model_sha256']!=protocol['model_sha256']:
        raise ValueError('Model metadata does not match the benchmark model version')
    matrix=np.asarray(model['confusion_matrix'])
    fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(matrix,cmap='Blues'); fig.colorbar(im,ax=ax,label='Test samples')
    for i in range(10):
        for j in range(10): ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black',fontsize=9)
    ax.set(xticks=range(10),yticks=range(10),xlabel='Predicted digit',ylabel='True digit',title=f'Held-out confusion matrix | accuracy {model["accuracy"]:.1%}'); save(fig,charts/'confusion_matrix.png')
    route=run/'routing'/'summary.json'
    if route.exists():
        counts=json.loads(route.read_text())['worker_counts']; fig,ax=plt.subplots(figsize=(6,4)); ax.bar(list(counts),list(counts.values())); ax.set(ylabel='Successful requests',title='Round-robin request distribution'); save(fig,charts/'routing.png')
    scale=run/'scale'/'scale_summary.json'
    if scale.exists():
        rows=json.loads(scale.read_text()); ns=sorted({r['workers'] for r in rows})
        for metric,ylabel,title,file in [('throughput_rps','Successful requests / second','Measured throughput','throughput.png'),('median_ms','Median latency (ms)','Client latency (successful requests)','latency.png'),('p95_ms','95th percentile latency (ms)','Tail latency (successful requests)','p95_latency.png')]:
            fig,ax=plt.subplots(figsize=(6,4)); groups=[[r[metric] for r in rows if r['workers']==n and r[metric] is not None] for n in ns]
            for n,g in zip(ns,groups):
                if g: ax.scatter([n]*len(g),g,color='tab:blue',alpha=.7); ax.plot(n,np.mean(g),marker='_',markersize=20,color='black')
            ax.set(xticks=ns,xlabel='Worker processes on the same host',ylabel=ylabel,title=title+' (dots = trials; bars = means)'); save(fig,charts/file)
    failure=run/'failure'
    if failure.exists():
        for trial in sorted(failure.glob('trial*')):
            if not (trial/'requests.csv').exists(): continue
            from datetime import datetime
            with (trial/'requests.csv').open() as f: rows=list(csv.DictReader(f))
            summary=json.loads((trial/'summary.json').read_text()); first=datetime.fromisoformat(rows[0]['submitted_at'])
            times=[(datetime.fromisoformat(r['submitted_at'])-first).total_seconds() for r in rows]
            fig,ax=plt.subplots(figsize=(8,4)); workers=sorted({r['worker_id'] or 'Failed' for r in rows})
            for worker in workers:
                indices=[i for i,r in enumerate(rows) if (r['worker_id'] or 'Failed')==worker]; ax.scatter([times[i] for i in indices],[float(rows[i]['elapsed_ms']) for i in indices],s=15,label=worker)
            for e in summary['events']:
                if e['event'] in ('worker_process_stopped','coordinator_rejoined'):
                    t=(datetime.fromisoformat(e['timestamp'])-first).total_seconds(); ax.axvline(t,linestyle='--',color='black',alpha=.65,label=e['event'].replace('_',' '))
            ax.set(xlabel='Seconds since first request',ylabel='Client latency (ms)',title=f'Worker crash and recovery | {trial.name}'); ax.legend(fontsize=8); save(fig,charts/f'failure_{trial.name}.png')
    print('Charts:',charts)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('run',type=Path); a=p.parse_args(); generate(a.run)
