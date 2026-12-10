"""Audit a completed benchmark run: reconcile raw request and attempt records."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read_csv(path):
    if not path.exists(): return []
    with path.open(newline='', encoding='utf-8') as f: return list(csv.DictReader(f))


def audit(run):
    protocol=json.loads((run/'protocol.json').read_text())
    summaries=sorted(run.rglob('summary.json'))
    if not summaries: raise AssertionError('No completed experiment summaries found')
    seen=set(); total=0; warnings=[]
    for summary_path in summaries:
        path=summary_path.parent
        summary=json.loads(summary_path.read_text()); rows=read_csv(path/'requests.csv'); attempts=read_csv(path/'attempts.csv')
        ids=[r['request_id'] for r in rows]
        assert len(set(ids))==len(ids) and not (set(ids)&seen), f'Duplicate logical IDs: {path}'
        seen.update(ids); total+=len(rows)
        successes=[r for r in rows if r['status']=='200']
        assert len(rows)==summary['submitted'] and len(successes)==summary['successful'], f'Count mismatch: {path}'
        assert len(rows)-len(successes)==summary['failed'], f'Failure count mismatch: {path}'
        assert dict(Counter(r['worker_id'] for r in successes))==summary['worker_counts'], f'Worker count mismatch: {path}'
        assert all(r['model_version']==protocol['model_sha256'] for r in successes), f'Model version mismatch: {path}'
        assert all(a['request_id'] in set(ids) for a in attempts), f'Unknown attempt ID: {path}'
        by_id=Counter(a['request_id'] for a in attempts)
        for r in rows:
            if r['attempts']!='' and int(r['attempts'])!=by_id[r['request_id']]:
                raise AssertionError(f'Attempt count mismatch: {r["request_id"]}')
            if r['attempts']=='': warnings.append(f'Client-side outcome missing attempt count: {r["request_id"]}')
        ok_attempts=Counter(a['request_id'] for a in attempts if a['outcome']=='ok')
        assert all(ok_attempts[r['request_id']]==1 for r in successes), f'Success missing valid attempt: {path}'
        print(f'PASS {path.relative_to(run)}: {len(rows)} logical requests, {len(attempts)} attempts, {len(successes)} successes')
    print(f'Audited {len(summaries)} completed experiments; {total} distinct logical requests; {len(warnings)} warning(s).')
    for w in warnings: print('WARNING:',w)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('run',type=Path); a=p.parse_args(); audit(a.run)
