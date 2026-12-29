"""Reconcile a complete benchmark run against raw CSV, model, and event records.

This optional independent check does not invoke benchmark.py or audit_results.py.
It expects the full four-worker protocol, not a partial --mode run.
"""
import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def close(a, b, tolerance=0.0011):
    assert ((a is None and b is None) or
            (a is not None and b is not None and abs(a-b) <= tolerance)), (a,b)


def quant(items, q):
    return float(np.percentile(items, q)) if items else None


def stamp(value):
    return datetime.fromisoformat(value)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(run):
    protocol=read(run/'protocol.json')
    meta=read(run/'model_metrics.json')
    assert protocol['mode']=='all', 'Supply a full benchmark run.'
    assert protocol['demo_workers']==4 and protocol['routing_requests']==40 and protocol['scale_worker_counts']==[1,2,3,4]
    assert protocol['routing']=='round-robin'
    model_path=PROJECT/'artifacts/digit_model.joblib'
    data_path=PROJECT/'data/digits_split.npz'
    assert digest(model_path)==protocol['model_sha256']==meta['model_sha256']
    assert digest(data_path)==protocol['data_sha256']==meta['data_sha256']
    with np.load(data_path,allow_pickle=False) as data:
        labels=data['y_test']
        predictions=joblib.load(model_path).predict(data['X_test'])
    records=[]; allids=set()
    for p in sorted(run.rglob('summary.json')):
        summary=read(p); raw=rows(p.parent/'requests.csv')
        attempts=rows(p.parent/'attempts.csv')
        ok=[r for r in raw if r['status']=='200']
        fail=[r for r in raw if r['status']!='200']
        ids=[r['request_id'] for r in raw]
        assert len(set(ids))==len(ids) and not set(ids)&allids
        allids.update(ids)
        assert len(raw)==summary['submitted'] and len(ok)==summary['successful'] and len(fail)==summary['failed']
        close(len(ok)/len(raw),summary['success_rate'],1e-6)
        # The elapsed run time in summary.json is rounded to six decimals.
        close(len(ok)/summary['elapsed_s'],summary['throughput_rps'],0.005)
        close(quant([float(r['elapsed_ms']) for r in ok],50),summary['median_ms'])
        close(quant([float(r['elapsed_ms']) for r in ok],95),summary['p95_ms'])
        close(quant([float(r['elapsed_ms']) for r in fail],50),summary['failure_median_ms'])
        close(quant([float(r['elapsed_ms']) for r in fail],95),summary['failure_p95_ms'])
        if ok:close(sum(r['prediction']==r['true_label'] for r in ok)/len(ok),summary['accuracy'],1e-6)
        assert dict(Counter(r['worker_id'] for r in ok))==summary['worker_counts']
        for r in raw:
            assert int(r['true_label'])==int(labels[int(r['index'])])
        for r in ok:
            assert r['model_version']==protocol['model_sha256'] and int(r['prediction'])==int(predictions[int(r['index'])])
        attempt_count=Counter(a['request_id'] for a in attempts)
        assert all(r['attempts']=='' or int(r['attempts'])==attempt_count[r['request_id']] for r in raw)
        assert all(a['request_id'] in set(ids) for a in attempts)
        assert sum(int(r['attempts'] or 0)>1 for r in raw)==summary['retry_requests']
        assert sum(int(r['attempts'] or 0) for r in raw)==summary['known_attempts']
        recorded_log=[json.loads(x) for x in (p.parent/'coordinator.jsonl').read_text().splitlines()]
        logical={r['request_id']:r for r in recorded_log if r['event']=='logical_request'}
        by_id={}
        for a in attempts:by_id.setdefault(a['request_id'],[]).append(a)
        for r in ok:
            assert logical[r['request_id']]['status']==200 and logical[r['request_id']]['worker_id']==r['worker_id']
            assert logical[r['request_id']]['prediction']==int(r['prediction'])
            valid=[a for a in by_id[r['request_id']] if a['outcome']=='ok']
            assert len(valid)==1 and valid[0]['worker_id']==r['worker_id']
        if 'phase_metrics' in summary:
            for phase,m in summary['phase_metrics'].items():
                group=[r for r in raw if r['phase']==phase]
                good=[r for r in group if r['status']=='200']
                bad=[r for r in group if r['status']!='200']
                assert (m['submitted'],m['successful'],m['failed'])==(len(group),len(good),len(bad))
                close(len(good)/len(group),m['success_rate'],1e-6)
                close(quant([float(r['elapsed_ms']) for r in good],50),m['median_ms'])
                close(quant([float(r['elapsed_ms']) for r in good],95),m['p95_ms'])
                close(quant([float(r['elapsed_ms']) for r in bad],50),m['failure_median_ms'])
                close(quant([float(r['elapsed_ms']) for r in bad],95),m['failure_p95_ms'])
                assert m['worker_counts']==dict(Counter(r['worker_id'] for r in good))
        record=dict(experiment=str(p.parent.relative_to(run)),logical_requests=len(raw),successes=len(ok),failures=len(fail),attempt_records=len(attempts))
        records.append(record)
        print('INDEPENDENT PASS',record,flush=True)
    correct=read(run/'correctness/summary.json'); route=read(run/'routing/summary.json')
    assert correct['submitted']==len(labels) and route['submitted']==protocol['routing_requests']
    assert correct['workers']==4 and route['workers']==4
    assert correct['local_prediction_mismatches']==0
    assert route['expected_cycle_match'] and route['worker_counts']=={f'W{i}':10 for i in range(1,5)}
    scale=read(run/'scale/scale_summary.json'); scale_table=[]
    for n in protocol['scale_worker_counts']:
        group=[r for r in scale if r['workers']==n]
        assert len(group)==protocol['trials']
        assert all(r['submitted']==protocol['requests'] and r['warmup']==protocol['warmup'] and r['concurrency']==protocol['concurrency'] for r in group)
        for r in group: assert r==read(run/'scale'/f"w{n}_trial{r['trial']}"/'summary.json')
        outrow=dict(workers=n,trials=len(group),submitted=sum(r['submitted'] for r in group),successful=sum(r['successful'] for r in group))
        for field in ('throughput_rps','median_ms','p95_ms'):
            vals=[r[field] for r in group if r[field] is not None]
            outrow[field]=dict(mean=statistics.mean(vals) if vals else None,min=min(vals) if vals else None,max=max(vals) if vals else None,trials=vals)
        scale_table.append(outrow)
    failure=read(run/'failure/failure_summary.json'); failure_table=[]
    for r in failure:
        t=r['trial']; dr=run/'failure'/f'trial{t}'
        assert r==read(dr/'summary.json')
        assert r['workers']==4 and r['submitted']==int(protocol['failure_duration']*protocol['failure_rate'])
        inj={e['event']:e for e in rows(dr/'injection_events.csv')}
        health=rows(dr/'health_events.csv')
        stopped=stamp(inj['worker_process_stopped']['timestamp'])
        restart=stamp(inj['restart_requested']['timestamp'])
        confirmed=stamp(inj['coordinator_rejoined']['timestamp'])
        kill_at=stamp(inj['kill_requested']['timestamp'])
        down=[e for e in health if e['worker_id']=='W2' and e['new']=='False' and stamp(e['timestamp'])>=kill_at]
        up=[e for e in health if e['worker_id']=='W2' and e['new']=='True' and stamp(e['timestamp'])>=restart]
        assert down and up
        # The dispatch phase is not proof of the exact timing of the worker's
        # health transition; use the recorded process and health events.
        failure_table.append(dict(trial=t,submitted=r['submitted'],successful=r['successful'],failed=r['failed'],
            retry_requests=r['retry_requests'],p95_ms=r['p95_ms'],phase_metrics=r['phase_metrics'],
            process_stop_elapsed_s=float(inj['worker_process_stopped']['elapsed_s']),
            restart_request_elapsed_s=float(inj['restart_requested']['elapsed_s']),
            rejoin_confirmed_elapsed_s=float(inj['coordinator_rejoined']['elapsed_s']),
            down_relative_to_stop_s=(stamp(down[0]['timestamp'])-stopped).total_seconds(),
            rejoin_relative_to_restart_s=(stamp(up[0]['timestamp'])-restart).total_seconds(),
            confirmed_rejoin_after_restart_s=(confirmed-restart).total_seconds()))
    assert len(failure)==protocol['failure_trials']
    assert len(records)==2+len(protocol['scale_worker_counts'])*protocol['trials']+protocol['failure_trials']
    return dict(protocol=protocol,environment=read(run/'environment.json'),audited_experiments=len(records),
        logical_requests=sum(r['logical_requests'] for r in records),
        successful=sum(r['successes'] for r in records),failed=sum(r['failures'] for r in records),
        attempt_records=sum(r['attempt_records'] for r in records),
        correctness=correct,routing=route,scaling=scale_table,failure=failure_table)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--summary',type=Path,required=True)
    args=p.parse_args()
    result=audit(args.run)
    args.summary.parent.mkdir(parents=True,exist_ok=True)
    args.summary.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(f"Audited {result['audited_experiments']} experiments, {result['logical_requests']} measured logical requests, {result['attempt_records']} attempt records.")
    print(f"Independent summary: {args.summary}")
