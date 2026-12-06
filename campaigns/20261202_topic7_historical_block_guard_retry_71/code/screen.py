"""Replay a risk guard derived from earlier out-of-fold household errors."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

C=Path(__file__).resolve().parents[1]
ROOT=C.parents[1]
METRICS=('mae','rmse','daily_mae')


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def acceptable_interval(row, degradation):
    h23, shape, actual, reference=(row[n] for n in ('h23','reference_shape','target','reference'))
    origin_residual=h23-actual
    shift=shape-h23
    max_loss=np.abs(reference-actual).mean()*(1+degradation)

    def loss(w):
        return np.abs(origin_residual+w*shift).mean()

    force=abs(shift)>1e-12
    if not force.any():
        return (0.,1.) if loss(0.)<=max_loss else None
    roots=-origin_residual[force]/shift[force]
    slopes=abs(shift[force])
    order=np.argsort(roots,kind='stable')
    center=float(np.clip(roots[order][np.searchsorted(slopes[order].cumsum(),slopes.sum()*.5)],0.,1.))
    if loss(center)>max_loss:
        return None
    if loss(0.)<=max_loss:
        left=0.
    else:
        lo,hi=0.,center
        for _ in range(48):
            w=(lo+hi)/2
            if loss(w)<=max_loss:hi=w
            else:lo=w
        left=hi
    if loss(1.)<=max_loss:
        right=1.
    else:
        lo,hi=center,1.
        for _ in range(48):
            w=(lo+hi)/2
            if loss(w)<=max_loss:lo=w
            else:hi=w
        right=lo
    return left,right


def policy(history, degradation):
    intervals=[acceptable_interval(row,degradation) for row in history]
    if any(i is None for i in intervals):
        return {'mode':'reference','weight':None,'intervals':intervals}
    left=max(i[0] for i in intervals);right=min(i[1] for i in intervals)
    if left>right:
        return {'mode':'reference','weight':None,'intervals':intervals}
    return {'mode':'blend','weight':left,'intervals':intervals}


def forecast(row, selection):
    if selection['mode']=='reference':
        return np.broadcast_to(row['reference'],row['h23'].shape)
    w=selection['weight']
    result=(1-w)*row['h23']+w*row['reference_shape']
    np.testing.assert_allclose(result.sum(-1),row['h23'].sum(-1),rtol=0,atol=2e-10)
    return result


def qa():
    actual=np.array([[0.,6.,2.]])
    raw=np.array([[0.,6.,4.]])
    start=np.array([[[3.,1.,4.]]]);end=np.array([[[0.,6.,2.]]])
    row=dict(h23=start,reference_shape=end,target=actual,reference=raw)
    optimal=policy([row],0.)
    assert optimal['mode']=='blend' and np.isclose(optimal['weight'],.8)
    assert policy([{**row,'reference_shape':start}],.05)['mode']=='reference'
    assert policy([{**row,'h23':end}],.05)['weight']==0
    return dict(status='passed',checks=['minimal feasible blend','infeasible fallback','zero weight on safe history'])


def metrics(pred,truth):
    delta=pred-truth
    return np.stack([abs(delta).mean((-1,-2)),np.sqrt((delta**2).mean((-1,-2))),abs(delta.sum(-1)).mean(-1)],axis=-1)


def collect(protocol,helper,h):
    def block(path,key):
        return list(helper.rows_from(ROOT/protocol[path]/f'{h}.npz',protocol[key],protocol['seeds']))
    return block('early_archive','early_boundaries'),block('late_archive','late_boundaries')


def compare(protocol,by):
    def relative(fs,arm,control,key):
        def loss(a):return sum(r['n']*np.mean(r['losses'][a],axis=0)[key] for r in fs)
        return float(1-loss(arm)/loss(control))

    controls=('reference','h23','fixed')
    each={c:{h:{m:relative(fs,'guard',c,k) for k,m in enumerate(METRICS)} for h,fs in by.items()} for c in controls}
    means={c:{m:float(np.mean([r[m] for r in d.values()])) for m in METRICS} for c,d in each.items()}
    r=means['reference'];g=protocol['gates']
    worst=min(v['mae'] for v in each['reference'].values())
    latest=float(np.mean([relative(f[-1:],'guard','reference',0) for f in by.values()]))
    activations=sum(f['policy']['mode']=='reference' or f['policy']['weight']>0. for fs in by.values() for f in fs)
    retained=sum(f['policy']['mode']=='blend' and f['policy']['weight']<1. for fs in by.values() for f in fs)
    checks=dict(hourly=r['mae']>=g['hourly_min'],rmse=r['rmse']>=-g['rmse_max_degradation'],
        daily=r['daily_mae']>=-g['daily_max_degradation'],worst=worst>=-g['worst_max_degradation'],tail=latest>=0.,
        mechanism=activations>0 and retained>0)
    return dict(passed=all(checks.values()),checks=checks,gain=means,by_home=each,worst_home=worst,last_fold=latest,
                activations=activations,retains_candidate=retained)


def main():
    p=json.loads((C/'protocol_v1.json').read_text(encoding='utf-8'))
    helper=load('past_forecasts',ROOT/p['helper'])
    for name,digest in json.loads((C/'registration.json').read_text(encoding='utf-8'))['frozen_sha256'].items():
        assert helper.sha(C/name)==digest,name
    for name,digest in p['source_hashes'].items():assert helper.sha(ROOT/name)==digest,name
    result=qa()
    if sys.argv[1:]==['--synthetic-only']:
        print(json.dumps(result));return
    assert not sys.argv[1:] and os.environ.get('SLURM_JOB_ID')
    assert not set(p['households'])&set(p['excluded'])
    helper.C=C
    helper.write('analysis/engineering.json',result)
    by={};fitted={}
    for h in p['households']:
        earlier,later=collect(p,helper,h)
        history=earlier.copy();rows=[];saved={}
        for j,block in enumerate(later):
            assert history[-1]['origins'][-1]+np.timedelta64(24,'h')<=block['origins'][0]
            selected=policy(history,p['historical_limit'])
            mix=.8*block['h23']+.2*block['reference_shape']
            prediction=forecast(block,selected)
            forecasts=dict(reference=block['reference'][None],h23=block['h23'],fixed=mix,guard=prediction)
            scores={a:metrics(v,block['target']).tolist() for a,v in forecasts.items()}
            rows.append(dict(n=len(block['target']),policy=selected,losses=scores))
            saved.update({f'f{j}_{a}':v for a,v in forecasts.items()})
            saved[f'f{j}_target']=block['target']
            saved[f'f{j}_origins']=block['origins']
            history.append(block)
        fitted[h]=policy(history,p['historical_limit'])
        with (C/'analysis'/f'{h}.npz').open('xb') as f:np.savez_compressed(f,**saved)
        by[h]=rows
    mechanism=compare(p,by)
    mechanism['checks']['positive_after_full_train']=any(v['mode']=='reference' or v['weight']>0 for v in fitted.values())
    mechanism['passed']=all(mechanism['checks'].values())
    helper.write('analysis/results.json',dict(by_house=by,mechanism=mechanism,final_train_policy=fitted,
                 model_fits=0,formal_development_reads=0,independent_reads=0,independent_scores=0))


if __name__=='__main__':
    main()
