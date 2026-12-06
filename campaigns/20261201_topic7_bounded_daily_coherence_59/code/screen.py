"""Forward screen for robust nonlinear daily totals with a fixed hourly shape."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

C=Path(__file__).resolve().parents[1]
ROOT=C.parents[1]
ARMS=('reallocated','bounded','reverse')
METRICS=('mae','rmse','daily_mae')


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,file)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def metrics(target,pred):
    e=pred-target
    return dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e**2).mean())),daily_mae=float(abs(e.sum(1)).mean()))


def marginal_median(values, weight):
    ordered=np.argsort(values,axis=0,kind='stable')
    vals=np.take_along_axis(values,ordered,axis=0)
    cumulative=np.cumsum(weight[ordered],axis=0)
    row=np.argmax(cumulative>=0.5*weight.sum(),axis=0)
    return vals[row,np.arange(values.shape[1])]


def changed_totals(y,weight,total,cap):
    center=float(marginal_median(y,weight).sum())
    delta=float(np.clip(center-total,-cap*total,cap*total))
    return total+delta,total-delta


def synthetic(a):
    y=np.zeros((5,24));y[:,6]=[1.,2.,3.,4.,5.];y[:,18]=[2.,4.,6.,8.,10.];w=np.ones(5)
    np.testing.assert_array_equal(marginal_median(y,w),y[2])
    t,r=changed_totals(y,w,10.,.03)
    assert np.isclose(t,9.7) and np.isclose(r,10.3)
    assert changed_totals(y,w,0.,.03)==(0.,0.)
    k=a.optimize(y,w,t); a.verify_solution(y,w,k,t)
    return {'status':'passed','checks':['weighted lower median','symmetric anchor cap','zero total and constrained solver']}


def household(p,S,L,a,h,rows):
    x,y,labels=L.input_frame(rows);ii=np.arange(168,len(y)-23)
    hi=np.lib.stride_tricks.sliding_window_view(x,168)[ii-168]
    tar=np.lib.stride_tricks.sliding_window_view(y,24)[ii]
    ok=np.isfinite(hi).all(1)&np.isfinite(tar).all(1)
    ix,hi,tar=ii[ok],hi[ok],tar[ok];assert len(ix)==p['train_hourly'][h]
    d=pd.to_datetime(labels[ix]);hr=d.hour.to_numpy()*2*np.pi/24;day=d.dayofweek.to_numpy()*2*np.pi/7
    x=np.c_[hi,np.sin(hr),np.cos(hr),np.sin(day),np.cos(day),a.weekly_profile(hi)]
    stops=np.searchsorted(labels,[t+'T00:00:00' for t in p['boundaries']]);detail=[];saved={}
    with np.load(ROOT/p['replay']/f'{h}.npz',allow_pickle=False) as archive:
        for j,(lo,hi) in enumerate(zip(stops[:-1],stops[1:],strict=True)):
            fit,val=S.split(ix,lo,hi)
            n=val.sum();target=tar[val]
            assert (ix[fit]+24<=lo).all()
            np.testing.assert_array_equal(target,archive[f'f{j}_target'])
            np.testing.assert_array_equal(labels[ix[val]],archive[f'f{j}_origin'])
            def keep(k,v):saved[f'f{j}_{k}']=v
            keep('target',target);keep('origin',labels[ix[val]]);by={}
            for seed in p['seeds']:
                model=ExtraTreesRegressor(n_estimators=p['trees'],criterion='squared_error',min_samples_leaf=5,max_features=1.,
                    bootstrap=False,n_jobs=p['threads'],random_state=seed)
                train=x[fit];truth=tar[fit];model.fit(train,np.log1p(truth))
                base=archive[f'f{j}_{seed}_reallocated'];total=base.sum(1);moved=[];reversed_move=[]
                for i,(active,w) in enumerate(a.grouped_weights(model.apply(train),model.apply(x[val]))):
                    y=truth[active]
                    np.testing.assert_allclose(a.optimize(y,w,total[i]),base[i],rtol=0,atol=2e-10)
                    u,v=changed_totals(y,w,total[i],p['relative_cap'])
                    pp=a.optimize(y,w,u);qq=a.optimize(y,w,v)
                    a.verify_solution(y,w,pp,u);a.verify_solution(y,w,qq,v)
                    moved.append(pp);reversed_move.append(qq)
                by[str(seed)]={}
                for k,v in zip(ARMS,(base,np.asarray(moved),np.asarray(reversed_move)),strict=True):
                    keep(f'{seed}_{k}',v);by[str(seed)][k]=metrics(target,v)
            detail.append({'fold':j+1,'n':int(n),'fit_n':int(fit.sum()),'by_seed':by})
            print(h,j+1,n,flush=True)
    with (C/'analysis'/f'{h}.npz').open('xb') as f:np.savez_compressed(f,**saved)
    return detail


def assess(p,hh):
    def loss(f,arm,m):return sum(r['n']*np.mean([s[arm][m] for s in r['by_seed'].values()]) for r in f)
    def gain(f,arm,m='mae'):return float(1-loss(f,'bounded',m)/loss(f,arm,m))
    bases=('reallocated','reverse')
    homes={b:{h:{m:gain(f,b,m) for m in METRICS} for h,f in hh.items()} for b in bases}
    pooled={b:{m:float(np.mean([v[m] for v in homes[b].values()])) for m in METRICS} for b in bases}
    blocks=[float(np.mean([gain(ff[j:j+1],'reallocated') for ff in hh.values()])) for j in range(3)]
    g=p['gates'];r=pooled['reallocated']
    checks=dict(hourly=r['mae']>=g['mae_min'],matched=pooled['reverse']['mae']>=g['matched_hourly_min'],daily=r['daily_mae']>=-g['daily_max_degradation'],
        homes=sum(v['mae']>0 for v in homes['reallocated'].values())>=g['homes_min'],folds=sum(v>0 for v in blocks)>=g['folds_min'],
        tail=blocks[-1]>=0.,rmse=r['rmse']>=-g['rmse_max_degradation'])
    return dict(passed=all(checks.values()),checks=checks,by_house=homes,by_fold=blocks,pooled=pooled)


def main():
    p=json.loads((C/'protocol_v1.json').read_text());S=load('h11',ROOT/p['helpers'])
    for n,h in S.read(C/'registration.json')['frozen_sha256'].items():assert S.sha(C/n)==h,n
    for n,h in p['source_hashes'].items():assert S.sha(ROOT/n)==h,n
    sys.path.insert(0,str((ROOT/p['allocator']).parent));import allocate as a
    if sys.argv[1:]==['--synthetic-only']:
        print(json.dumps(synthetic(a)));return
    assert not sys.argv[1:] and os.environ.get('SLURM_JOB_ID')
    assert len(p['households'])==4 and not set(p['households'])&set(p['reserve'])
    def write(n,v):
        with (C/'analysis'/n).open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
    write('engineering.json',synthetic(a));L=load('frozen_loader',ROOT/p['loader']);L.verify()
    for k in ('households','reserve','archive','archive_sha256','start','train_end','train_midnights'):
        assert p[k]==L.P[k],k
    rows=L.load_train();assert set(rows)==set(p['households'])
    result={h:household(p,S,L,a,h,rows[h]) for h in p['households']}
    write('results.json',dict(by_house=result,mechanism=assess(p,result),forest_fits=36,independent_reads=0,independent_scores=0))


if __name__=='__main__':
    main()
