"""Forward screen for robust nonlinear daily totals with a fixed hourly shape."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

C=Path(__file__).resolve().parents[1]
ROOT=C.parents[1]
ARMS=('g3','median','mean')
METRICS=('mae','rmse','daily_mae')


def load(name, file):
    spec=importlib.util.spec_from_file_location(name,file)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def features(hist, dates):
    d=hist.reshape(-1,7,24).sum(axis=2)
    hour=dates.hour.to_numpy()*2*np.pi/24
    week=dates.dayofweek.to_numpy()*2*np.pi/7
    return np.c_[d,d[:,-3:].mean(1),d.mean(1),np.median(d,axis=1),d.std(1),
        d[:,-1]-d[:,-2],d[:,-3:].mean(1)-d[:,:-3].mean(1),np.sin(hour),np.cos(hour),np.sin(week),np.cos(week)]


def fit(p,x,y,v,kind,seed):
    loss='absolute_error' if kind=='median' else 'squared_error'
    model=HistGradientBoostingRegressor(loss=loss,max_iter=p['iterations'],learning_rate=.07,
        max_leaf_nodes=7,min_samples_leaf=40,max_bins=63,l2_regularization=1.,max_features=.80,
        early_stopping=False,random_state=seed)
    return np.maximum(0.,model.fit(x,y).predict(v))


def scale(shape,total):
    mass=shape.sum(1,keepdims=True)
    share=np.divide(shape,mass,out=np.full_like(shape,1/24),where=mass>0.)
    out=share*total[:,None]
    np.testing.assert_allclose(out.sum(1),total,rtol=0,atol=2e-10)
    assert np.isfinite(out).all() and (out>=0).all()
    return out


def metrics(target,pred):
    e=pred-target
    return dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e**2).mean())),daily_mae=float(abs(e.sum(1)).mean()))


def synthetic():
    hist=np.tile(np.arange(168,dtype=float),(10,1))
    x=features(hist,pd.date_range('2012-01-01',periods=10))
    np.testing.assert_allclose(x[0,:7],hist[0].reshape(7,24).sum(1));assert x.shape==(10,17)
    z=scale(np.zeros((10,24)),np.arange(10,dtype=float));assert not z[0].any()
    np.testing.assert_allclose(z[1],1./24)
    x=np.arange(128,dtype=float)[:,None]; y=np.full(128,2.);y[::5]=30.
    pm=fit({'iterations':2},x,y,x,'median',17)
    pn=fit({'iterations':2},x,y,x,'mean',17)
    assert np.mean(abs(pm-y))<np.mean(abs(pn-y))
    return {'status':'passed','checks':['past-day kWh features','zero-shape fallback and mass','median vs mean skew fixture']}


def household(p,S,L,h,rows):
    x,y,labels=L.input_frame(rows)
    ix=np.arange(168,len(y)-23)
    hist=np.lib.stride_tricks.sliding_window_view(x,168)[ix-168];tar=np.lib.stride_tricks.sliding_window_view(y,24)[ix]
    ok=np.isfinite(hist).all(1)&np.isfinite(tar).all(1)
    ix,hist,tar=ix[ok],hist[ok],tar[ok];assert len(ix)==p['train_hourly'][h]
    feats=features(hist,pd.to_datetime(labels[ix]))
    stops=np.searchsorted(labels,[v+'T00:00:00' for v in p['boundaries']])
    detail=[];saved={}
    with np.load(ROOT/p['replay']/f'{h}.npz',allow_pickle=False) as archive:
        for j,(lo,hi) in enumerate(zip(stops[:-1],stops[1:],strict=True)):
            fit_rows,val=S.split(ix,lo,hi)
            sample=fit_rows & ((ix%24)%3 == (ix//24)%3)
            assert sample.sum()>=1500 and np.all(ix[sample]+24<=lo)
            target=tar[val]
            np.testing.assert_array_equal(target,archive[f'f{j}_target'])
            np.testing.assert_array_equal(labels[ix[val]],archive[f'f{j}_origin'])
            def keep(k,v):saved[f'f{j}_{k}']=v
            keep('target',target);keep('origin',labels[ix[val]]);keep('g3_total',archive[f'f{j}_total']);by={}
            for s in p['seeds']:
                base=archive[f'f{j}_{s}_g3_prediction'];keep(f'{s}_g3',base)
                base_total=archive[f'f{j}_total']; by[str(s)]={'g3':metrics(target,base)}
                for name in ('median','mean'):
                    direct=fit(p,feats[sample],tar[sample].sum(1),feats[val],name,s)
                    total=(1-p['blend'])*base_total+p['blend']*direct
                    pred=scale(base,total)
                    keep(f'{s}_{name}',pred);keep(f'{s}_{name}_total',total)
                    by[str(s)][name]=metrics(target,pred)
            detail.append({'fold':j+1,'n':len(target),'fit_n':int(sample.sum()),'by_seed':by})
    with (C/'analysis'/f'{h}.npz').open('xb') as f:np.savez_compressed(f,**saved)
    return detail


def assess(p,hh):
    def loss(f,arm,m):return sum(r['n']*np.mean([s[arm][m] for s in r['by_seed'].values()]) for r in f)
    def gain(f,arm,m='mae'):return float(1-loss(f,'median',m)/loss(f,arm,m))
    bases=('g3','mean')
    homes={b:{h:{m:gain(f,b,m) for m in METRICS} for h,f in hh.items()} for b in bases}
    pooled={b:{m:float(np.mean([v[m] for v in homes[b].values()])) for m in METRICS} for b in bases}
    blocks=[{m:float(np.mean([gain(ff[j:j+1],'g3',m) for ff in hh.values()])) for m in METRICS} for j in range(3)]
    g=p['gates'];r=pooled['g3']
    checks=dict(hourly=r['mae']>=g['mae_min'],daily=r['daily_mae']>=g['daily_gain_min'],matched=pooled['mean']['daily_mae']>=g['matched_daily_min'],
        homes=sum(v['mae']>0 and v['daily_mae']>0 for v in homes['g3'].values())>=g['homes_min'],
        folds=sum(v['mae']>0 and v['daily_mae']>0 for v in blocks)>=g['folds_min'],tail=blocks[-1]['mae']>=0.,
        rmse=r['rmse']>=-g['rmse_max_degradation'])
    return dict(passed=all(checks.values()),checks=checks,by_house=homes,by_fold=blocks,pooled=pooled)


def main():
    p=json.loads((C/'protocol_v1.json').read_text());S=load('h11',ROOT/p['helpers'])
    for n,h in S.read(C/'registration.json')['frozen_sha256'].items():assert S.sha(C/n)==h,n
    for n,h in p['source_hashes'].items():assert S.sha(ROOT/n)==h,n
    if sys.argv[1:]==['--synthetic-only']:
        print(json.dumps(synthetic()));return
    assert not sys.argv[1:] and os.environ.get('SLURM_JOB_ID')
    assert len(p['households'])==4 and not set(p['households'])&set(p['reserve'])
    def write(n,v):
        with (C/'analysis'/n).open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
    write('engineering.json',synthetic());L=load('frozen_loader',ROOT/p['loader']);L.verify()
    for k in ('households','reserve','archive','archive_sha256','start','train_end','train_midnights'):
        assert p[k]==L.P[k],k
    rows=L.load_train();assert set(rows)==set(p['households'])
    result={h:household(p,S,L,h,rows[h]) for h in p['households']}
    write('results.json',dict(by_house=result,mechanism=assess(p,result),total_fits=72,independent_reads=0,independent_scores=0))


if __name__=='__main__':
    main()
