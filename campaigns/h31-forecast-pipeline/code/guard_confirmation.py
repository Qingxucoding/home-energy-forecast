"""H31 new-cohort proposal: learn the protection only from pre-test folds."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from confirm_release import (CAMPAIGN, ROOT, candidate_features, import_file, prepare, predict, read,
                             train as final_train)


def activation(protocol, legacy):
    doc=read(CAMPAIGN/'activation.json')
    assert doc['scope']=='one_independent_score_on_new_eight_only'
    assert doc['protocol_sha256']==legacy.H(CAMPAIGN/'protocol_v1.json')
    assert doc['households']==protocol['households']
    assert doc['approval_utc'] and doc['approval_record']
    assert set(doc['households']).isdisjoint(protocol['historically_scored_homes'])
    return doc


def fold_edges(bounds):
    initial=np.datetime64(bounds['start_inclusive'],'D')
    end=np.datetime64(bounds['train_end_exclusive'],'D')
    days=int((end-initial)/np.timedelta64(1,'D'))
    shifts=np.array([197,217,238,330,405,488])*days//488
    result=initial+shifts.astype('timedelta64[D]')
    assert np.all(np.diff(result).astype(int)>=12) and result[-1]==end
    return result


def map_shape(reference, totals):
    pos=np.maximum(reference,0.); w=pos.sum(1,keepdims=True)
    return np.divide(pos,w,out=np.full_like(pos,1/24),where=w>0)*totals[:,None]


def compare_guard(a,b,c,rule):
    if rule['mode']=='reference':return c.copy()
    w=rule['weight']
    assert 0<=w<=1
    z=(1-w)*a+w*b
    np.testing.assert_allclose(z.sum(1),a.sum(1),rtol=0,atol=2e-10)
    return z


def selection(legacy, spec, select_train, select_val, fit, scaler, directory):
    take=lambda mask:{k:a[mask] for k,a in spec.items()}
    directory.mkdir(parents=True)
    choice=legacy.select_baseline(directory.parent.name,take(select_train),take(select_val),scaler('select'),directory)
    if 'seasonal' in choice:
        d=choice['seasonal']
        def predict_baseline(query):return query['x'][:,168-d:192-d]
    else:
        data=legacy.subset(take(fit),choice['variant']); scale=scaler('refit')
        x=legacy.scale_design(data,choice['variant'],choice['annual'],scale)
        y=legacy.labels(data,choice['target'],scale)
        coefficient,intercept=legacy.ridge(x,y,[choice['alpha']])[0]
        np.savez(directory/'refit.npz',coef=coefficient,intercept=intercept)
        legacy.write(directory/'scale.json',asdict(scale))
        def predict_baseline(query):
            q=legacy.scale_design(query,choice['variant'],choice['annual'],scale)
            y=legacy.inverse(q@coefficient.T+intercept,choice['target'],scale)
            return np.maximum(y,0.) if choice['clip'] else y
    return predict_baseline,108+int('seasonal' not in choice)


def fit_guard(protocol,legacy,head,bounded,learner):
    from sklearn.ensemble import ExtraTreesRegressor
    plan=protocol['plan']
    frames=legacy.scan(protocol,{h:row['bounds']['train_end_exclusive'] for h,row in plan.items()})
    out=CAMPAIGN/'guard_fits';out.mkdir()
    states={};fit_count=0
    for h,frame in frames.items():
        b=plan[h]['bounds'];time=frame.hour_start.to_numpy(dtype='U19');obs=frame.energy_kWh.to_numpy()
        available=frame.input_energy_kWh.to_numpy(); n=len(time)
        start=np.datetime64(b['start_inclusive'],'h')
        native=(time.astype('datetime64[h]')-start).astype(np.int64)
        np.testing.assert_array_equal(native,np.arange(n))
        all_ix=np.arange(168,n-23)
        rawx=np.lib.stride_tricks.sliding_window_view(available,168)[all_ix-168]
        rawy=np.lib.stride_tricks.sliding_window_view(obs,24)[all_ix]
        fit_good=np.isfinite(rawx).all(1)&np.isfinite(rawy).all(1)
        ix,x,y=all_ix[fit_good],rawx[fit_good],rawy[fit_good]
        clocks=time[ix]; dates=clocks.astype('datetime64[h]'); midnight=ix%24==0
        spec={'x':x,'y':y,'clocks':clocks,'phase':legacy.prep.build_phase_features(pd.DataFrame({'hour_start':clocks}))}
        xx=legacy.vector(spec); hx=head.features(x,pd.to_datetime(clocks))
        folds=fold_edges(b); history=[]; qa=[]; export={}
        hdir=out/h;hdir.mkdir()
        for j,(begin,last) in enumerate(zip(folds[:-1],folds[1:],strict=True)):
            inner=begin-np.timedelta64(49 if j<2 else 56,'D')
            mature=dates+np.timedelta64(24,'h')
            sel_fit=mature<=inner
            holdout=midnight & (dates>=inner) & (mature<=begin)
            fit=mature<=begin
            query=midnight & (dates>=begin) & (mature<=last)
            take=fit & (ix%24%3 == ix//24%3)
            support=dict(inner_train=int(sel_fit.sum()),inner_validation=int(holdout.sum()),train=int(fit.sum()),
                         sampled_head=int(take.sum()),evaluation=int(query.sum()))
            if min(support['inner_train']/1500,support['inner_validation']/30,support['train']/2500,
                   support['sampled_head']/800,support['evaluation']/12)<1.:
                qa.append(dict(fold=j+1,status='insufficient',**support));continue

            def scale(kind):
                stop=str(inner if kind=='select' else begin)+'T00:00:00'
                return legacy.prep.fit_scale(frame,b['start_inclusive'],stop)

            ref_fn,nfits=selection(legacy,spec,sel_fit,holdout,fit,scale,hdir/f'fold_{j+1}')
            ref=ref_fn({k:v[query] for k,v in spec.items()})
            fit_count+=nfits
            full=[];reshaped=[]; X=xx[fit]; Y=y[fit]
            for seed in protocol['seeds']:
                forest=ExtraTreesRegressor(n_estimators=64,criterion='squared_error',min_samples_leaf=5,max_features=1.,
                         bootstrap=False,n_jobs=4,random_state=seed).fit(X,np.log1p(Y))
                daily=head.fit({'iterations':60},hx[take],y[take].sum(1),hx[query],'median',seed)
                anchor=.5*np.maximum(ref.sum(1),0.)+.5*daily
                hourly=[]
                for i,(active,w) in enumerate(legacy.grouped_weights(forest.apply(X),forest.apply(xx[query]))):
                    scenarios=Y[active];total,_=bounded.changed_totals(scenarios,w,anchor[i],protocol['relative_cap'])
                    v=legacy.optimize(scenarios,w,total);legacy.verify_solution(scenarios,w,v,total);hourly.append(v)
                v=np.array(hourly);full.append(v);reshaped.append(map_shape(ref,v.sum(1)))
                fit_count+=2
            row=dict(target=y[query],reference=ref,h23=np.array(full),reference_shape=np.array(reshaped))
            assert np.isfinite(row['h23']).all() and (row['h23']>=0).all()
            history.append(row)
            export.update({f'f{j}_{k}':a for k,a in row.items()})
            export[f'f{j}_dates']=dates[query]
            qa.append(dict(fold=j+1,status='built',**support))
        rule=(learner.policy(history,protocol['historical_limit']) if len(history)==len(folds)-1 else
              {'mode':'reference','weight':None,'reason':'insufficient pretest fold support'})
        legacy.write(hdir/'policy.json',dict(household=h,policy=rule,folds=qa,train_end=b['train_end_exclusive']))
        np.savez_compressed(hdir/'train_only_folds.npz',**export)
        states[h]=rule
        print(f"{h} train-only policy committed: {rule['mode']}",flush=True)
    legacy.write(CAMPAIGN/'guard_commit.json',dict(rules=states,guard_fits=fit_count,
       files={f.relative_to(CAMPAIGN).as_posix():legacy.H(f) for f in out.rglob('*') if f.is_file()},
       prediction_period_scanned=False))


def freeze_guarded_forecast(protocol,legacy):
    ref=legacy.verify_receipt('prediction_commit.json')
    rules=legacy.verify_receipt('guard_commit.json')['rules']
    saved={}
    for h in protocol['households']:
        d=CAMPAIGN/'predictions'/h;r=np.load(d/'reference.npy',allow_pickle=False)
        for seed in protocol['seeds']:
            with np.load(d/f's{seed}.npz',allow_pickle=False) as z:main=z['h23']
            b=map_shape(r,main.sum(1));mix=.8*main+.2*b
            g=compare_guard(main,b,r,rules[h])
            assert np.isfinite(g).all() and np.isfinite(mix).all()
            out=d/f'guard_s{seed}.npz'
            with out.open('xb') as f:np.savez_compressed(f,guard=g,h23=main,fixed20=mix)
            saved[out.relative_to(CAMPAIGN).as_posix()]=legacy.H(out)
    legacy.write(CAMPAIGN/'guarded_prediction_commit.json',dict(files=saved,guard_commit_sha256=legacy.H(CAMPAIGN/'guard_commit.json'),
        original_prediction_commit_sha256=legacy.H(CAMPAIGN/'prediction_commit.json'),formal_fits=ref['formal_fits']))


def synthetic(protocol,legacy,head,bounded,learner):
    for h in protocol['households']:
        edges=fold_edges(protocol['plan'][h]['bounds'])
        assert len(edges)==6
    x=np.arange(24.)[None,:]; r=np.full((1,24),1.)
    shape=map_shape(r,x.sum(1))
    np.testing.assert_array_equal(compare_guard(x,shape,r,{'mode':'reference','weight':None}),r)
    np.testing.assert_array_equal(compare_guard(x,shape,r,{'mode':'blend','weight':0.}),x)
    np.testing.assert_allclose(compare_guard(x,shape,r,{'mode':'blend','weight':.2}).sum(),x.sum())
    return dict(status='passed',window_design='five frozen pre-test training folds for all eight',
                head=head.synthetic(),allocation=bounded.synthetic(legacy),guard=learner.qa(),checks=['fallback and mass identities'])


def main():
    p,legacy=prepare();head,bounded=candidate_features(p);learner=import_file('historical_guard',ROOT/p['guard_code'])
    if sys.argv[1:]==['synthetic']:
        print(json.dumps(synthetic(p,legacy,head,bounded,learner)));return
    activation(p,legacy)
    assert os.environ.get('SLURM_JOB_ID')
    operation=sys.argv[1]
    if operation=='guard_train':
        legacy.append('exposure.jsonl',event='NEW_COHORT_PRETEST_TRAINING_STARTED',households=p['households'],
                      use='pretest training only')
        fit_guard(p,legacy,head,bounded,learner)
    elif operation in ('pilot','train'):
        final_train(p,legacy,head,first_only=operation=='pilot')
    elif operation=='predict':
        legacy.verify_receipt('guard_commit.json')
        predict(p,legacy,head,bounded); freeze_guarded_forecast(p,legacy)
    else:raise ValueError(operation)


if __name__=='__main__':main()
