"""Reproduce the released fixed 20% forecasts from frozen model checkpoints."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from joblib import load

ROOT=Path(__file__).resolve().parents[2]
CAMPAIGN=ROOT/'campaigns/20261202_topic7_fixed20_confirmation_75'
sys.path.insert(0,str(CAMPAIGN/'code'))
from run_stage import checked_protocol, digest, read, scope, software, write


def locked(path, sha):
    if digest(path)!=sha:
        raise ValueError(f'Freeze mismatch at {path}')
    return path


def verify(value, frozen):
    np.testing.assert_allclose(value,frozen,rtol=0,atol=2e-10)
    return float(np.max(np.abs(value-frozen)))


def replay_home(protocol, shard, home, seeds, index):
    config=scope(protocol,shard)
    location=CAMPAIGN/f'shard_{shard}'
    legacy,release,guard,head,bounded,_=software(config,location)
    scored_commit=read(location/'score_commit.json')
    forecast_lock=read(locked(location/'matched_commit.json',scored_commit['sha_matched']))
    files={}
    for key,name in [('sha_fit','training_commit.json'),('sha_original','prediction_commit.json')]:
        files.update(read(locked(location/name,forecast_lock[key]))['files'])
    files.update(forecast_lock['files'])
    def artifact(name):
        return locked(location/name,files[name])
    fit=f'fits/{home}'
    pred=f'predictions/{home}'
    with np.load(artifact(f'{fit}/rows.npz'),allow_pickle=False) as arrays:
        train=dict(arrays)
    with np.load(artifact(f'{pred}/inputs.npz'),allow_pickle=False) as arrays:
        issued=dict(arrays)
    for name in ('baseline/selection.json','baseline/scale.json','baseline/refit.npz'):
        if f'{fit}/{name}' in files: artifact(f'{fit}/{name}')
    clocks=issued['clocks']
    if index is None:
        entry=f'analysis/{home}_score_inputs.npz'
        with np.load(locked(location/entry,scored_commit['files'][entry]),allow_pickle=False) as scores:
            selection=np.array([0,len(scores['y'])//2,len(scores['y'])-1])
            day=scores['days'][selection]
            actual=scores['y'][selection]
        result_days=clocks.astype('datetime64[D]').astype(np.int64)
        indices=np.searchsorted(result_days,day)
        np.testing.assert_array_equal(result_days[indices],day)
    else:
        if not 0<=index<len(clocks):raise ValueError(f'Origin index outside 0..{len(clocks)-1}')
        indices=np.array([index]);actual=None
    query={key:value[indices] for key,value in issued.items()}
    baseline=legacy.baseline(home,query)
    known=np.load(artifact(f'{pred}/reference.npy'),allow_pickle=False)[indices]
    delta=verify(baseline,known)
    queries=legacy.vector(query)
    past=legacy.vector(train)
    examples=[dict(index=int(i),origin=str(clocks[i]),baseline=known[j].tolist(),seeds={}) for j,i in enumerate(indices)]
    if actual is not None:
        for row,y in zip(examples,actual,strict=True):row['actual']=y.tolist()
    for seed in seeds:
        tree=load(artifact(f'{fit}/forest_{seed}.joblib'))
        model=load(artifact(f'{fit}/head_{seed}.joblib'))
        anchor=release.totals(config,query,baseline,head,model)
        forecast=[];g3=[]
        for j,(active,weights) in enumerate(legacy.grouped_weights(tree.apply(past),tree.apply(queries))):
            values=train['y'][active]
            total,_=bounded.changed_totals(values,weights,anchor[j],config['relative_cap'])
            forecast.append(legacy.optimize(values,weights,total))
            g3.append(legacy.optimize(values,weights,max(0.,float(baseline[j].sum()))))
        h23=np.asarray(forecast)
        shape=guard.map_shape(baseline,h23.sum(1))
        h31=guard.compare_guard(h23,shape,baseline,forecast_lock['rules'][home]['h31'])
        checked={'g3':np.array(g3),'h23':h23,'h31':h31,'fixed20':.8*h23+.2*shape}
        with np.load(artifact(f'{pred}/matched_s{seed}.npz'),allow_pickle=False) as frozen:
            for name,value in checked.items():
                expected=frozen[name][indices];delta=max(delta,verify(value,expected))
                for example,row in zip(examples,expected,strict=True):example['seeds'].setdefault(str(seed),{})[name]=row.tolist()
    return {'examples':examples,'policy':forecast_lock['rules'][home]['h31']},delta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument('--export-demo',action='store_true');m.add_argument('--house')
    p.add_argument('--output',type=Path);p.add_argument('--seed',type=int,default=17);p.add_argument('--index',type=int,default=0)
    args=p.parse_args()
    model_lock=read(Path(__file__).resolve().with_name('MODEL_LOCK.json'))
    for name,sha in model_lock['metadata_sha256'].items():
        locked(ROOT/name,sha)
    protocol=checked_protocol()
    result=read(CAMPAIGN/'analysis/independent_recalculation.json')
    assert result['passed'] and result['candidate']=='fixed20' and result['stage']=='independent'
    homes=protocol['households'] if args.export_demo else [args.house]
    seeds=protocol['seeds'] if args.export_demo else [args.seed]
    assert set(homes)<=set(protocol['households']) and set(seeds)<=set(protocol['seeds'])
    summary=dict(vs_218=result['arms']['fixed20']['vs_218'],vs_h31=result['arms']['fixed20']['vs_h31'],origins=result['n'],
                 ci95_218=result['pairs']['fixed20_vs_218']['7'],ci95_h31=result['pairs']['fixed20_vs_h31']['7'])
    export=dict(release='H33-v1.0',households={},max_abs_delta_kwh=0.,n_replays=0,summary=summary,
                new_fits=0,new_target_access=0,new_independent_scores=0)
    for h in homes:
        shard=next(i for i,chunk in enumerate(protocol['shards']) if h in chunk)
        entry,error=replay_home(protocol,shard,h,seeds,None if args.export_demo else args.index)
        export['max_abs_delta_kwh']=max(export['max_abs_delta_kwh'],error)
        export['households'][h]=entry;export['n_replays']+=len(entry['examples'])*len(seeds)
    if args.output:write(args.output,export)
    else:print(json.dumps(export,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
