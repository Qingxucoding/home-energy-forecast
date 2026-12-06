"""Recompute two-window experiments directly from prediction and score commitments."""
import argparse
from datetime import datetime, timezone
from functools import reduce
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
AUDIT='reviews/20261202_H31_delivery_gate_33/audit.py'
ARMS=('g3','h23','fixed20','h31','two_window')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def locked(path,expected):
    if digest(path)!=expected:raise ValueError(f'Commitment mismatch at {path}')
    return path


def load_audit():
    spec=importlib.util.spec_from_file_location('h31_frozen_audit',ROOT/AUDIT)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def loss_by_arm(y, q, subset):
    d=q[:,subset,:]-y[subset]
    return np.stack((np.abs(d).mean((1,2)),np.sqrt(np.square(d).mean((1,2))),np.abs(d.sum(2)).mean(1)),axis=1)


def metrics(y, predictions, mask, calc):
    values={}
    for arm,q in predictions.items():
        result=loss_by_arm(y,q,mask)
        alternate=np.array([calc.metric(y[mask],seed[mask]) for seed in q])
        np.testing.assert_allclose(result,alternate,rtol=0,atol=2e-11)
        values[arm]=dict(mean=result.mean(0).tolist(),seed=result.tolist())
    return values


def verify_files(path,commit):
    for key,sha in commit['files'].items():
        rel=Path(key)
        assert not rel.is_absolute() and '..' not in rel.parts
        locked(path/rel,sha)


def records(path,p,calc):
    homes={}; daily={};policies={}; resources={};seals={}
    sha_protocol=digest(path/'protocol_v1.json')
    for idx,shard in enumerate(p['shards']):
        work=path/f'shard_{idx}'
        scores=read(work/'score_commit.json'); match=locked(work/'matched_commit.json',scores['sha_matched']);match_info=read(match)
        seals[work.name]={'shard':match_info['sha_protocol'],'score':digest(work/'score_commit.json'),'forecast':digest(match)}
        assert match_info['sha_protocol']==sha_protocol and set(match_info['rules'])==set(shard)
        expected={f'analysis/{h}_score_inputs.npz' for h in shard}
        assert set(scores['files'])==expected and len(match_info['files'])==len(shard)*len(p['seeds'])
        if p['stage']=='independent':
            intent=read(path/'scoring_intent.json'); accessed=read(work/'target_access.json')
            assert intent['commits'][work.name]==digest(match) and accessed=={'households':shard,'job_id':intent['job_id']}
        for field, filename in [('sha_original','prediction_commit.json'),('sha_fit','training_commit.json'),('sha_guard','guard_commit.json')]:
            commitment=read(locked(work/filename,match_info[field]));verify_files(work,commitment)
        assert not read(work/'guard_commit.json')['prediction_period_scanned']
        base_commit=read(work/'prediction_commit.json')['files']
        verify_files(work,match_info)
        resources[work.name]={'train_fits':match_info['train_fits'],'guard_fits':match_info['guard_fits']}
        policies.update(match_info['rules'])
        for h in shard:
            row=p['plan'][h]; b=row['bounds']; independent=p['stage']=='independent'
            start=b['validation_end_exclusive' if independent else 'train_end_exclusive']
            end=b['test_end_exclusive' if independent else 'validation_end_exclusive']
            a,z=[int(np.datetime64(value,'D').astype(np.int64)) for value in (start,end)]
            n=row['valid_origins']['test' if independent else 'validation']
            name=f'analysis/{h}_score_inputs.npz'
            with np.load(locked(work/name,scores['files'][name]),allow_pickle=False) as scored:
                y,days,third,ref=(scored[k] for k in ('y','days','third','reference'))
                forecasts={a:scored[a] for a in ARMS}
            np.testing.assert_array_equal(third,(days-a)*3//(z-a))
            assert y.shape==ref.shape==(n,24) and np.isfinite(y).all() and np.isfinite(ref).all() and (y>=0).all()
            assert len(days)==n and set(third)=={0,1,2} and np.all(np.diff(days)>0) and days[0]>=a and days[-1]<z
            fold_masks={'overall':np.ones(n,dtype=bool),'first':third==0,'middle':third==1,'tail':third==2}
            predictions={'reference': ref[None],**forecasts}
            prefix=work/'predictions'/h
            with np.load(locked(prefix/'inputs.npz',base_commit[f'predictions/{h}/inputs.npz']),allow_pickle=False) as arr:
                issued=arr['clocks'].astype('datetime64[D]').astype(np.int64)
            offsets=np.searchsorted(issued,days)
            assert np.all(offsets<len(issued))
            np.testing.assert_array_equal(issued[offsets],days)
            np.testing.assert_array_equal(np.load(prefix/'reference.npy',allow_pickle=False)[offsets],ref)
            for j,seed in enumerate(p['seeds']):
                with np.load(prefix/f'matched_s{seed}.npz',allow_pickle=False) as issued_forecast:
                    for arm,forecast in forecasts.items():
                        assert forecast.shape==(len(p['seeds']),n,24) and np.isfinite(forecast).all()
                        np.testing.assert_array_equal(issued_forecast[arm][offsets],forecast[j])
            homes[h]={'n':n,'third_n':[int((third==i).sum()) for i in range(3)],
                      'scopes':{name:metrics(y,predictions,mask,calc) for name,mask in fold_masks.items()}}
            daily[h]={'days':days,**{key:np.abs(arr-y).mean(axis=(0,2)) for key,arr in predictions.items()}}
    return homes,daily,policies,resources,seals


def gain(home, arm, comparator, scope='overall', seed=None):
    obs=home['scopes'][scope]
    def vector(key):
        if seed is None or key=='reference':return np.asarray(obs[key]['mean'])
        return np.asarray(obs[key]['seed'][seed])
    baseline=vector(comparator)
    assert np.all(baseline>0)
    return 1-vector(arm)/baseline


def checks(row,g):
    h,r,d=row['vs_218']
    return dict(hourly=h>=g['hourly_min'],rmse=r>=-g['rmse_max_degradation'],daily=d>=-g['daily_max_degradation'],
                worst=row['worst_vs_218']>=-g['worst_max_degradation'],tail=row['tail_vs_218']>=g['tail_min'])


def summarize(path,p,calc):
    homes,daily,rules,resources,seals=records(path,p,calc)
    arms={}; g=p['gates']
    def mean_contrast(arm,comparator,keys,scope='overall',seed=None):
        return np.mean([gain(homes[h],arm,comparator,scope,seed) for h in keys],axis=0).tolist()
    for arm in ARMS:
        rs={h:gain(v,arm,'reference').tolist() for h,v in homes.items()}
        item=dict(vs_218=mean_contrast(arm,'reference',homes),vs_h31=mean_contrast(arm,'h31',homes),
                  worst_vs_218=min(r[0] for r in rs.values()),tail_vs_218=mean_contrast(arm,'reference',homes,'tail')[0],
                  per_household_vs_218=rs,tail_vs_h31=mean_contrast(arm,'h31',homes,'tail')[0],
                  each_third_vs_218=[mean_contrast(arm,'reference',homes,s)[0] for s in ('first','middle','tail')],
                  seed_vs_218={str(s):mean_contrast(arm,'reference',homes,seed=i) for i,s in enumerate(p['seeds'])},
                  panels_vs_218=[mean_contrast(arm,'reference',panel) for panel in p['panels']],
                  panels_vs_h31=[mean_contrast(arm,'h31',panel) for panel in p['panels']])
        item['checks']=checks(item,g)
        arms[arm]=item
    candidate=p['candidate']; picked=arms[candidate]
    def pair(arm,reference):
        data={h:(row['days'],row[reference],row[arm]) for h,row in daily.items()}
        intervals=calc.intervals(p,data)
        return {str(r['block_days']):[-r['ci95'][1],-r['ci95'][0]] for r in intervals}
    pairs={f'{a}_vs_218':pair(a,'reference') for a in ARMS}
    for a in ARMS:
        if a!='h31':pairs[f'{a}_vs_h31']=pair(a,'h31')
    regained=[h for h,q in rules.items() if q['two_window']['decision']=='newly_allowed_one_fold_exception']
    protected=[h for h,q in rules.items() if q['two_window']['mode']=='reference' or q['two_window']['weight']>0]
    if candidate=='two_window':
        mechanism=bool(regained and protected)
    elif candidate=='fixed20':
        mechanism_doc=read(path/'pre_score_qa.json')
        mechanism=mechanism_doc['changed_homes']==p['households'] and mechanism_doc['daily_mass_conserved']
    else:
        raise ValueError(f'No confirmed mechanism defined for {candidate}')
    added=dict(h31_gain=picked['vs_h31'][0]>g['hourly_vs_h31_min_exclusive'],mechanism=mechanism)
    if p['stage']=='independent':
        added['paired_vs_218']=pairs[f'{candidate}_vs_218']['7'][0]>0
        added['paired_vs_h31']=pairs[f'{candidate}_vs_h31']['7'][0]>0
    passed=all(picked['checks'].values()) and all(added.values())
    return dict(utc=datetime.now(timezone.utc).isoformat(),campaign_id=p['campaign_id'],stage=p['stage'],candidate=candidate,
                status='verified_pass' if passed else 'verified_not_passed',passed=passed,additional_checks=added,
                n=sum(h['n'] for h in homes.values()),households=p['households'],arms=arms,pairs=pairs,homes=homes,
                regained=regained,protected=protected,rules=rules,resources=resources,seals=seals,
                candidate_leave_one_out_vs_218={skip:mean_contrast(candidate,'reference',[h for h in homes if h!=skip])[0] for skip in homes},
                raw_meter_reads_during_verification=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();path=a.campaign.resolve()
    assert path.is_relative_to(ROOT/'campaigns')
    p=read(path/'protocol_v1.json')
    for name,sha in read(path/'registration.json')['frozen_sha256'].items():locked(path/name,sha)
    locked(ROOT/AUDIT,p['source_hashes'][AUDIT])
    report=summarize(path,p,load_audit())
    with a.output.open('x',encoding='utf-8') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({k:report[k] for k in ('status','n','regained','protected','additional_checks')}))
    print(json.dumps({a:{k:v[k] for k in ('vs_218','vs_h31','worst_vs_218','tail_vs_218','panels_vs_218','panels_vs_h31','checks')} for a,v in report['arms'].items()}))


if __name__=='__main__':
    main()
