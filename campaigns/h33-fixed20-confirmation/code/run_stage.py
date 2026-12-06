"""Run a fixed development or independent forecasting panel with sealed predictions."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from guard_rule import synthetic, two_window

CAMPAIGN = Path(__file__).resolve().parents[1]
ROOT = CAMPAIGN.parents[1]
ARMS = ('g3','h23','fixed20','h31','two_window')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def log(path, event, **fields):
    with path.open('a', encoding='utf-8') as stream:
        row = dict(event=event, utc=datetime.now(timezone.utc).isoformat(), job_id=os.getenv('SLURM_JOB_ID'), **fields)
        stream.write(json.dumps(row, allow_nan=False)+'\n')


def checked_protocol():
    for n,h in read(CAMPAIGN/'registration.json')['frozen_sha256'].items():
        if digest(CAMPAIGN/n)!=h: raise ValueError(f'Registration mismatch for {n}')
    p = read(CAMPAIGN/'protocol_v1.json')
    for n,h in p['source_hashes'].items():
        if digest(ROOT/n)!=h: raise ValueError(f'Source commitment mismatch for {n}')
    assert digest(ROOT/'deliveries/H31-v1.0.zip') == p['expected_release_sha256']
    homes = p['households']
    assert homes == list(p['plan']) == [h for group in p['shards'] for h in group]
    assert len(homes) == len(set(homes)) and not set(homes)&set(p['excluded'])
    if p['stage']=='independent':
        act=read(CAMPAIGN/'activation.json')
        assert len(homes)==8 and act['households']==homes and act['protocol_sha256']==digest(CAMPAIGN/'protocol_v1.json')
        assert act['scope']=='one_independent_score_on_new_eight_only' and act['approval_record'] and act['approval_utc']
    else:
        assert p['stage']=='development' and p['exposure']['independent_target_reads']==0
        assert all('test_end_exclusive' not in r['bounds'] for r in p['plan'].values())
    return p


def software(p, path):
    sys.path.insert(0, str(ROOT/p['legacy_code']))
    import confirm as legacy
    import confirm_release as release
    import guard_confirmation as guard
    import model, allocate, distribution
    for module in (legacy, release, guard, model, allocate, distribution):
        assert Path(module.__file__).resolve().parent == ROOT/p['legacy_code']
    # The original routines are frozen. Redirect every writable module to this shard.
    legacy.C = model.C = allocate.C = distribution.C = path
    release.CAMPAIGN = guard.CAMPAIGN = path
    head,bounded=release.candidate_features(p)
    learner=release.import_file('original_h31_policy',ROOT/p['guard_code'])
    return legacy,release,guard,head,bounded,learner


def scope(p, shard):
    homes=p['shards'][shard]
    return {**p,'households':homes,'plan':{h:p['plan'][h] for h in homes}}


def fit_plan(p, frames, legacy):
    if p['stage']=='independent':
        return p
    plan={}
    for home,row in p['plan'].items():
        b=row['bounds']
        end=b['train_end_exclusive']
        inner=(pd.Timestamp(end)-pd.Timedelta(days=p['inner_selection_days'])).strftime('%Y-%m-%dT%H:%M:%S')
        contract=dict(start_inclusive=b['start_inclusive'],train_end_exclusive=inner,
                      validation_end_exclusive=end,test_end_exclusive=b['validation_end_exclusive'])
        parts=legacy.frame_data(frames[home],contract)
        counts={k:len(v['y']) for k,v in parts.items()}
        assert counts['train']>=2500 and counts['validation']>=30
        plan[home]=dict(bounds=contract,valid_origins={**counts,'test':row['valid_origins']['validation']})
    return {**p,'plan':plan}


def prepare(p, shard):
    p=scope(p,shard)
    path=CAMPAIGN/f'shard_{shard}'
    path.mkdir()
    (path/'analysis').mkdir()
    legacy,release,guard,head,bounded,learner=software(p,path)
    raw_scan=legacy.scan
    train_bound={h:r['bounds']['train_end_exclusive'] for h,r in p['plan'].items()}
    fit_bound={h:r['bounds']['validation_end_exclusive'] for h,r in p['plan'].items()} if p['stage']=='independent' else train_bound
    log(path/'exposure.jsonl','historical_train_started',households=p['households'],latest_fit_boundary=fit_bound,target_score_times=0)
    frames=raw_scan(p,fit_bound)

    def cutoff_scan(request, cutoffs=None):
        assert list(request['plan'])==p['households'] and set(cutoffs)==set(frames)
        assert all(cutoffs[h]<=fit_bound[h] for h in p['households'])
        return {h:f.loc[f.hour_start<cutoffs[h]].copy() for h,f in frames.items()}

    trained=fit_plan(p,frames,legacy)
    legacy.scan=cutoff_scan
    guard.fit_guard(p,legacy,head,bounded,learner)
    release.train(trained,legacy,head,first_only=True)
    release.train(trained,legacy,head,first_only=False)
    legacy.scan=raw_scan
    write(path/'forecast_plan.json',trained['plan'])
    release.predict(trained,legacy,head,bounded)

    origin=legacy.verify_receipt('prediction_commit.json')
    historical=legacy.verify_receipt('guard_commit.json')
    registered_candidate=p['candidate']
    rules={h:{'h31':q,'two_window':two_window(q)} for h,q in historical['rules'].items()}
    saved={}
    for home in p['households']:
        pred=path/'predictions'/home
        reference=np.load(pred/'reference.npy',allow_pickle=False)
        for seed in p['seeds']:
            with np.load(pred/f's{seed}.npz',allow_pickle=False) as arrays:
                h23,g3=arrays['h23'],arrays['g3']
            baseline_shape=guard.map_shape(reference,h23.sum(1))
            both={a:guard.compare_guard(h23,baseline_shape,reference,q) for a,q in rules[home].items()}
            fixed=.8*h23+.2*baseline_shape
            out=pred/f'matched_s{seed}.npz'
            with out.open('xb') as handle:
                np.savez_compressed(handle,g3=g3,h23=h23,fixed20=fixed,**both)
            saved[out.relative_to(path).as_posix()]=digest(out)
    write(path/'matched_commit.json',dict(sha_protocol=digest(CAMPAIGN/'protocol_v1.json'),
         sha_original=digest(path/'prediction_commit.json'),sha_guard=digest(path/'guard_commit.json'),
         sha_fit=digest(path/'training_commit.json'),sha_clock_plan=digest(path/'forecast_plan.json'), rules=rules,
         train_fits=origin['formal_fits'],guard_fits=historical['guard_fits'],files=saved,candidate=registered_candidate))


def verify_shard(p, shard):
    p=scope(p,shard)
    path=CAMPAIGN/f'shard_{shard}'
    legacy,release,guard,_,_,_=software(p,path)
    lock=read(path/'matched_commit.json')
    assert lock['sha_protocol']==digest(CAMPAIGN/'protocol_v1.json')
    references={'original':'prediction_commit.json','guard':'guard_commit.json','fit':'training_commit.json','clock_plan':'forecast_plan.json'}
    for key,name in references.items():
        assert lock[f'sha_{key}']==digest(path/name)
        if key!='clock_plan': legacy.verify_receipt(name)
    assert len(lock['files'])==len(p['households'])*len(p['seeds'])
    for name,expected in lock['files'].items(): assert digest(path/name)==expected
    for h,rules in lock['rules'].items():
        assert rules['two_window']==two_window(rules['h31'])
        folder=path/'predictions'/h
        ref=np.load(folder/'reference.npy',allow_pickle=False)
        for seed in p['seeds']:
            with np.load(folder/f's{seed}.npz',allow_pickle=False) as original, np.load(folder/f'matched_s{seed}.npz',allow_pickle=False) as a:
                assert set(a.files)==set(ARMS) and all(a[k].shape==ref.shape and np.isfinite(a[k]).all() for k in ARMS)
                np.testing.assert_array_equal(a['g3'],original['g3'])
                np.testing.assert_array_equal(a['h23'],original['h23'])
                base=a['h23']; shape=guard.map_shape(ref,base.sum(1))
                np.testing.assert_allclose(a['fixed20'],.8*base+.2*shape,rtol=0,atol=2e-10)
                for arm,rule in rules.items():
                    np.testing.assert_array_equal(a[arm],guard.compare_guard(base,shape,ref,rule))
    return path,p,legacy,lock


def score(p, shard):
    path,p,legacy,lock=verify_shard(p,shard)
    if p['stage']=='independent':
        assert (CAMPAIGN/'scoring_intent.json').is_file() and (CAMPAIGN/'exposure.jsonl').is_file()
        intent=read(CAMPAIGN/'scoring_intent.json')
        assert intent['job_id']==os.environ['SLURM_JOB_ID'] and intent['commits'][path.name]==digest(path/'matched_commit.json')
        assert not (path/'target_access.json').exists()
        write(path/'target_access.json',dict(job_id=os.environ['SLURM_JOB_ID'],households=p['households']))
        bound_name='test_end_exclusive'
    else:
        bound_name='validation_end_exclusive'
    bounds={h:r['bounds'][bound_name] for h,r in p['plan'].items()}
    frames=legacy.scan(p,bounds)
    files={}
    for h,frame in frames.items():
        row=p['plan'][h]; b=row['bounds']
        if p['stage']=='independent':
            windows,_,coverage=legacy.prep.build_windows(frame,b)
            assert coverage['test']['valid_origins']==row['valid_origins']['test']
            test=windows['test']; _,y=legacy.prep.materialize_energy(frame,test.origin_pos.to_numpy(int))
            clocks=test.origin_source_clock.to_numpy(dtype='U19')
            start=b['validation_end_exclusive']
        else:
            truth=legacy.frame_data(frame,b)['validation']
            clocks,y=truth['clocks'],truth['y']
            assert len(clocks)==row['valid_origins']['validation']
            start=b['train_end_exclusive']
        days=clocks.astype('datetime64[D]').astype(np.int64)
        begin,end=(int(np.datetime64(x,'D').astype(np.int64)) for x in (start,bounds[h]))
        third=(days-begin)*3//(end-begin)
        assert np.all((0<=third)&(third<3)) and set(third)=={0,1,2}
        folder=path/'predictions'/h
        with np.load(folder/'inputs.npz',allow_pickle=False) as raw:
            index=np.searchsorted(raw['clocks'],clocks)
            assert (index<len(raw['clocks'])).all() and np.array_equal(clocks,raw['clocks'][index])
        ref=np.load(folder/'reference.npy',allow_pickle=False)[index]
        arrays={a:[] for a in ARMS}
        for seed in p['seeds']:
            with np.load(folder/f'matched_s{seed}.npz',allow_pickle=False) as forecast:
                for arm in ARMS: arrays[arm].append(forecast[arm][index])
        out=path/'analysis'/f'{h}_score_inputs.npz'
        with out.open('xb') as stream:
            np.savez_compressed(stream,y=y,days=days,third=third,reference=ref,**arrays)
        files[out.relative_to(path).as_posix()]=digest(out)
    write(path/'score_commit.json',dict(sha_matched=digest(path/'matched_commit.json'), files=files))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['synthetic','prepare','score','development'])
    parser.add_argument('--shard',type=int,default=0)
    args=parser.parse_args()
    if args.mode=='synthetic':
        print(json.dumps(synthetic()))
        return
    if not os.getenv('SLURM_JOB_ID'): raise ValueError('Use a Slurm compute node')
    p=checked_protocol()
    assert 0<=args.shard<len(p['shards'])
    if args.mode=='development':
        assert p['stage']=='development'
        prepare(p,args.shard)
        score(p,args.shard)
    elif args.mode=='prepare':
        prepare(p,args.shard)
    else:
        score(p,args.shard)


if __name__=='__main__':
    main()
