"""Train, commit and review an eight-house H23 confirmation."""
import importlib.util
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

CAMPAIGN = Path(__file__).resolve().parents[1]
ROOT = CAMPAIGN.parents[1]
ARMS = ('h23', 'h19', 'g3', 'reverse')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare():
    protocol = read(CAMPAIGN/'protocol_v1.json')
    sys.path.insert(0, str(CAMPAIGN/'code'))
    import confirm as legacy
    assert Path(legacy.__file__).parent == CAMPAIGN/'code'
    for name, digest in read(CAMPAIGN/'registration.json')['frozen_sha256'].items():
        assert legacy.H(CAMPAIGN/name) == digest, name
    for name, digest in protocol['source_hashes'].items():
        assert legacy.H(ROOT/name) == digest, name
    assert list(protocol['plan']) == protocol['households'] == protocol['reserve']
    assert len(protocol['households']) == 8 and set(protocol['households']).isdisjoint(protocol['historically_scored_homes'])
    assert legacy.C == CAMPAIGN and legacy.ROOT == ROOT
    return protocol, legacy


def candidate_features(protocol):
    h18 = import_file('daily', ROOT/protocol['head_code'])
    h23 = import_file('bounded', ROOT/protocol['bounded_code'])
    return h18, h23


def totals(protocol, history, reference, head, model):
    features = head.features(history['x'], pd.to_datetime(history['clocks']))
    raw = np.maximum(model.predict(features), 0.)
    return 0.5*np.maximum(reference.sum(1), 0.) + 0.5*raw


def train(protocol, legacy, head, first_only=False):
    # Cut off reads at the end of the fixed pre-test validation window.
    frames = legacy.scan(protocol, {h:row['bounds']['validation_end_exclusive'] for h,row in protocol['plan'].items()})
    from joblib import dump
    from sklearn.ensemble import HistGradientBoostingRegressor
    fit_count = 0
    homes = protocol['households'][:1] if first_only else protocol['households'][1:]
    for house in homes:
        frame = frames[house]
        row = protocol['plan'][house]
        bounds = row['bounds']
        split = legacy.frame_data(frame,bounds)
        assert {k:len(v['y']) for k,v in split.items()} == {k:row['valid_origins'][k] for k in ('train','validation')}
        scale = legacy.prep.fit_scale(frame,bounds['start_inclusive'],bounds['train_end_exclusive'])
        final_scale = legacy.prep.fit_scale(frame,bounds['start_inclusive'],bounds['validation_end_exclusive'])
        out = CAMPAIGN/'fits'/house
        baseline_dir = out/'baseline'
        baseline_dir.mkdir(parents=True)
        selected = legacy.select_baseline(house,split['train'],split['validation'],scale,baseline_dir)
        fit_count += 108
        final = legacy.refit_rows(frame,bounds)
        if 'seasonal' not in selected:
            chosen = legacy.subset(final,selected['variant'])
            mat = legacy.scale_design(chosen,selected['variant'],selected['annual'],final_scale)
            target = legacy.labels(chosen,selected['target'],final_scale)
            coeff,bias = legacy.ridge(mat,target,[selected['alpha']])[0]
            np.savez(baseline_dir/'refit.npz',coef=coeff,intercept=bias)
            fit_count += 1
        legacy.write(baseline_dir/'scale.json',dict(selection=asdict(scale),refit=asdict(final_scale)))
        np.savez(out/'rows.npz',**final)
        x = legacy.vector(final)
        dates = pd.to_datetime(final['clocks'])
        offsets = (final['clocks'].astype('datetime64[h]')-np.datetime64(bounds['start_inclusive'],'h')).astype(np.int64)
        subset = offsets%24%3 == offsets//24%3
        hx = head.features(final['x'][subset], dates[subset])
        hy = final['y'][subset].sum(1)
        assert len(hy)>=500
        assert np.max(final['clocks'].astype('datetime64[h]'))+np.timedelta64(24,'h') <= np.datetime64(bounds['validation_end_exclusive'],'h')
        for seed in protocol['seeds']:
            forest = ExtraTreesRegressor(n_estimators=64,criterion='squared_error',min_samples_leaf=5,max_features=1.,
                                         bootstrap=False,n_jobs=4,random_state=seed).fit(x,np.log1p(final['y']))
            robust = HistGradientBoostingRegressor(loss='absolute_error',max_iter=60,learning_rate=.07,max_leaf_nodes=7,
                min_samples_leaf=40,max_bins=63,l2_regularization=1.,max_features=.80,early_stopping=False,random_state=seed).fit(hx,hy)
            dump(forest,out/f'forest_{seed}.joblib')
            dump(robust,out/f'head_{seed}.joblib')
            fit_count += 2
            legacy.append('experiments.jsonl',event='refit_forest_and_daily_head',house=house,seed=seed,formal_fits=2)
        legacy.write(out/'assessment.json',dict(fit_rows=len(x),daily_head_rows=int(subset.sum()),selected=selected,status='trained'))
        print(f'{house} refit complete, {len(x)} rows, {int(subset.sum())} head rows',flush=True)
    if first_only:
        legacy.write(CAMPAIGN/'analysis/pilot.json',dict(formal_fits=fit_count,households=homes,performance_tested=False))
    else:
        fit_count += read(CAMPAIGN/'analysis/pilot.json')['formal_fits']
        legacy.receipt('training_commit.json',['fits'],fit_count)


def predict(protocol, legacy, head, bounded):
    from joblib import load
    registry = legacy.verify_receipt('training_commit.json')
    cutoffs = {h:(pd.Timestamp(row['bounds']['test_end_exclusive'])-pd.Timedelta(days=1)).strftime('%Y-%m-%dT%H:%M:%S')
               for h,row in protocol['plan'].items()}
    legacy.append('exposure.jsonl',event='INDEPENDENT_ROLLING_HISTORY_STARTED',households=protocol['households'],
                  cutoff=cutoffs,target_scoring_started=False)
    frames = legacy.scan(protocol,cutoffs)
    for house, frame in frames.items():
        bounds = protocol['plan'][house]['bounds']
        ext = pd.DataFrame(dict(hour_start=pd.date_range(cutoffs[house],periods=24,freq='h').strftime('%Y-%m-%dT%H:%M:%S'),
                                input_energy_kWh=np.nan))
        raw = legacy.lagged(pd.concat([frame,ext[ext.hour_start>frame.hour_start.iloc[-1]]],ignore_index=True),bounds)
        assert len(raw['clocks'])>=protocol['plan'][house]['valid_origins']['test']
        baseline = legacy.baseline(house,raw)
        out = CAMPAIGN/'predictions'/house
        out.mkdir(parents=True)
        np.savez(out/'inputs.npz',**raw)
        np.save(out/'reference.npy',baseline)
        with np.load(CAMPAIGN/'fits'/house/'rows.npz',allow_pickle=False) as arrays:
            final=dict(arrays)
        features=legacy.vector(final)
        query=legacy.vector(raw)
        for seed in protocol['seeds']:
            forest=load(CAMPAIGN/'fits'/house/f'forest_{seed}.joblib')
            total_model=load(CAMPAIGN/'fits'/house/f'head_{seed}.joblib')
            anchored=totals(protocol,raw,baseline,head,total_model)
            strong=np.maximum(baseline.sum(1),0.)
            pred={arm:[] for arm in ARMS}
            regular,reverse=[],[]
            for i,(active,w) in enumerate(legacy.grouped_weights(forest.apply(features),forest.apply(query))):
                values=final['y'][active]
                up,down=bounded.changed_totals(values,w,anchored[i],protocol['relative_cap'])
                regular.append(up)
                reverse.append(down)
                for arm,total in zip(ARMS,(up,anchored[i],strong[i],down),strict=True):
                    y=legacy.optimize(values,w,total)
                    legacy.verify_solution(values,w,y,total)
                    pred[arm].append(y)
            np.savez(out/f's{seed}.npz',**{a:np.asarray(v) for a,v in pred.items()},anchored=anchored,
                     bounded_total=np.asarray(regular),reverse_total=np.asarray(reverse))
        print(f'{house} forecasts committed locally, {len(raw["clocks"])} input-valid origins',flush=True)
    legacy.receipt('prediction_commit.json',['predictions'],registry['formal_fits'])


def main():
    protocol, legacy = prepare()
    head, bounded = candidate_features(protocol)
    mode = sys.argv[1]
    if mode=='synthetic':
        print(json.dumps({'head':head.synthetic(),'bounded':bounded.synthetic(legacy)}))
        return
    assert os.environ.get('SLURM_JOB_ID')
    if mode=='pilot':
        assert not (CAMPAIGN/'analysis/pilot.json').exists()
        legacy.append('exposure.jsonl',event='INDEPENDENT_PRETEST_HISTORY_STARTED',households=protocol['households'],
                      target_scoring_started=False)
        train(protocol,legacy,head,first_only=True)
    elif mode=='train':
        train(protocol,legacy,head)
    elif mode=='predict':
        predict(protocol,legacy,head,bounded)
    else:
        raise ValueError(mode)


if __name__=='__main__':
    main()
