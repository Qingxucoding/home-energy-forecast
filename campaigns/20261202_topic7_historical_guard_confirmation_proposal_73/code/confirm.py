"""One-shot confirmation on the two households reserved by quality metadata."""
import csv
import math
import subprocess
import io
from dataclasses import asdict
from model import *
import pandas as pd
import preprocessing as prep
from annual import features as annual
from allocate import optimize, verify_solution, grouped_weights, euclidean
from distribution import medians
from score_util import bootstrap, gates, metric_alternate


def scan(p, cutoffs=None):
    import contextlib
    houses=p["plan"]
    rows={h:[] for h in houses}
    file=ROOT/p["source_archive"]
    assert H(file)==p["source_sha256"]
    with subprocess.Popen(["unzip","-p",str(file),"CC_LCL-FullData.csv"],stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as process:
        f=csv.reader(io.TextIOWrapper(process.stdout,encoding="utf-8-sig",newline=""))
        assert len(next(f))==4
        progressed=False
        complete=False
        try:
            for row in f:
                h=row[0]
                if h in houses:
                    progressed=True
                    assert row[1]=="Std"
                    if cutoffs is None or row[2].replace(" ","T")[:19]<=cutoffs[h]:
                        rows[h].append((row[2],row[3]))
                elif progressed and h>max(houses):
                    complete=True
                    break
        finally:
            f=None
            process.stdout.close()
            if process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
        assert complete and all(rows.values()),"Incomplete reserved-house stream"
    return {h:prep.build_hourly_table(pd.DataFrame(v,columns=["DateTime","kwh"]),"end")[0] for h,v in rows.items()}

def frame_data(f,bounds):
    rows={}
    hourly=f.hour_start.to_numpy(dtype="U19")
    input_ok,target_ok=prep._window_flags(f.input_energy_kWh.to_numpy(),f.observed_mask.to_numpy())
    phase=prep.build_phase_features(f)
    for part in ("train","validation"):
        start=bounds["start_inclusive"] if part=="train" else bounds["train_end_exclusive"]
        end=bounds["train_end_exclusive"] if part=="train" else bounds["validation_end_exclusive"]
        end_index=np.searchsorted(hourly,end)
        eligible=(hourly>=start)&(np.arange(len(hourly))+24<=end_index)&input_ok&target_ok
        if part=="validation":
            eligible&=np.array([c[11:13]=="00" for c in hourly])
        ids=np.flatnonzero(eligible)
        x,y=prep.materialize_energy(f,ids)
        rows[part]=dict(x=x,y=y,phase=phase[ids],clocks=hourly[ids])
    return rows


def design(d,variant,ann):
    v=d["x"]
    if variant=="RidgePhaseHourly":
        v=np.column_stack([v,d["phase"]])
    if ann:
        v=np.column_stack([v,annual(d["clocks"])])
    return v


def scale_design(d,variant,ann,scale):
    x=design(d,variant,ann).copy()
    x[:,:168]=(x[:,:168]-scale.mean)/scale.std
    return x


def subset(d,variant):
    if variant!="RidgeDaily":
        return d
    keep=np.array([c[11:13]=="00" for c in d["clocks"]])
    return {k:v[keep] for k,v in d.items()}


def labels(d,transform,scale):
    return np.log1p(d["y"]) if transform=="log1p" else (d["y"]-scale.mean)/scale.std


def inverse(pred,transform,scale):
    return np.expm1(pred) if transform=="log1p" else pred*scale.std+scale.mean


ALPHAS=(.0001,.001,.01,.1,1.,10.,100.,1000.,10000.)


def ridge(x,y,alphas):
    mx,my=x.mean(0),y.mean(0)
    u,s,vt=np.linalg.svd(x-mx,full_matrices=False)
    z=u.T@(y-my)
    models=[]
    for a in alphas:
        coef=(vt.T@((s/(s*s+a))[:,None]*z)).T
        models.append((coef,my-mx@coef.T))
    return models


def select_baseline(h,t,v,scale,out):
    candidates=[]
    def add(pred,cfg):
        candidates.append((float(np.abs(pred-v["y"]).mean()),cfg))
    for ann in (False,True):
        for target in ("raw","log1p"):
            if ann is False and target=="log1p":
                add(v["x"][:,-24:],dict(seasonal=24))
                add(v["x"][:,:24],dict(seasonal=168))
            for variant in ("RidgeRaw","RidgePhaseHourly","RidgeDaily"):
                data=subset(t,variant)
                x,y=scale_design(data,variant,ann,scale),labels(data,target,scale)
                v1=scale_design(v,variant,ann,scale)
                key=f"{int(ann)}_{target}_{variant}"
                fits=ridge(x,y,ALPHAS)
                np.savez(out/f"{key}.npz",coef=np.stack([m[0] for m in fits]),intercept=np.stack([m[1] for m in fits]))
                for alpha,(c,b) in zip(ALPHAS,fits):
                    pred=inverse(v1@c.T+b,target,scale)
                    for clip in (False,True):
                        add(np.maximum(pred,0) if clip else pred,dict(annual=ann,target=target,variant=variant,alpha=alpha,clip=clip))
                append("experiments.jsonl",experiment_id=f"confirmation_{h}_{key}",status="completed",formal_fits=9)
    assert len(candidates)==218
    i=min(range(218),key=lambda i:(candidates[i][0],i))
    write(out/"selection.json",dict(ordered_candidates=candidates,winner=i,selected=candidates[i][1]))
    return candidates[i][1]


def refit_rows(f,bounds):
    end=pd.Timestamp(bounds["validation_end_exclusive"])
    n=int((end-pd.Timestamp(bounds["start_inclusive"]))/pd.Timedelta(hours=1))
    x=f.input_energy_kWh.to_numpy()
    y=f.energy_kWh.to_numpy()
    i=np.arange(168,n-24+1)
    history=np.lib.stride_tricks.sliding_window_view(x,168)
    target=np.lib.stride_tricks.sliding_window_view(y,24)
    i=i[np.isfinite(history[i-168]).all(1)&np.isfinite(target[i]).all(1)]
    h,l=prep.materialize_energy(f,i)
    return dict(x=h,y=l,phase=prep.build_phase_features(f)[i],clocks=f.hour_start.to_numpy(dtype="U19")[i])


def vector(d):
    return np.column_stack([d["x"],d["phase"],weekly_profile(d["x"])])


def train(p, pilot=False):
    start=time.monotonic()
    frames=scan(p,{h:r["bounds"]["validation_end_exclusive"] for h,r in p["plan"].items()})
    for h,f in frames.items():
        if (h==p["households"][0])!=pilot:
            continue
        r=p["plan"][h]
        b=r["bounds"]
        split=frame_data(f,b)
        assert {k:len(v["y"]) for k,v in split.items()}=={k:r["coverage"][k]["valid_origins"] for k in ("train","validation")}
        train_scale=prep.fit_scale(f,b["start_inclusive"],b["train_end_exclusive"])
        final_scale=prep.fit_scale(f,b["start_inclusive"],b["validation_end_exclusive"])
        out=C/"fits"/h
        old=out/"baseline"
        old.mkdir(parents=True)
        selected=select_baseline(h,split["train"],split["validation"],train_scale,old)
        final=refit_rows(f,b)
        np.savez(out/"rows.npz",**final)
        if "seasonal" not in selected:
            fs=subset(final,selected["variant"])
            c,inter=ridge(scale_design(fs,selected["variant"],selected["annual"],final_scale),
                labels(fs,selected["target"],final_scale),[selected["alpha"]])[0]
            np.savez(old/"refit.npz",coef=c,intercept=inter)
            append("experiments.jsonl",experiment_id=f"confirmation_{h}_Ridge_refit",status="completed",formal_fits=1)
        write(old/"scale.json",dict(selection=asdict(train_scale),refit=asdict(final_scale)))
        x=vector(final)
        for s in p["seeds"]:
            model,seconds=fit(s,x,np.log1p(final["y"]),out/str(s)/"attempt_01")
            append("experiments.jsonl",experiment_id=f"confirmation_{h}_{s}",status="completed",formal_fits=1,seconds=seconds)
        write(out/"assessment.json",dict(status="trained",training_rows=len(x),best_baseline=selected,independent_scoring_started=False))
    if pilot:
        wall=time.monotonic()-start
        passed=3*wall+60<=p["budget"]["stage_seconds"]["train"]
        write(C/"stages/pilot/assessment.json",dict(status="accepted_unscored" if passed else "budget_blocked",wall_seconds=wall,
            reused_household=p["households"][0],test_performance_inspected=False))
        assert passed
    else:
        receipt("training_commit.json",["fits"],model_fits_count(p))


def model_fits_count(p):
    return 216+6+sum((C/"fits"/h/"baseline"/"refit.npz").exists() for h in p["households"])


def receipt(name,folders,formal_fits):
    files={f.relative_to(C).as_posix():H(f) for folder in folders for f in (C/folder).rglob("*") if f.is_file()}
    write(C/name,dict(utc=now(),formal_fits=formal_fits,files=files))


def verify_receipt(name):
    r=J(C/name)
    for n,s in r["files"].items():
        assert H(C/n)==s,n
    return r


def lagged(f,b):
    clocks=f.hour_start.to_numpy(dtype="U19")
    idx=np.flatnonzero(np.array([b["validation_end_exclusive"]<=x<b["test_end_exclusive"] and x[11:13]=="00" for x in clocks]))
    history=np.lib.stride_tricks.sliding_window_view(f.input_energy_kWh.to_numpy(),168)
    idx=idx[np.isfinite(history[idx-168]).all(1)]
    assert np.all(clocks[idx-1] < clocks[idx])
    return dict(x=history[idx-168],phase=prep.build_phase_features(f)[idx],clocks=clocks[idx])


def baseline(h,d):
    from types import SimpleNamespace
    out=C/"fits"/h/"baseline"
    s=J(out/"selection.json")["selected"]
    if "seasonal" in s:
        off=s["seasonal"]
        return d["x"][:,168-off:192-off].copy()
    scale=SimpleNamespace(**J(out/"scale.json")["refit"])
    with np.load(out/"refit.npz",allow_pickle=False) as z:
        pred=inverse(scale_design(d,s["variant"],s["annual"],scale)@z["coef"].T+z["intercept"],s["target"],scale)
    return np.maximum(pred,0) if s["clip"] else pred


def predict_one(h,s,final,forecasts,b,model):
    x,v=vector(final),vector(forecasts)
    y=final["y"]
    member=model.apply(x)
    queries=model.apply(v)
    med,conditional=medians(y,member,queries)
    strong=np.maximum(b.sum(1),0)
    res={"G1":forecast(model,v),"ConditionalMedian":med}
    res["Euclidean_StrongTotal"]=np.asarray([euclidean(a,t) for a,t in zip(med,strong)])
    res["Euclidean_ConditionalTotal"]=np.asarray([euclidean(a,t) for a,t in zip(med,conditional)])
    robust=[]
    robust_conditional=[]
    for i,(active,w) in enumerate(grouped_weights(member,queries)):
        m=optimize(y[active],w,strong[i])
        c=optimize(y[active],w,conditional[i])
        verify_solution(y[active],w,m,strong[i])
        verify_solution(y[active],w,c,conditional[i])
        robust.append(m)
        robust_conditional.append(c)
    res["MAE_StrongTotal"]=np.asarray(robust)
    res["MAE_ConditionalTotal"]=np.asarray(robust_conditional)
    return res


def prediction(p):
    verify_receipt("training_commit.json")
    cut={h:(pd.Timestamp(r["bounds"]["test_end_exclusive"])-pd.Timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%S") for h,r in p["plan"].items()}
    append("exposure.jsonl",event="RESERVED_LAG_HISTORY_ACCESS_STARTED",datasets=p["households"],
        cutoff=cut,evaluation_targets_materialized=False,policy="already-observed lagged values only; final-day labels not loaded")
    frames=scan(p,cut)
    for h,f in frames.items():
        r=p["plan"][h]
        raw=lagged(f,r["bounds"])
        # The final forecast origin is one hour past the truncated frame. Append
        # a blank day providing only the source clock, then derive its causal input.
        final_origin=pd.Timestamp(cut[h])
        if final_origin.strftime("%Y-%m-%dT%H:%M:%S") not in raw["clocks"]:
            extension=pd.DataFrame(dict(hour_start=pd.date_range(final_origin,periods=24,freq="h").strftime("%Y-%m-%dT%H:%M:%S"),
                input_energy_kWh=np.nan))
            extension=extension[extension.hour_start>f.hour_start.iloc[-1]]
            raw=lagged(pd.concat([f,extension],ignore_index=True),r["bounds"])
        out=C/"predictions"/h
        out.mkdir(parents=True)
        baseline_forecast=baseline(h,raw)
        np.savez(out/"inputs.npz",**raw)
        np.save(out/"reference.npy",baseline_forecast)
        with np.load(C/"fits"/h/"rows.npz",allow_pickle=False) as arrays:
            final=dict(arrays)
        for s in p["seeds"]:
            model=joblib.load(C/"fits"/h/str(s)/"attempt_01/checkpoint.joblib")
            z=predict_one(h,s,final,raw,baseline_forecast,model)
            np.savez(out/f"s{s}.npz",**z)
    receipt("prediction_commit.json",["predictions"],model_fits_count(p))


def reproduction(p):
    verify_receipt("training_commit.json")
    verify_receipt("prediction_commit.json")
    for h in p["households"]:
        out=C/"reproductions"/h
        with np.load(C/"fits"/h/"rows.npz",allow_pickle=False) as z:
            final=dict(z)
        with np.load(C/"predictions"/h/"inputs.npz",allow_pickle=False) as z:
            raw=dict(z)
        model,seconds=fit(p["seeds"][0],vector(final),np.log1p(final["y"]),out/"attempt_01")
        append("experiments.jsonl",experiment_id=f"reproduction_{h}_17",status="completed",formal_fits=1,seconds=seconds)
        b=baseline(h,raw)
        np.testing.assert_array_equal(b,np.load(C/"predictions"/h/"reference.npy",allow_pickle=False))
        a=predict_one(h,p["seeds"][0],final,raw,b,model)
        with np.load(C/"predictions"/h/"s17.npz",allow_pickle=False) as z:
            for arm,pr in a.items():
                np.testing.assert_array_equal(pr,z[arm])
    receipt("reproduction_commit.json",["reproductions"],2)


def probe_archive(p):
    file=ROOT/p["source_archive"]
    with subprocess.Popen(["unzip","-p",str(file),"CC_LCL-FullData.csv"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as q:
        try:
            header=q.stdout.readline().decode("utf-8-sig")
            assert len(next(csv.reader([header])))==4
        finally:
            q.stdout.close()
            if q.poll() is None:
                q.kill()


def engineering(p):
    from allocate import engineering as lp_qa
    lp_qa()
    probe_archive(p)
    x=np.arange(168,dtype=float)[None,:]
    np.testing.assert_array_equal(weekly_profile(x)[0],np.arange(72,96))
    out=C/"stages/engineering"
    write(out/"confirmation_assessment.json",dict(status="accepted",source_hash=H(ROOT/p["source_archive"]),
        lp_checks=25,checks=["lag-only profile indexing","preflight input hashes","convex allocation feasibility and optimum"]))


def main():
    assert os.getenv("SLURM_JOB_ID")
    mode=sys.argv[1]
    p=config(check_inputs=True)
    {"engineering":engineering,"pilot":lambda p:train(p,True),"train":train,"predict":prediction,"reproduce":reproduction}[mode](p)


if __name__=="__main__":
    main()
