"""Build Action4 observations and candidate indices; no model or learned scaler."""
import os,sys,json,time,hashlib,datetime,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
for k,v in {"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","MKL_NUM_THREADS":"2"}.items():os.environ[k]=v
import numpy as np
import pandas as pd
from topic7_energy.preprocessing import aggregate_primary_minutes,bounded_causal_ffill,classify_windows,extract_supervised
try:import resource
except ImportError:resource=None
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def plain(v):
    if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    if isinstance(v,np.generic):return plain(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v
def write(path,value):path.write_text(json.dumps(plain(value),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def main():
    if os.name!="posix":raise RuntimeError("This historical CLI requires POSIX")
    config=ROOT/"configs/action4_preprocessing_v1.json";c=json.loads(config.read_text());source=ROOT/c["source_manifest"]
    if sha(source)!=c["source_manifest_sha256"]:raise RuntimeError("Raw intake snapshot changed")
    raw_manifest=json.loads(source.read_text())
    if raw_manifest["acceptance"]["status"]!="passed_raw_intake_with_documented_quality_flags":raise RuntimeError("Raw intake not accepted")
    out=ROOT/c["processed_dir"];man=ROOT/c["manifest_dir"];report=ROOT/c["report_dir"]
    if out.exists() or man.exists() or (report/"build_result.json").exists():raise RuntimeError("Existing preprocessing outputs; inspect before retry")
    for p in [out,man]:p.mkdir()
    report.mkdir(exist_ok=True)
    started=time.perf_counter()
    try:
        for item in raw_manifest["originals"]:
            if sha(ROOT/item["path"])!=item["sha256"]:raise RuntimeError("Raw original hash mismatch")
        raw_path=ROOT/next(x["path"] for x in raw_manifest["originals"] if x["role"]=="exact_unmodified_original_member")
        expected=json.loads((ROOT/"configs/action3_data_source.json").read_text())["expected_columns"]
        if list(pd.read_csv(raw_path,sep=";",nrows=0).columns)!=expected:raise RuntimeError("Source header mismatch")
        raw=pd.read_csv(raw_path,sep=";",usecols=["Date","Time","Global_active_power"],dtype=str,encoding="utf-8",encoding_errors="strict",na_filter=False,keep_default_na=False,skip_blank_lines=False,on_bad_lines="error")
        h=aggregate_primary_minutes(raw);del raw
        reference=pd.read_csv(ROOT/"reports/action3_data_acceptance_20261114/hourly_quality_diagnostic.csv",float_precision="round_trip")
        ref_index=pd.DatetimeIndex(pd.to_datetime(reference["hour_start"],format="%Y-%m-%d %H:%M:%S"))
        obs=h["observed_mask"].to_numpy(dtype=bool);energy=h["energy_kWh"].to_numpy(dtype=np.float64)
        if not h.index.equals(ref_index) or not np.array_equal(obs,reference["primary_hour_valid"].to_numpy(dtype=bool)) or not np.allclose(energy,reference["observed_energy_kWh_if_complete"].to_numpy(dtype=float),rtol=0,atol=1e-10,equal_nan=True):raise RuntimeError("Action3 hourly reference mismatch")
        if len(h)!=34589 or int(obs.sum())!=34085:raise RuntimeError("Observed hour conservation mismatch")
        h.to_csv(out/"hourly_observations.csv",date_format="%Y-%m-%dT%H:%M:%S")
        np.savez_compressed(out/"hourly_series.npz",hour_start_iso=h.index.strftime("%Y-%m-%dT%H:%M:%S").to_numpy(dtype="U19"),energy_kWh=energy,observed_mask=obs)
        days=pd.date_range(h.index.min().normalize(),h.index.max().normalize(),freq="D")
        summaries=[];daily_rows=[];primary_hourly=None;primary_daily=None
        for policy in c["diagnostic_input_policies"]:
            values,imputed=bounded_causal_ffill(energy,obs,policy["max_forward_fill_hours"])
            hourly=classify_windows(h.index,values,obs,h.index,c["lookback_hours"],c["horizon_hours"])
            daily=classify_windows(h.index,values,obs,days,c["lookback_hours"],c["horizon_hours"])
            summary={"policy_id":policy["id"],"role":policy["role"],"max_forward_fill_hours":policy["max_forward_fill_hours"],"imputed_input_series_hours":int(imputed.sum()),"daily_candidate_origins":len(daily),"daily_input_eligible":int(daily["input_eligible"].sum()),"daily_target_observable":int(daily["target_observable"].sum()),"daily_supervised_eligible":int(daily["evaluation_eligible"].sum()),"hourly_candidate_origins_in_span":len(hourly),"hourly_input_eligible":int(hourly["input_eligible"].sum()),"hourly_target_observable":int(hourly["target_observable"].sum()),"hourly_supervised_eligible":int(hourly["evaluation_eligible"].sum()),"coverage_is_not_predictive_quality":True}
            for reason in ["history_boundary","target_boundary","input_missing","target_missing"]:
                summary["daily_excluded_"+reason]=int(daily["primary_exclusion_reason"].eq(reason).sum())
            summaries.append(summary);daily["policy_id"]=policy["id"];daily["role"]=policy["role"];daily_rows.append(daily)
            if policy["role"]=="selected_primary":
                if policy["max_forward_fill_hours"]!=0:raise RuntimeError("Primary must remain strict without imputation")
                primary_hourly=hourly;primary_daily=daily
        pd.DataFrame(summaries).to_csv(report/"input_policy_coverage_diagnostic.csv",index=False)
        pd.concat(daily_rows,ignore_index=True).to_csv(report/"daily_policy_diagnostic.csv",index=False)
        if primary_hourly is None or primary_daily is None:raise RuntimeError("No declared primary")
        if len(primary_daily)!=1442 or int(primary_daily["target_observable"].sum())!=1358 or int(primary_daily["evaluation_eligible"].sum())!=909:raise RuntimeError("Action3 daily strict diagnostic changed")
        primary_hourly.to_csv(report/"hourly_strict_origin_diagnostic.csv",index=False)
        index_cols=["origin_source_clock","origin_pos","x_start_idx","x_stop_idx","y_start_idx","y_stop_idx"]
        selected_h=primary_hourly.loc[primary_hourly["evaluation_eligible"],index_cols]
        selected_d=primary_daily.loc[primary_daily["evaluation_eligible"],index_cols]
        selected_h.to_csv(out/"eligible_hourly_windows_strict.csv",index=False);selected_d.to_csv(out/"eligible_daily_windows_strict.csv",index=False)
        np.savez_compressed(out/"eligible_origin_indices.npz",hourly_origin_pos=selected_h["origin_pos"].to_numpy(dtype=np.int64),daily_origin_pos=selected_d["origin_pos"].to_numpy(dtype=np.int64))
        checks=[]
        for i in sorted({0,len(selected_d)//2,len(selected_d)-1}):
            origin=pd.Timestamp(selected_d.iloc[i]["origin_source_clock"]);x,y=extract_supervised(h.index,energy,obs,energy,origin,c["lookback_hours"],c["horizon_hours"])
            checks.append({"origin_source_clock":origin.isoformat(),"x_shape":list(x.shape),"y_shape":list(y.shape),"finite":bool(np.isfinite(x).all() and np.isfinite(y).all()),"one_measurement_channel":x.shape[1]==1,"no_training_performed":True})
        write(report/"window_shape_checks.json",checks)
        code_paths=["src/topic7_energy/__init__.py","src/topic7_energy/preprocessing.py","scripts/build_action4_preprocessing_20261114.py","tests/test_action4_preprocessing.py","configs/action4_preprocessing_v1.json"]
        version={"files":[{"path":p,"sha256":sha(ROOT/p)} for p in code_paths],"git_commit":None}
        write(report/"code_manifest.json",version)
        result={"status":"built_pending_independent_verification","protocol_id":c["protocol_id"],"primary_input_policy":c["primary_input_policy"],"source_manifest":c["source_manifest"],"source_manifest_sha256":sha(source),"originals_preserved":True,"rows_hourly":len(h),"observed_hours":int(obs.sum()),"invalid_hours_preserved":int((~obs).sum()),"daily_primary_candidates":len(primary_daily),"daily_primary_input_eligible":int(primary_daily["input_eligible"].sum()),"daily_primary_target_observable":int(primary_daily["target_observable"].sum()),"daily_primary_supervised_eligible":len(selected_d),"hourly_primary_supervised_candidates":len(selected_h),"training_stride_or_dates_selected":False,"coverage_diagnostics":summaries,"time_convention":c["hour_bin"],"preprocessing_protocol_frozen":True,"research_protocol_frozen":False,"scaler_fitted":False,"model_training_inference_or_predictive_scoring":False,"main_input_imputation_performed":False,"diagnostic_imputation_only":True,"max_rss_kib_linux":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None,"wall_seconds":round(time.perf_counter()-started,6),"completed_at_utc":datetime.datetime.now(datetime.timezone.utc).isoformat()}
        write(report/"build_result.json",result)
        draft={"schema_version":"1.0","dataset_version":"uci235_hourly_strict_v1_20261114","source_snapshot":"uci235_20261114","source_manifest":c["source_manifest"],"source_manifest_sha256":sha(source),"protocol_file":"configs/action4_preprocessing_v1.json","protocol_sha256":sha(config),"protocol_id":c["protocol_id"],"acceptance":{"status":"pending_independent_verification","preprocessing_ready":False,"forecast_training_ready":False},"primary_input_policy":"strict_observed_no_imputation","target_policy":c["target_policy"],"hourly_rows":len(h),"observed_hours":int(obs.sum()),"hourly_candidate_indices":len(selected_h),"daily_candidate_indices":len(selected_d),"indices_are_not_train_validation_test_assignments":True,"training_stride_frozen":False,"time_convention":c["hour_bin"],"model_feature_columns":["energy_kWh"],"mask_is_model_feature":False,"preprocessing_protocol_frozen":True,"split_frozen":False,"research_protocol_frozen":False,"scaler_fitted":False,"target_imputation":False,"model_training_or_evaluation_started":False,"processed_files":[{"path":str(p.relative_to(ROOT)),"sha256":sha(p),"bytes":p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file()],"code_manifest":str((report/"code_manifest.json").relative_to(ROOT))}
        write(man/"preprocessing_manifest.draft.json",draft)
        for item in raw_manifest["originals"]:
            if sha(ROOT/item["path"])!=item["sha256"]:raise RuntimeError("Raw originals changed")
        print(json.dumps({"event":"action4_build_finished","status":result["status"],"result":plain(result)},ensure_ascii=True))
    except Exception:
        (report/"build_failure.log").write_text(traceback.format_exc(),encoding="utf-8");raise
if __name__=="__main__":main()
