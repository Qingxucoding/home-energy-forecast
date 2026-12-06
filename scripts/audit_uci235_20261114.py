"""UCI235 raw quality audit. Diagnostics only: no imputation, split or model."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for k,v in {"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","MKL_NUM_THREADS":"2"}.items():os.environ[k]=v
import sys,json,time,hashlib,datetime,traceback
if os.name == 'posix':
    import resource
import numpy as np
import pandas as pd
MISSING={"","?"}
def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    if isinstance(x,np.generic):return plain(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    if isinstance(x,(pd.Timestamp,datetime.datetime)):return x.isoformat()
    return x
def write_json(path,obj):path.write_text(json.dumps(plain(obj),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def read_raw(path,expected):
    frame=pd.read_csv(path,sep=";",dtype=str,encoding="utf-8",encoding_errors="strict",keep_default_na=False,na_filter=False,skip_blank_lines=False,on_bad_lines="error")
    if list(frame.columns)!=list(expected):raise ValueError("Unexpected original schema")
    return frame
def parse_times(frame):
    return pd.DatetimeIndex(pd.to_datetime(frame["Date"]+" "+frame["Time"],format="%d/%m/%Y %H:%M:%S",errors="coerce"))
def numeric_quality(frame,columns):
    numeric={};records=[]
    for name in columns:
        raw=frame[name];s=raw.str.strip();missing=s.isin(MISSING)
        n=pd.to_numeric(s.mask(missing),errors="coerce").astype("float64")
        bad=(~missing)&n.isna();infinite=np.isinf(n.to_numpy())
        finite=n[np.isfinite(n)]
        records.append({"column":name,"question_marks":int(s.eq("?").sum()),"empty_after_strip":int(s.eq("").sum()),"empty_exact":int(raw.eq("").sum()),"recognized_missing":int(missing.sum()),"unexpected_non_numeric":int(bad.sum()),"infinite_values":int(infinite.sum()),"finite_values":int(np.isfinite(n).sum()),"zero_values":int(n.eq(0).sum()),"negative_values":int(n.lt(0).sum()),"finite_min":float(finite.min()) if len(finite) else None,"finite_max":float(finite.max()) if len(finite) else None})
        numeric[name]=n
    return pd.DataFrame(numeric),records
def hourly_audit(times,power):
    if times.isna().any():raise ValueError("Invalid timestamps must be resolved before hourly audit")
    values=np.asarray(power,dtype=float);finite=np.isfinite(values)
    f=pd.DataFrame({"timestamp":times,"power":np.where(finite,values,np.nan),"finite":finite,"aligned":(times.second==0)&(times.microsecond==0),"hour":times.floor("h")})
    g=f.groupby("hour",sort=True)
    index=pd.date_range(times.min().floor("h"),times.max().floor("h"),freq="h",name="hour_start")
    h=pd.DataFrame(index=index)
    h["minute_rows"]=g.size().reindex(index,fill_value=0).astype(int)
    h["unique_minute_timestamps"]=g["timestamp"].nunique().reindex(index,fill_value=0).astype(int)
    h["valid_primary_minutes"]=g["finite"].sum().reindex(index,fill_value=0).astype(int)
    aligned=g["aligned"].all().reindex(index,fill_value=False)
    h["complete_minute_grid"]=(h["minute_rows"]==60)&(h["unique_minute_timestamps"]==60)&aligned
    h["primary_hour_valid"]=h["complete_minute_grid"]&(h["valid_primary_minutes"]==60)
    h["observed_energy_kWh_if_complete"]=(g["power"].sum(min_count=1).reindex(index)/60).where(h["primary_hour_valid"])
    return h
def missing_runs(mask,times):
    mask=np.asarray(mask,dtype=bool);edges=np.diff(np.r_[False,mask,False].astype(np.int8))
    starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
    return [{"start_row":int(a),"end_row_inclusive":int(b-1),"missing_rows":int(b-a),"start_timestamp":times[a].isoformat(),"end_timestamp":times[b-1].isoformat(),"elapsed_source_clock_minutes_inclusive":float((times[b-1]-times[a])/pd.Timedelta(minutes=1)+1)} for a,b in zip(starts,ends)]
def daily_window_audit(hourly,lookback=168,horizon=24):
    records=[]
    for origin in pd.date_range(hourly.index.min().normalize(),hourly.index.max().normalize(),freq="D"):
        hi=hourly.reindex(pd.date_range(origin-pd.Timedelta(hours=lookback),periods=lookback,freq="h"))
        fy=hourly.reindex(pd.date_range(origin,periods=horizon,freq="h"))
        hist_covered=int(hi["minute_rows"].notna().sum());future_covered=int(fy["minute_rows"].notna().sum())
        hist_valid=int(hi["primary_hour_valid"].eq(True).sum());future_valid=int(fy["primary_hour_valid"].eq(True).sum())
        records.append({"origin_source_clock":origin.isoformat(),"history_calendar_hours_in_span":hist_covered,"future_calendar_hours_in_span":future_covered,"history_complete_primary_hours":hist_valid,"future_complete_primary_hours":future_valid,"history_boundary":hist_covered<lookback,"future_boundary":future_covered<horizon,"complete_history_168":hist_valid==lookback,"complete_future_24":future_valid==horizon,"strict_no_imputation_eligible":hist_valid==lookback and future_valid==horizon})
    return pd.DataFrame(records)
def main():
    if os.name!="posix":raise RuntimeError("This historical CLI requires POSIX")
    c=json.loads((ROOT/"configs/action3_data_source.json").read_text());man=ROOT/"data/manifests"/c["intake_id"];report=ROOT/"reports/action3_data_acceptance_20261114"
    acquisition=json.loads((report/"acquisition_result.json").read_text())
    if acquisition["status"]!="passed":raise RuntimeError("Official acquisition not complete")
    if (report/"data_quality_audit.json").exists():raise RuntimeError("Audit output exists; inspect before retry")
    started=time.perf_counter()
    try:
        for item in acquisition["originals"]:
            if sha(ROOT/item["path"])!=item["sha256"]:raise RuntimeError("Original bytes changed before audit")
        raw_path=ROOT/next(x["path"] for x in acquisition["originals"] if x["role"]=="exact_unmodified_original_member")
        raw=read_raw(raw_path,c["expected_columns"]);times=parse_times(raw);bad_time=int(times.isna().sum())
        if bad_time:
            raw.loc[times.isna(),["Date","Time"]].to_csv(report/"invalid_timestamps.csv",index_label="row_index")
            raise RuntimeError("Invalid timestamps present; no silent row removal")
        numeric,columns=numeric_quality(raw,c["expected_columns"][2:])
        pd.DataFrame(columns).to_csv(report/"missing_and_value_checks.csv",index=False)
        primary=numeric["Global_active_power"].to_numpy();missing=~np.isfinite(primary);any_missing=~np.isfinite(numeric.to_numpy()).all(axis=1)
        duplicates=int(times.duplicated().sum());diff=np.diff(times.asi8);backward=int(np.count_nonzero(diff<0));nonminute=int(np.count_nonzero(diff!=60_000_000_000));aligned=int(np.count_nonzero((times.second!=0)|(times.microsecond!=0)))
        expected_grid=int((times.max()-times.min())/pd.Timedelta(minutes=1))+1
        unique_count=int(times.nunique());timestamp_missing=max(0,expected_grid-unique_count)
        h=hourly_audit(times,primary);h.to_csv(report/"hourly_quality_diagnostic.csv",date_format="%Y-%m-%d %H:%M:%S")
        runs=missing_runs(missing,times)
        pd.DataFrame(runs,columns=["start_row","end_row_inclusive","missing_rows","start_timestamp","end_timestamp","elapsed_source_clock_minutes_inclusive"]).to_csv(report/"primary_missing_runs.csv",index=False)
        windows=daily_window_audit(h);windows.to_csv(report/"daily_origin_quality_diagnostic.csv",index=False)
        month=pd.DataFrame({"source_month":times.to_period("M").astype(str),"primary_missing":missing,"any_measurement_missing":any_missing})
        monthly=month.groupby("source_month").agg(minute_rows=("primary_missing","size"),primary_missing_minutes=("primary_missing","sum"),any_measurement_missing_minutes=("any_measurement_missing","sum"))
        hourly_month=h.groupby(h.index.to_period("M").astype(str)).agg(calendar_hours=("primary_hour_valid","size"),complete_primary_hours=("primary_hour_valid","sum"))
        monthly=monthly.join(hourly_month);monthly.to_csv(report/"monthly_quality_counts.csv")
        metadata=json.loads((man/"official_metadata.json").read_text())["data"]
        claims={"instances":metadata.get("num_instances"),"features":metadata.get("num_features"),"top_missing_flag":metadata.get("has_missing_values"),"variable_missing_flags":{v["name"]:v.get("missing_values") for v in metadata.get("variables",[])}}
        primary_runs_sorted=sorted(runs,key=lambda r:r["missing_rows"],reverse=True)
        sample_hours=[h.index[i] for i in np.linspace(0,len(h)-1,10,dtype=int) if bool(h.iloc[i]["primary_hour_valid"])]
        if len(sample_hours)<10:
            valid=h.index[h["primary_hour_valid"]];sample_hours=[valid[i] for i in np.linspace(0,len(valid)-1,min(10,len(valid)),dtype=int)]
        samples=[{"hour_start":t.isoformat(),"observed_energy_kWh_if_complete":float(h.loc[t,"observed_energy_kWh_if_complete"])} for t in sample_hours]
        unexpected=sum(x["unexpected_non_numeric"]+x["infinite_values"] for x in columns)
        checks={"schema_matches":True,"row_count_matches_official_metadata":len(raw)==metadata["num_instances"],"timestamp_parse_failures_zero":bad_time==0,"duplicate_timestamps_zero":duplicates==0,"backward_timestamp_steps_zero":backward==0,"source_grid_missing_timestamps_zero":timestamp_missing==0,"off_minute_timestamps_zero":aligned==0,"unexpected_numeric_tokens_zero":unexpected==0,"zip_crc_verified":acquisition["zip_crc_passed"],"license_official_page_verified":acquisition["license_verified_from_official_page"]}
        summary={"status":"audited_pending_independent_crosscheck","intake_id":c["intake_id"],"observed_at_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"rows":len(raw),"columns":list(raw.columns),"measurement_columns":c["expected_columns"][2:],"timestamp_min":times.min().isoformat(),"timestamp_max":times.max().isoformat(),"timestamp_format_used":c["timestamp_format"],"timezone_assigned":False,"source_minute_interval_start_or_end_convention_verified":False,"invalid_timestamps":bad_time,"duplicate_timestamps":duplicates,"duplicate_full_rows":int(raw.duplicated().sum()),"backward_timestamp_steps":backward,"non_one_minute_adjacent_steps":nonminute,"off_minute_timestamps":aligned,"expected_minute_positions_in_observed_span":expected_grid,"missing_timestamps_in_observed_span":timestamp_missing,"primary_missing_minutes":int(missing.sum()),"rows_any_measurement_missing":int(any_missing.sum()),"rows_any_measurement_missing_percent":float(any_missing.mean()*100),"per_column":columns,"primary_missing_runs_count":len(runs),"longest_primary_missing_run":primary_runs_sorted[0] if runs else None,"longest_primary_missing_runs_top10":primary_runs_sorted[:10],"calendar_hours_in_observed_span":len(h),"complete_minute_grid_hours":int(h["complete_minute_grid"].sum()),"complete_primary_hours":int(h["primary_hour_valid"].sum()),"incomplete_primary_hours":int((~h["primary_hour_valid"]).sum()),"boundary_hour_rows":[{"hour_start":h.index[0].isoformat(),"minute_rows":int(h.iloc[0]["minute_rows"])},{"hour_start":h.index[-1].isoformat(),"minute_rows":int(h.iloc[-1]["minute_rows"])}],"candidate_daily_origins":len(windows),"origins_with_complete_future_24":int(windows["complete_future_24"].sum()),"strict_168_history_plus_24_future_origins":int(windows["strict_no_imputation_eligible"].sum()),"daily_diagnostic_is_not_final_split_or_missing_policy":True,"metadata_claims":claims,"metadata_missing_flag_conflicts_with_observations":bool(any_missing.any()) and str(claims["top_missing_flag"]).lower()=="no","hard_checks":checks,"all_hard_checks_passed":all(checks.values()),"independent_hour_samples":samples,"memory_max_rss_kib_linux":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"wall_seconds":round(time.perf_counter()-started,6),"model_training_inference_or_scoring_performed":False,"randomness_used":False,"split_frozen":False,"imputation_performed":False,"audit_script_sha256":sha(Path(__file__)),"source_config_sha256":sha(ROOT/"configs/action3_data_source.json")}
        write_json(report/"data_quality_audit.json",summary)
        draft={"schema_version":"1.0","dataset_id":235,"snapshot_id":c["intake_id"],"dataset_name":c["dataset_name"],"publisher_version":None,"publisher_metadata_last_updated":metadata.get("last_updated"),"doi":c["doi"],"creators":metadata.get("creators"),"license":{"id":c["license_id"],"url":c["license_url"],"official_page_evidence":str((man/"official_page_evidence.json").relative_to(ROOT)),"attribution":str((man/"ATTRIBUTION.md").relative_to(ROOT))},"source":{"publisher_page":c["publisher_page"],"metadata_api":c["metadata_api"],"archive_url":c["archive_url"]},"originals":acquisition["originals"],"format":{"delimiter":";","encoding_used":"utf-8 strict","source_declared_encoding_verified":False,"date_time_format":c["timestamp_format"],"timezone_assigned":False,"source_clock_preserved":True,"minute_average_interval_label_convention_verified":False},"primary_measurement":{"column":"Global_active_power","unit":"minute_averaged_kW"},"submetering_unit":"Wh_as_officially_documented","project_target":{"derived":True,"unit":"kWh","definition":"sum of 60 valid minute average kW values divided by 60 within source-clock hour labels","incomplete_hour_not_gold":True},"acceptance":{"status":"pending_independent_crosscheck","raw_file_integrity_verified":True,"quality_hard_checks_passed":all(checks.values()),"training_readiness":False},"quality_report":str((report/"data_quality_audit.json").relative_to(ROOT)),"derived_hourly_diagnostic":str((report/"hourly_quality_diagnostic.csv").relative_to(ROOT)),"split":{"frozen":False,"train_dates":None,"validation_dates":None,"test_dates":None},"missingness_policy_frozen":False,"model_training_or_evaluation_started":False}
        write_json(man/"dataset_manifest.draft.json",draft)
        for item in acquisition["originals"]:
            if sha(ROOT/item["path"])!=item["sha256"]:raise RuntimeError("Original bytes changed during audit")
        print(json.dumps({"event":"audit_finished","status":summary["status"],"summary":plain(summary)},ensure_ascii=True))
    except Exception as e:
        write_json(report/"data_quality_failure.json",{"status":"failed","error":type(e).__name__+": "+str(e),"wall_seconds":time.perf_counter()-started})
        (report/"data_quality_failure.log").write_text(traceback.format_exc(),encoding="utf-8");raise
if __name__=="__main__":main()
