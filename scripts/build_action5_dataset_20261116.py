"""Build versioned Action5 inputs and indices. No fitted scaler or forecast."""
import os,sys,json,time,hashlib,datetime,traceback,resource
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from topic7_energy.action5_dataset import prepare_series,candidate_table,supervised_at_position

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+chr(10),encoding='utf-8')

def main():
    if os.name!='posix':
        raise RuntimeError('Run only in verified topic7 cloud workspace')
    protocol=ROOT/'configs/action5_protocol_v1.0_20261116.json';c=json.loads(protocol.read_text())
    if not c['full_research_protocol_frozen'] or c['user_choices'][-2:]!=['5A','6A']:
        raise RuntimeError('Research rules are not frozen')
    dp=c['data_processing'];out=ROOT/dp['processed_dir'];man=ROOT/dp['manifest_dir'];report=ROOT/dp['report_dir']
    if out.exists() or man.exists() or (report/'build_result.json').exists():
        raise RuntimeError('Existing outputs; inspect before any retry')
    for rel,digest in dp['source_files_sha256'].items():
        if sha(ROOT/rel)!=digest:raise RuntimeError('Accepted source drift: '+rel)
    source_manifest=json.loads((ROOT/dp['source_manifest']).read_text())
    if not source_manifest['acceptance']['preprocessing_ready']:
        raise RuntimeError('Prior hourly observations not accepted')
    out.mkdir();man.mkdir();report.mkdir(exist_ok=True)
    started=time.perf_counter()
    write(report/'build_state.json',{'status':'started','model_training':False})
    try:
        old=ROOT/dp['source_processed_dir']
        h=pd.read_csv(old/'hourly_observations.csv',float_precision='round_trip')
        if h['observed_mask'].dtype.kind!='b':raise RuntimeError('Source mask is not boolean')
        idx=pd.DatetimeIndex(pd.to_datetime(h['hour_start_source_clock'],format='%Y-%m-%dT%H:%M:%S'))
        s=prepare_series(idx,h['energy_kWh'].to_numpy(dtype=np.float64),h['observed_mask'].to_numpy())
        with np.load(old/'hourly_series.npz',allow_pickle=False) as a:
            if not np.array_equal(a['energy_kWh'],s.observed_energy,equal_nan=True) or not np.array_equal(a['observed_mask'],s.observed_mask):
                raise RuntimeError('Prior accepted NPZ disagrees with CSV')
            if not np.array_equal(a['hour_start_iso'],idx.strftime('%Y-%m-%dT%H:%M:%S').to_numpy(dtype='U19')):
                raise RuntimeError('Prior accepted timestamp mismatch')
        if len(idx)!=34589 or int(s.observed_mask.sum())!=34085 or int(s.imputed_mask.sum())!=69:
            raise RuntimeError('Previously accepted quality conservation changed')
        h['input_energy_kWh']=s.input_energy;h['input_imputed_mask']=s.imputed_mask
        h['input_source_pos']=s.source_pos;h['input_source_age_hours']=s.source_age
        labels=idx.strftime('%Y-%m-%dT%H:%M:%S').to_numpy(dtype='U19')
        h['input_source_hour_label']=[labels[p] if p>=0 else '' for p in s.source_pos]
        h.to_csv(out/'hourly_inputs.csv',index=False,float_format='%.17g')
        np.savez_compressed(out/'hourly_inputs.npz',hour_start_iso=labels,observed_energy_kWh=s.observed_energy,observed_mask=s.observed_mask,input_energy_kWh=s.input_energy,input_imputed_mask=s.imputed_mask,input_source_pos=s.source_pos,input_source_age_hours=s.source_age)
        daily=candidate_table(s,pd.date_range(idx.min().normalize(),idx.max().normalize(),freq='D'),c['split'])
        hourly=candidate_table(s,idx,c['split'])
        daily.to_csv(report/'daily_candidate_diagnostic.csv',index=False)
        hourly.to_csv(report/'hourly_candidate_diagnostic.csv',index=False)
        if len(daily)!=1442 or int(daily.input_eligible.sum())!=1335 or int(daily.evaluation_eligible.sum())!=1269:
            raise RuntimeError('Existing causal1h coverage diagnostic changed')
        def choose(table,part):
            return table.loc[table.evaluation_eligible & table.target_within_partition & table.partition.eq(part)].copy()
        selected={'train_hourly':choose(hourly,'train'),'train_daily_diagnostic':choose(daily,'train'),'validation_daily':choose(daily,'validation'),'test_daily_SEALED':choose(daily,'test'),'refit_pre2010_hourly':hourly.loc[hourly.evaluation_eligible & hourly.target_within_refit_pre2010].copy()}
        expected={'train_daily_diagnostic':668,'validation_daily':325,'test_daily_SEALED':276}
        for k,v in expected.items():
            if len(selected[k])!=v:raise RuntimeError('Predeclared daily group count changed: '+k)
        counts={k:len(v) for k,v in selected.items()}
        context_counts={}
        for role,table in selected.items():
            if table.empty or not table.origin_pos.is_unique or not table.origin_pos.is_monotonic_increasing:
                raise RuntimeError('Selected index is empty, duplicated or unordered')
            table.to_csv(out/(role+'_windows.csv'),index=False)
            context_counts[role]=int(table.uses_pre_window_fill_context.sum())
        np.savez_compressed(out/'split_origin_positions.npz',**{k:v.origin_pos.to_numpy(dtype=np.int64) for k,v in selected.items()})
        seal={'state':'logical_seal_for_model_selection','test_index':'test_daily_SEALED_windows.csv','test_index_sha256':sha(out/'test_daily_SEALED_windows.csv'),'test_origins':counts['test_daily_SEALED'],'allowed_now':'structural_quality_verification_only','test_model_predictions_or_metrics_computed':False,'requires_frozen_validation_selection_manifest_before_model_test':True,'not_os_access_control':True}
        write(out/'TEST_SEAL.json',seal)
        coverage={}
        for part in ('train','validation','test'):
            d=daily.loc[daily.partition.eq(part)]
            eligible=d.evaluation_eligible & d.target_within_partition
            coverage[part]={'calendar_origins':len(d),'input_eligible':int(d.input_eligible.sum()),'target_observable':int(d.target_observable.sum()),'scorable_origins':int(eligible.sum()),'complete_history_scorable':int((eligible & d.original_history_complete).sum()),'imputed_history_scorable':int((eligible & ~d.original_history_complete).sum())}
        write(report/'coverage_by_partition.json',coverage)
        shapes=[]
        for role in ('train_hourly','validation_daily','test_daily_SEALED','refit_pre2010_hourly'):
            positions=selected[role].origin_pos.to_numpy()
            for p in sorted({int(positions[0]),int(positions[len(positions)//2]),int(positions[-1])}):
                x,y,b=supervised_at_position(s,p)
                shapes.append({'role':role,'origin_pos':p,'x_shape':list(x.shape),'target_shape':list(y.shape),'weekly_reference_shape':list(b.shape),'finite':bool(np.isfinite(x).all() and np.isfinite(y).all()),'weekly_reference_first_24':bool(np.array_equal(b,x[:24,0]))})
        write(report/'window_shape_checks.json',shapes)
        code_paths=['src/topic7_energy/preprocessing.py','src/topic7_energy/action5_dataset.py','tests/test_action5_dataset.py','scripts/build_action5_dataset_20261116.py','scripts/verify_action5_dataset_20261116.py','scripts/finalize_action5_data_20261116.py','configs/action5_protocol_v1.0_20261116.json']
        write(report/'code_manifest.json',{'files':[{'path':p,'sha256':sha(ROOT/p)} for p in code_paths],'git_commit':None,'scope':'actual_preprocessing_code_not_forecast_training_implementation'})
        for rel,digest in dp['source_files_sha256'].items():
            if sha(ROOT/rel)!=digest:raise RuntimeError('Source changed during build: '+rel)
        result={'status':'built_pending_independent_verification','protocol_id':c['protocol_id'],'dataset_version':dp['dataset_version'],'hour_positions':len(idx),'observed_hours':int(s.observed_mask.sum()),'imputed_input_hours':int(s.imputed_mask.sum()),'remaining_unavailable_input_hours':int((~np.isfinite(s.input_energy)).sum()),'selected_counts':counts,'left_edge_extra_context_windows':context_counts,'daily_coverage':coverage,'full_research_protocol_frozen':True,'scaler_fitted':False,'model_training_or_predictive_scoring':False,'wall_seconds':round(time.perf_counter()-started,6),'max_rss_kib_linux':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'completed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        write(report/'build_result.json',result)
        manifest={'schema_version':'1.0','dataset_version':dp['dataset_version'],'protocol_path':str(protocol.relative_to(ROOT)),'protocol_sha256':sha(protocol),'source_manifest':dp['source_manifest'],'source_manifest_sha256':sha(ROOT/dp['source_manifest']),'source_files_sha256':dp['source_files_sha256'],'acceptance':{'status':'pending_independent_verification','preprocessing_ready':False,'split_indices_accepted':False,'data_ready_for_training_pipeline':False,'forecast_training_ready':False},'primary_input_policy':'causal_ffill_1h','target_imputation':False,'model_input_slots':168,'model_feature_columns':['energy_kWh'],'masks_are_model_features':False,'extra_causal_fill_context_max_hours':1,'selected_counts':counts,'split_rules':c['split'],'training_origin_stride_hours':1,'evaluation_origin_stride_hours':24,'origin_source_clock':'00:00','scaler_fitted':False,'real_data_training_runs':0,'test_seal':'logical_structural_QA_only','processed_files':[{'path':str(p.relative_to(ROOT)),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file()],'code_manifest':str((report/'code_manifest.json').relative_to(ROOT))}
        write(man/'dataset_manifest.draft.json',manifest)
        write(report/'build_state.json',{'status':'built_pending_independent_verification','model_training':False})
        print(json.dumps(result,ensure_ascii=True))
    except Exception:
        (report/'build_failure.log').write_text(traceback.format_exc(),encoding='utf-8')
        write(report/'build_state.json',{'status':'failed_inspect_before_retry','model_training':False})
        raise
if __name__=='__main__':main()
