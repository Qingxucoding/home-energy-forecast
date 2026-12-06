"""Action6 validation-only loading, one train energy scale and forecast metrics."""
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from .action5_dataset import PreparedSeries,supervised_at_position

def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

@dataclass(frozen=True)
class EnergyScale:
    mean: float
    std: float
    observed_hours: int
    start_inclusive: str
    end_exclusive: str

    def __post_init__(self):
        if not np.isfinite(self.mean) or not np.isfinite(self.std) or self.std<=0 or self.observed_hours<2:
            raise ValueError('Finite train mean and positive population standard deviation required')
    def transform(self,values):
        v=np.asarray(values,dtype=np.float64)
        if not np.isfinite(v).all():raise ValueError('Cannot scale unavailable model values')
        return (v-self.mean)/self.std
    def inverse(self,values):
        v=np.asarray(values,dtype=np.float64)
        if not np.isfinite(v).all():raise ValueError('Model outputs must be finite')
        return self.mean+self.std*v
    def residual_target(self,y,reference):
        y=np.asarray(y,dtype=np.float64);b=np.asarray(reference,dtype=np.float64)
        if y.shape!=b.shape or not np.isfinite(y).all() or not np.isfinite(b).all():
            raise ValueError('Target and seasonal reference must have matching finite shapes')
        return (y-b)/self.std
    def inverse_residual(self,r,reference):
        r=np.asarray(r,dtype=np.float64);b=np.asarray(reference,dtype=np.float64)
        if r.shape!=b.shape or not np.isfinite(r).all() or not np.isfinite(b).all():
            raise ValueError('Residual and seasonal reference must have matching finite shapes')
        return b+self.std*r
    def to_dict(self):return asdict(self)

def fit_energy_scale(series,start,end):
    lo=pd.Timestamp(start);hi=pd.Timestamp(end)
    if lo.tzinfo is not None or hi.tzinfo is not None or hi<=lo:raise ValueError('Invalid naive training interval')
    mask=(series.index>=lo)&(series.index<hi)&series.observed_mask
    v=series.observed_energy[mask]
    return EnergyScale(float(np.mean(v,dtype=np.float64)),float(np.std(v,ddof=0,dtype=np.float64)),int(len(v)),lo.isoformat(),hi.isoformat())

def load_validation_series(root,protocol_file,expected_protocol_sha):
    root=Path(root);path=root/protocol_file
    if sha256_file(path)!=expected_protocol_sha:raise ValueError('Frozen protocol changed')
    c=json.loads(path.read_text());mp=root/c['data_processing']['accepted_manifest']
    m=json.loads(mp.read_text())
    if not c['full_research_protocol_frozen'] or not m['acceptance']['data_ready_for_training_pipeline']:
        raise ValueError('Protocol and versioned dataset must be accepted')
    if m['protocol_sha256']!=expected_protocol_sha:raise ValueError('Dataset protocol mismatch')
    for item in m['processed_files']:
        if sha256_file(root/item['path'])!=item['sha256']:raise ValueError('Accepted file drift: '+item['path'])
    end=c['split']['validation']['target_end_exclusive']
    with np.load(root/c['data_processing']['processed_dir']/'hourly_inputs.npz',allow_pickle=False) as a:
        labels=a['hour_start_iso'];stop=int(np.searchsorted(labels,end))
        if stop<192:raise ValueError('Insufficient pretest history')
        index=pd.DatetimeIndex(pd.to_datetime(labels[:stop],format='%Y-%m-%dT%H:%M:%S'))
        s=PreparedSeries(index,a['observed_energy_kWh'][:stop],a['observed_mask'][:stop],a['input_energy_kWh'][:stop],a['input_imputed_mask'][:stop],a['input_source_pos'][:stop],a['input_source_age_hours'][:stop])
    return s,c,m

def load_positions(root,c,m,role):
    if role not in ('train_hourly','validation_daily'):
        raise PermissionError('Action6 baseline entry only accepts training and validation; formal test remains sealed')
    rel=c['data_processing']['processed_dir']+'/'+role+'_windows.csv'
    wanted=next(x['sha256'] for x in m['processed_files'] if x['path']==rel)
    if sha256_file(Path(root)/rel)!=wanted:raise ValueError('Frozen split index changed')
    d=pd.read_csv(Path(root)/rel)
    if d.origin_pos.dtype.kind not in 'iu' or not d.origin_pos.is_unique or not d.origin_pos.is_monotonic_increasing:
        raise ValueError('Origin positions must be ordered unique integers')
    if len(d)!=m['selected_counts'][role]:raise ValueError('Split count mismatch')
    if not d.evaluation_eligible.all() or not d.target_within_partition.all():raise ValueError('Unaccepted window in selected split')
    part='train' if role=='train_hourly' else 'validation'
    if not d.partition.eq(part).all():raise ValueError('Selected partition mismatch')
    origins=pd.DatetimeIndex(pd.to_datetime(d.origin_source_clock))
    if role=='validation_daily' and (np.any(origins.hour!=0) or origins.normalize().has_duplicates):
        raise ValueError('Main validation must be once daily at source-clock midnight')
    return d

def materialize(series,positions,start,end):
    p=np.asarray(positions)
    if p.ndim!=1 or not len(p) or p.dtype.kind not in 'iu' or len(np.unique(p))!=len(p):
        raise ValueError('Nonempty unique integer origins required')
    lo=pd.Timestamp(start);hi=pd.Timestamp(end)
    if lo.tzinfo is not None or hi.tzinfo is not None or hi<=lo:raise ValueError('Invalid split interval')
    x=np.empty((len(p),168),dtype=np.float64);y=np.empty((len(p),24),dtype=np.float64)
    for j,origin in enumerate(p):
        if origin<0 or origin>=len(series.index):raise ValueError('Origin outside loaded pretest series')
        t=series.index[int(origin)]
        if t<lo or t+pd.Timedelta(hours=24)>hi:raise ValueError('24-hour target crosses partition boundary')
        a,b,_=supervised_at_position(series,int(origin));x[j]=a[:,0];y[j]=b
    return x,y

def seasonal_prediction(inputs,period):
    x=np.asarray(inputs,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=168 or not np.isfinite(x).all():raise ValueError('Expected finite N by 168 energy inputs')
    if period==24:return x[:,-24:].copy()
    if period==168:return x[:,:24].copy()
    raise ValueError('Only frozen day and week seasonal references allowed')

def forecast_metrics(y_true,y_pred):
    y=np.asarray(y_true,dtype=np.float64);p=np.asarray(y_pred,dtype=np.float64)
    if y.ndim!=2 or y.shape[1]!=24 or y.shape!=p.shape or not len(y):raise ValueError('Expected equal nonempty N by 24 arrays')
    if not np.isfinite(y).all() or not np.isfinite(p).all():raise ValueError('Unobserved targets and invalid predictions cannot be scored')
    e=p-y
    return {'origins':int(len(y)),'points':int(y.size),'hourly_MAE_kWh':float(np.mean(np.abs(e),dtype=np.float64)),'hourly_RMSE_kWh':float(np.sqrt(np.mean(e*e,dtype=np.float64))),'daily_total_MAE_kWh':float(np.mean(np.abs(np.sum(p,axis=1,dtype=np.float64)-np.sum(y,axis=1,dtype=np.float64)),dtype=np.float64)),'negative_prediction_fraction':float(np.mean(p<0))}

def grouped_metrics(y,p,origins,complete_history):
    dates=pd.DatetimeIndex(pd.to_datetime(origins));complete=np.asarray(complete_history)
    if len(dates)!=len(y) or complete.shape!=(len(y),) or complete.dtype.kind!='b':raise ValueError('Group metadata mismatch')
    groups={'all':np.ones(len(y),dtype=bool),'complete_history':complete,'imputed_history':~complete}
    for month in sorted(set(dates.strftime('%Y-%m'))):groups['month_'+month]=dates.strftime('%Y-%m')==month
    result={k:forecast_metrics(y[mask],p[mask]) for k,mask in groups.items() if mask.any()}
    result['by_horizon']=[{'horizon_hour':h+1,'origins':len(y),'MAE_kWh':float(np.mean(np.abs(p[:,h]-y[:,h]))),'RMSE_kWh':float(np.sqrt(np.mean((p[:,h]-y[:,h])**2)))} for h in range(24)]
    return result

def select_ridge_candidate(rows):
    if not rows or any(not np.isfinite(r['hourly_MAE_kWh']) or r['alpha']<=0 for r in rows):raise ValueError('Complete finite Ridge grid results required')
    return min(rows,key=lambda r:(r['hourly_MAE_kWh'],-r['alpha']))
