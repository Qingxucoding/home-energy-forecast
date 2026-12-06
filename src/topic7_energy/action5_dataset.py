"""Action5 raw-unit inputs, causal lineage and chronological window membership."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .preprocessing import bounded_causal_ffill, classify_windows, validate_hour_grid

@dataclass(frozen=True)
class PreparedSeries:
    index: pd.DatetimeIndex
    observed_energy: np.ndarray
    observed_mask: np.ndarray
    input_energy: np.ndarray
    imputed_mask: np.ndarray
    source_pos: np.ndarray
    source_age: np.ndarray

    def __post_init__(self):
        index=validate_hour_grid(self.index)
        n=len(index)
        names=('observed_energy','observed_mask','input_energy','imputed_mask','source_pos','source_age')
        arrays={k:np.asarray(getattr(self,k)) for k in names}
        if any(a.shape!=(n,) for a in arrays.values()):
            raise ValueError('Index, energy, masks and lineage must have exactly equal lengths')
        if any(arrays[k].dtype.kind!='b' for k in ('observed_mask','imputed_mask')):
            raise ValueError('Masks must be explicit boolean arrays')
        if any(arrays[k].dtype.kind not in 'iu' for k in ('source_pos','source_age')):
            raise ValueError('Lineage must use integer indices and ages')
        original=np.asarray(arrays['observed_energy'],dtype=np.float64)
        values=np.asarray(arrays['input_energy'],dtype=np.float64)
        obs=arrays['observed_mask'];imputed=arrays['imputed_mask']
        src=arrays['source_pos'];age=arrays['source_age'];finite=np.isfinite(values)
        if not np.array_equal(np.isfinite(original),obs) or np.isinf(original).any() or np.isinf(values).any():
            raise ValueError('Original targets must retain NaN exactly where unobserved')
        if not np.array_equal(values[obs],original[obs]) or not np.array_equal(imputed,finite&~obs):
            raise ValueError('Observed values cannot change; only missing inputs can be imputed')
        if np.any(src[~finite]!=-1) or np.any(age[~finite]!=-1):
            raise ValueError('Unavailable inputs cannot have a used source')
        positions=np.arange(n,dtype=np.int64);s=src[finite]
        if np.any(s<0) or np.any(s>=n) or np.any(s>positions[finite]):
            raise ValueError('Lineage must point to an existing nonfuture source')
        if not obs[s].all() or not np.array_equal(age[finite],positions[finite]-s) or np.any(age[finite]>1):
            raise ValueError('Input source must be an original observation no more than one hour old')
        if not np.array_equal(values[finite],original[s]) or np.any(age[imputed]!=1):
            raise ValueError('Filled input and lineage disagree')
        object.__setattr__(self,'index',index.copy())
        arrays['observed_energy']=original;arrays['input_energy']=values
        for name,a in arrays.items():
            a=a.copy();a.setflags(write=False);object.__setattr__(self,name,a)

def prepare_series(index,observed_energy,observed_mask):
    index=validate_hour_grid(index)
    values=np.asarray(observed_energy,dtype=np.float64);obs=np.asarray(observed_mask)
    if values.shape!=(len(index),) or obs.shape!=(len(index),) or obs.dtype.kind!='b':
        raise ValueError('Index, energy and explicit boolean mask lengths must match')
    if not np.array_equal(np.isfinite(values),obs) or np.isinf(values).any():
        raise ValueError('Unobserved original hours must remain NaN')
    inputs,imputed=bounded_causal_ffill(values,obs,1)
    p=np.arange(len(index),dtype=np.int64)
    last=np.maximum.accumulate(np.where(obs,p,-1))
    src=np.where(np.isfinite(inputs),last,-1).astype(np.int64)
    age=np.where(src>=0,p-src,-1).astype(np.int64)
    return PreparedSeries(index,values,obs,inputs,imputed,src,age)

def input_at_position(series,position):
    if isinstance(position,(bool,np.bool_)) or not isinstance(position,(int,np.integer)):
        raise ValueError('Origin must be an integer hour position')
    p=int(position);n=len(series.index)
    if any(len(getattr(series,k))!=n for k in ('observed_energy','observed_mask','input_energy','imputed_mask','source_pos','source_age')):
        raise ValueError('Prepared array lengths drifted')
    if p<168 or p>n:
        raise ValueError('168 input slots must be within the source span')
    x=series.input_energy[p-168:p]
    if x.shape!=(168,) or not np.isfinite(x).all():
        raise ValueError('History remains unavailable after bounded causal filling')
    return x.copy().reshape(168,1)

def supervised_at_position(series,position):
    x=input_at_position(series,position);p=int(position)
    if p+24>len(series.index) or not series.observed_mask[p:p+24].all():
        raise ValueError('Supervision requires 24 original observed target hours')
    y=series.observed_energy[p:p+24].copy()
    return x,y,x[:24,0].copy()

def candidate_table(series,origins,split):
    d=classify_windows(series.index,series.input_energy,series.observed_mask,origins,168,24)
    n=len(series.index);xs=d.x_start_idx.to_numpy();xe=d.x_stop_idx.to_numpy()
    a=np.clip(xs,0,n);b=np.clip(xe,0,n);bounds=d.input_in_bounds.to_numpy()
    ip=np.r_[0,np.cumsum(series.imputed_mask,dtype=np.int64)]
    op=np.r_[0,np.cumsum(series.observed_mask,dtype=np.int64)]
    d['input_imputed_hours']=ip[b]-ip[a]
    complete=bounds&((op[b]-op[a])==168)
    ok=d.input_eligible.to_numpy()
    earliest=np.full(len(d),-1,dtype=np.int64);latest=earliest.copy()
    earliest[ok]=series.source_pos[xs[ok]]
    latest[ok]=series.source_pos[xe[ok]-1]
    d['original_history_complete']=complete
    d['history_group']=np.where(complete,'complete_history',np.where(ok,'imputed_history','unavailable_history'))
    d['earliest_input_source_pos']=earliest;d['latest_input_source_pos']=latest
    d['uses_pre_window_fill_context']=ok&(earliest<xs)
    d['max_input_source_age_hours']=np.where(ok,np.where(d.input_imputed_hours.to_numpy()>0,1,0),-1)
    ts=pd.DatetimeIndex(pd.to_datetime(d.origin_source_clock,format='%Y-%m-%dT%H:%M:%S'))
    target_end=ts+pd.Timedelta(hours=24)
    partition=np.full(len(d),'outside',dtype=object);within=np.zeros(len(d),dtype=bool)
    for name in ('train','validation','test'):
        lo=pd.Timestamp(split[name]['target_start_inclusive']);hi=pd.Timestamp(split[name]['target_end_exclusive'])
        start_in=(ts>=lo)&(ts<hi);partition[start_in]=name
        within|=start_in&(target_end<=hi)
    d['partition']=partition;d['target_within_partition']=within
    lo=pd.Timestamp(split['train']['target_start_inclusive']);hi=pd.Timestamp(split['validation']['target_end_exclusive'])
    d['target_within_refit_pre2010']=(ts>=lo)&(target_end<=hi)
    d['selection_exclusion_reason']=np.where(d.evaluation_eligible.to_numpy()&~within,'partition_target_crossing',d.primary_exclusion_reason)
    return d
