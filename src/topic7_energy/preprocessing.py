"""Source-clock hourly observations, causal diagnostics and explicit window bounds."""
import numpy as np
import pandas as pd
HOUR_NS=3_600_000_000_000
def bool_mask(mask,shape):
    out=np.asarray(mask)
    if out.dtype.kind!="b" or out.shape!=shape:raise ValueError("Observed masks must be explicit boolean arrays")
    return out
def aggregate_primary_minutes(frame):
    required=["Date","Time","Global_active_power"]
    if any(c not in frame for c in required):raise ValueError("Primary source schema missing")
    t=pd.DatetimeIndex(pd.to_datetime(frame["Date"].astype(str)+" "+frame["Time"].astype(str),format="%d/%m/%Y %H:%M:%S",errors="coerce"))
    if t.isna().any() or t.has_duplicates or not t.is_monotonic_increasing:raise ValueError("Invalid, duplicate or unordered source timestamps")
    if np.any(t.second!=0) or np.any(t.microsecond!=0):raise ValueError("Source timestamps must align to minutes")
    s=frame["Global_active_power"].astype(str).str.strip();missing=s.isin(["","?"])
    power=pd.to_numeric(s.mask(missing),errors="coerce").astype("float64")
    if np.any((~missing).to_numpy()&~np.isfinite(power.to_numpy())):raise ValueError("Unknown or nonfinite nonmissing measurement")
    f=pd.DataFrame({"timestamp":t,"value":power.to_numpy(),"finite":np.isfinite(power.to_numpy()),"hour":t.floor("h")})
    g=f.groupby("hour",sort=True);index=pd.date_range(t.min().floor("h"),t.max().floor("h"),freq="h",name="hour_start_source_clock")
    out=pd.DataFrame(index=index)
    out["minute_rows"]=g.size().reindex(index,fill_value=0).astype("int64")
    out["unique_minute_timestamps"]=g["timestamp"].nunique().reindex(index,fill_value=0).astype("int64")
    out["finite_primary_minutes"]=g["finite"].sum().reindex(index,fill_value=0).astype("int64")
    out["observed_mask"]=(out["minute_rows"]==60)&(out["unique_minute_timestamps"]==60)&(out["finite_primary_minutes"]==60)
    out["energy_kWh"]=(g["value"].sum(min_count=1).reindex(index)/60).where(out["observed_mask"]).astype("float64")
    return out
def validate_hour_grid(index):
    index=pd.DatetimeIndex(index)
    if not len(index) or index.tz is not None or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Expected nonempty unique naive source-clock grid")
    if np.any(index.minute!=0) or np.any(index.second!=0) or np.any(index.microsecond!=0) or (len(index)>1 and np.any(np.diff(index.asi8)!=HOUR_NS)):
        raise ValueError("Keep every source-clock hour; do not drop invalid rows")
    return index
def bounded_causal_ffill(energy,observed_mask,max_hours):
    values=np.asarray(energy,dtype=np.float64);obs=bool_mask(observed_mask,values.shape)
    if values.ndim!=1 or obs.shape!=values.shape or not isinstance(max_hours,(int,np.integer)) or max_hours<0:
        raise ValueError("Invalid fill inputs")
    if not np.isfinite(values[obs]).all():raise ValueError("Observed energy must be finite")
    result=np.where(obs,values,np.nan).astype("float64");imputed=np.zeros(len(values),dtype=bool);last=-1
    for i in range(len(values)):
        if obs[i]:last=i
        elif last>=0 and i-last<=max_hours:
            result[i]=values[last];imputed[i]=True
    return result,imputed
def origin_positions(index,origins):
    index=validate_hour_grid(index);origins=pd.DatetimeIndex(origins)
    if origins.tz is not None or origins.isna().any():raise ValueError("Origins must use naive source-clock labels")
    delta=origins.asi8-index.asi8[0]
    if np.any(delta%HOUR_NS!=0):raise ValueError("Origins must align to the source hour grid")
    return index,origins,(delta//HOUR_NS).astype("int64")
def classify_windows(index,input_values,observed_target_mask,origins,lookback=168,horizon=24):
    index,origins,p=origin_positions(index,origins);x=np.asarray(input_values,dtype=float);obs=bool_mask(observed_target_mask,(len(index),));n=len(index)
    if x.shape!=(n,) or obs.shape!=(n,) or lookback<=0 or horizon<=0:raise ValueError("Invalid window inputs")
    xs=p-lookback;xe=p;ys=p;ye=p+horizon
    xp=np.r_[0,np.cumsum(np.isfinite(x),dtype=np.int64)];yp=np.r_[0,np.cumsum(obs,dtype=np.int64)]
    x_count=xp[np.clip(xe,0,n)]-xp[np.clip(xs,0,n)]
    y_count=yp[np.clip(ye,0,n)]-yp[np.clip(ys,0,n)]
    x_bounds=(xs>=0)&(xe<=n);y_bounds=(ys>=0)&(ye<=n)
    input_ok=x_bounds&(x_count==lookback);target_ok=y_bounds&(y_count==horizon)
    eligible=input_ok&target_ok
    reason=np.select([~x_bounds,~y_bounds,~input_ok,~target_ok],["history_boundary","target_boundary","input_missing","target_missing"],default="eligible")
    return pd.DataFrame({"origin_source_clock":origins.strftime("%Y-%m-%dT%H:%M:%S"),"origin_pos":p,"x_start_idx":xs,"x_stop_idx":xe,"y_start_idx":ys,"y_stop_idx":ye,"finite_input_hours":x_count,"observed_target_hours":y_count,"input_in_bounds":x_bounds,"target_in_bounds":y_bounds,"input_eligible":input_ok,"target_observable":target_ok,"evaluation_eligible":eligible,"primary_exclusion_reason":reason})
def extract_inputs(index,input_values,origin,lookback=168):
    if lookback<=0:raise ValueError("Positive lookback required")
    _,_,p=origin_positions(index,[origin]);p=int(p[0]);x=np.asarray(input_values,dtype=float)
    if p-lookback<0 or p>len(x):raise ValueError("Input history outside source span")
    values=x[p-lookback:p]
    if len(values)!=lookback or not np.isfinite(values).all():raise ValueError("Input history incomplete")
    return values.copy().reshape(lookback,1)
def extract_supervised(index,observed_energy,observed_mask,input_values,origin,lookback=168,horizon=24):
    if horizon<=0:raise ValueError("Positive horizon required")
    x=extract_inputs(index,input_values,origin,lookback);_,_,p=origin_positions(index,[origin]);p=int(p[0])
    original=np.asarray(observed_energy,dtype=float);obs=bool_mask(observed_mask,original.shape)
    if p<0 or p+horizon>len(original) or not obs[p:p+horizon].all() or not np.isfinite(original[p:p+horizon]).all():
        raise ValueError("Unobserved target cannot become gold through input filling")
    return x,original[p:p+horizon].copy()
def target_span_within_split(origin,start,end,horizon=24):
    if horizon<=0:raise ValueError("Positive horizon required")
    t,a,b=map(pd.Timestamp,[origin,start,end])
    if any(x.tzinfo is not None for x in [t,a,b]):raise ValueError("Use declared naive source-clock protocol")
    return bool(t>=a and t+pd.Timedelta(hours=horizon)<=b)
