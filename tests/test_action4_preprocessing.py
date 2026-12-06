"""Action4 invariants: physical units, causal input-only filling and window geometry."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from topic7_energy.preprocessing import aggregate_primary_minutes,bounded_causal_ffill,classify_windows,extract_inputs,extract_supervised,target_span_within_split,validate_hour_grid
def frame(periods=60,start="2000-01-01"):
    t=pd.date_range(start,periods=periods,freq="min")
    return pd.DataFrame({"Date":t.strftime("%d/%m/%Y"),"Time":t.strftime("%H:%M:%S"),"Global_active_power":["1"]*periods})
def test_constant_hour_kwh():
    h=aggregate_primary_minutes(frame());assert h.iloc[0]["energy_kWh"]==pytest.approx(1);assert bool(h.iloc[0]["observed_mask"])
def test_mixed_and_real_zero_power():
    f=frame();f["Global_active_power"]=["2"]*30+["0"]*30
    assert aggregate_primary_minutes(f).iloc[0]["energy_kWh"]==pytest.approx(1)
    f["Global_active_power"]="0";h=aggregate_primary_minutes(f);assert bool(h.iloc[0]["observed_mask"]);assert h.iloc[0]["energy_kWh"]==0
@pytest.mark.parametrize("kind",["partial","missing"])
def test_incomplete_hour_never_gold(kind):
    f=frame(59 if kind=="partial" else 60)
    if kind=="missing":f.loc[4,"Global_active_power"]="?"
    h=aggregate_primary_minutes(f);assert not bool(h.iloc[0]["observed_mask"]);assert pd.isna(h.iloc[0]["energy_kWh"])
@pytest.mark.parametrize("kind",["duplicate","reverse","unknown","off_minute"])
def test_source_anomaly_rejected(kind):
    f=frame()
    if kind=="duplicate":f.loc[1,["Date","Time"]]=f.loc[0,["Date","Time"]].to_numpy()
    if kind=="reverse":f=f.iloc[::-1]
    if kind=="unknown":f.loc[1,"Global_active_power"]="oops"
    if kind=="off_minute":f.loc[1,"Time"]="00:01:30"
    with pytest.raises(ValueError):aggregate_primary_minutes(f)
def test_missing_hour_preserves_regular_axis():
    f=pd.concat([frame(start="2000-01-01 00:00"),frame(start="2000-01-01 02:00")],ignore_index=True)
    h=aggregate_primary_minutes(f);assert len(h)==3;assert not bool(h.iloc[1]["observed_mask"]);assert pd.isna(h.iloc[1]["energy_kWh"]);validate_hour_grid(h.index)
def test_left_closed_label_bin():
    h=aggregate_primary_minutes(frame(121));assert list(h["minute_rows"])==[60,60,1]
def test_naive_source_clock_not_assigned_timezone():
    assert aggregate_primary_minutes(frame()).index.tz is None
def test_bounded_fill_short_gap():
    out,mask=bounded_causal_ffill([1,np.nan,np.nan,4],[True,False,False,True],2)
    np.testing.assert_allclose(out,[1,1,1,4]);assert mask.tolist()==[False,True,True,False]
def test_fill_age_not_reset_by_imputed_values():
    out,mask=bounded_causal_ffill([1,np.nan,np.nan,np.nan,np.nan,9],[True,False,False,False,False,True],2)
    assert np.isnan(out[3:5]).all();assert int(mask.sum())==2
def test_leading_gap_remains_missing():
    out,_=bounded_causal_ffill([np.nan,np.nan,2],[False,False,True],6);assert np.isnan(out[:2]).all()
def test_fill_prefix_unchanged_by_future():
    a,_=bounded_causal_ffill([1,np.nan,np.nan],[True,False,False],2)
    b,_=bounded_causal_ffill([1,np.nan,np.nan,99],[True,False,False,True],2)
    np.testing.assert_allclose(a,b[:3],equal_nan=True)
def test_cap_zero_is_strict():
    out,mask=bounded_causal_ffill([1,np.nan,2],[True,False,True],0);assert np.isnan(out[1]);assert not mask.any()
def test_input_validity_does_not_use_future_values():
    idx=pd.date_range("2000-01-01",periods=8,freq="h");a=np.arange(8,dtype=float)+1;b=a.copy();b[3:]=np.nan
    np.testing.assert_array_equal(extract_inputs(idx,a,idx[3],3),extract_inputs(idx,b,idx[3],3))
def test_input_fill_never_creates_target_gold():
    idx=pd.date_range("2000-01-01",periods=6,freq="h");energy=np.array([1,2,3,np.nan,5,6]);obs=np.isfinite(energy);filled,_=bounded_causal_ffill(energy,obs,2)
    x=extract_inputs(idx,filled,idx[3],3);assert x.shape==(3,1)
    with pytest.raises(ValueError):extract_supervised(idx,energy,obs,filled,idx[3],3,2)
def test_negative_positions_never_wrap():
    idx=pd.date_range("2000-01-01",periods=8,freq="h");d=classify_windows(idx,np.ones(8),np.ones(8,dtype=bool),[idx[0]-pd.Timedelta(hours=1)],3,2)
    assert not bool(d.iloc[0]["input_eligible"])
    with pytest.raises(ValueError):extract_inputs(idx,np.ones(8),idx[0],3)
def test_half_open_input_and_target_and_one_channel():
    idx=pd.date_range("2000-01-01",periods=192,freq="h");v=np.arange(192,dtype=float)
    x,y=extract_supervised(idx,v,np.ones(192,dtype=bool),v,idx[168],168,24)
    assert x.shape==(168,1);assert x[-1,0]==167;assert y[0]==168;assert y[-1]==191
def test_target_half_open_split_boundary():
    t=pd.Timestamp("2000-01-01");assert target_span_within_split(t,t,t+pd.Timedelta(hours=24))
    assert not target_span_within_split(t+pd.Timedelta(hours=1),t,t+pd.Timedelta(hours=24))
def test_dropped_hour_grid_rejected():
    idx=pd.date_range("2000-01-01",periods=8,freq="h").delete(3)
    with pytest.raises(ValueError):validate_hour_grid(idx)

def test_string_mask_cannot_silently_become_true():
    with pytest.raises(ValueError):bounded_causal_ffill([1,np.nan],["True","False"],1)
def test_nonpositive_window_lengths_rejected():
    idx=pd.date_range("2000-01-01",periods=8,freq="h")
    with pytest.raises(ValueError):extract_inputs(idx,np.ones(8),idx[3],0)
    with pytest.raises(ValueError):target_span_within_split(idx[1],idx[0],idx[7],0)
