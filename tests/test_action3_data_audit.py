"""Action3 structural audit fixtures, not a frozen research preprocessing policy."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("home_energy_uci_audit",ROOT/"scripts/audit_uci235_20261114.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def test_dayfirst_and_unpadded_timestamp():
    frame=pd.DataFrame({"Date":["16/12/2006","1/1/2007"],"Time":["17:24:00","0:01:00"]})
    t=m.parse_times(frame)
    assert t[0]==pd.Timestamp("2006-12-16 17:24:00");assert t[1]==pd.Timestamp("2007-01-01 00:01:00")
def test_complete_hour_energy():
    t=pd.date_range("2000-01-01",periods=60,freq="min")
    h=m.hourly_audit(t,np.ones(60))
    assert bool(h.iloc[0]["primary_hour_valid"]);assert h.iloc[0]["observed_energy_kWh_if_complete"]==pytest.approx(1)
def test_partial_hour_has_no_gold_energy():
    t=pd.date_range("2000-01-01",periods=59,freq="min");h=m.hourly_audit(t,np.ones(59))
    assert not bool(h.iloc[0]["primary_hour_valid"]);assert pd.isna(h.iloc[0]["observed_energy_kWh_if_complete"])
def test_duplicate_minute_invalidates_hour():
    t=pd.date_range("2000-01-01",periods=59,freq="min").append(pd.DatetimeIndex([pd.Timestamp("2000-01-01 00:58")]))
    h=m.hourly_audit(t,np.ones(60));assert h.iloc[0]["minute_rows"]==60;assert h.iloc[0]["unique_minute_timestamps"]==59;assert not bool(h.iloc[0]["primary_hour_valid"])
def test_missing_measurement_not_zero():
    frame=pd.DataFrame({"power":["1","?","","oops"]});values,rows=m.numeric_quality(frame,["power"])
    assert rows[0]["recognized_missing"]==2;assert rows[0]["unexpected_non_numeric"]==1;assert values["power"].isna().sum()==3
def test_missing_minute_invalidates_primary_hour():
    t=pd.date_range("2000-01-01",periods=60,freq="min");v=np.ones(60);v[12]=np.nan;h=m.hourly_audit(t,v)
    assert bool(h.iloc[0]["complete_minute_grid"]);assert not bool(h.iloc[0]["primary_hour_valid"]);assert pd.isna(h.iloc[0]["observed_energy_kWh_if_complete"])
def test_missing_run_boundaries():
    t=pd.date_range("2000-01-01",periods=5,freq="min");r=m.missing_runs([False,True,True,False,True],t)
    assert [x["missing_rows"] for x in r]==[2,1];assert r[0]["start_row"]==1;assert r[0]["end_row_inclusive"]==2
def test_daily_strict_window_is_diagnostic():
    i=pd.date_range("2000-01-01",periods=192,freq="h");h=pd.DataFrame({"minute_rows":60,"primary_hour_valid":True},index=i)
    d=m.daily_window_audit(h);assert d["strict_no_imputation_eligible"].sum()==1
    h.iloc[0,h.columns.get_loc("primary_hour_valid")]=False;d=m.daily_window_audit(h);assert d["strict_no_imputation_eligible"].sum()==0
def test_schema_mismatch_rejected(tmp_path):
    p=tmp_path/"bad.csv";p.write_text("a;b\n1;2\n")
    with pytest.raises(ValueError):m.read_raw(p,["Date","Time"])
