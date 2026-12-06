"""Behavior checks for lineage, extraction and split boundaries before training."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from topic7_energy.action5_dataset import PreparedSeries,prepare_series,input_at_position,supervised_at_position,candidate_table

def source(n=600):
    return pd.date_range('2008-12-01',periods=n,freq='h'),np.arange(n,dtype=float)

def test_lineage_zero_is_original():
    i,v=source(5);v[1]=np.nan
    s=prepare_series(i,v,np.isfinite(v))
    assert s.input_energy[1]==0 and s.source_pos[1]==0 and s.source_age[1]==1
    assert s.observed_mask[0] and not s.observed_mask[1]

def test_long_gap_not_reset():
    i,v=source(8);v[2:6]=np.nan;s=prepare_series(i,v,np.isfinite(v))
    assert s.input_energy[2]==1 and np.isnan(s.input_energy[3:6]).all()
    assert s.source_pos[3:6].tolist()==[-1,-1,-1]

def test_leading_missing_unfilled():
    i,v=source(8);v[:2]=np.nan;s=prepare_series(i,v,np.isfinite(v))
    assert np.isnan(s.input_energy[:2]).all() and (s.source_age[:2]==-1).all()

@pytest.mark.parametrize('which',['energy','mask','index'])
def test_explicit_equal_length_guards(which):
    i,v=source();m=np.isfinite(v)
    if which=='energy':v=v[:-1]
    if which=='mask':m=m[:-1]
    if which=='index':i=i[:-1]
    with pytest.raises(ValueError):prepare_series(i,v,m)

def test_string_mask_rejected():
    i,v=source(5)
    with pytest.raises(ValueError):prepare_series(i,v,np.array(['True']*5))

def test_finite_unobserved_target_cannot_enter():
    i,v=source(5);m=np.ones(5,dtype=bool);m[2]=False
    with pytest.raises(ValueError):prepare_series(i,v,m)

def test_prefix_independent_of_future():
    i,v=source();v[50]=np.nan;s=prepare_series(i,v,np.isfinite(v))
    w=v.copy();w[300:]=np.nan;t=prepare_series(i,w,np.isfinite(w))
    np.testing.assert_array_equal(s.input_energy[:300],t.input_energy[:300])
    np.testing.assert_array_equal(s.source_pos[:300],t.source_pos[:300])

def test_input_eligibility_separate_from_future_targets():
    i,v=source();v[201]=np.nan;s=prepare_series(i,v,np.isfinite(v))
    assert input_at_position(s,200).shape==(168,1)
    with pytest.raises(ValueError):supervised_at_position(s,200)

def test_weekly_reference_first_24_slots_and_half_open_targets():
    i,v=source();s=prepare_series(i,v,np.isfinite(v));x,y,b=supervised_at_position(s,200)
    np.testing.assert_array_equal(b,np.arange(32,56,dtype=float))
    np.testing.assert_array_equal(y,np.arange(200,224,dtype=float))
    assert x[-1,0]==199 and x.shape==(168,1)

def test_left_edge_fill_records_one_extra_hour():
    i,v=source();v[32]=np.nan;s=prepare_series(i,v,np.isfinite(v));x,y,b=supervised_at_position(s,200)
    assert x[0,0]==31 and s.source_pos[32]==31 and 200-s.source_pos[32]==169

@pytest.mark.parametrize('p',[-1,0,167,601,True,200.0])
def test_invalid_positions_no_wrap(p):
    i,v=source();s=prepare_series(i,v,np.isfinite(v))
    with pytest.raises(ValueError):input_at_position(s,p)

def test_end_of_span_input_only_allowed():
    i,v=source();s=prepare_series(i,v,np.isfinite(v))
    assert input_at_position(s,len(i)).shape==(168,1)
    with pytest.raises(ValueError):supervised_at_position(s,len(i))

def test_prepared_arrays_read_only():
    i,v=source();s=prepare_series(i,v,np.isfinite(v))
    with pytest.raises(ValueError):s.input_energy[0]=99

def test_future_source_lineage_rejected():
    i,v=source();s=prepare_series(i,v,np.isfinite(v));p=s.source_pos.copy();p[20]=21
    with pytest.raises(ValueError):PreparedSeries(i,s.observed_energy,s.observed_mask,s.input_energy,s.imputed_mask,p,s.source_age)

def test_partition_target_crossing_and_combined_refit():
    i=pd.date_range('2008-12-01',periods=900,freq='h');v=np.arange(900,dtype=float);s=prepare_series(i,v,np.isfinite(v))
    split={
      'train':{'target_start_inclusive':'2008-12-01','target_end_exclusive':'2009-01-01'},
      'validation':{'target_start_inclusive':'2009-01-01','target_end_exclusive':'2010-01-01'},
      'test':{'target_start_inclusive':'2010-01-01','target_end_exclusive':'2010-11-27'}}
    d=candidate_table(s,pd.to_datetime(['2008-12-31T00:00:00','2008-12-31T01:00:00','2009-01-01T00:00:00']),split)
    assert d.target_within_partition.tolist()==[True,False,True]
    assert d.target_within_refit_pre2010.tolist()==[True,True,True]
    assert d.partition.tolist()==['train','train','validation']
    assert d.selection_exclusion_reason.iloc[1]=='partition_target_crossing'

def test_missing_history_remains_unavailable():
    i,v=source();v[80:83]=np.nan;s=prepare_series(i,v,np.isfinite(v))
    with pytest.raises(ValueError):input_at_position(s,200)
