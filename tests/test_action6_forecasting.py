import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from topic7_energy.action5_dataset import prepare_series
from topic7_energy.action6_forecasting import EnergyScale,fit_energy_scale,load_positions,materialize,seasonal_prediction,forecast_metrics,grouped_metrics,select_ridge_candidate

def series():
    i=pd.date_range('2008-12-20',periods=600,freq='h');v=1+np.arange(600,dtype=float)/100
    return i,v

def test_scale_uses_unique_original_training_hours_only():
    i,v=series();v[100]=np.nan;s=prepare_series(i,v,np.isfinite(v));z=fit_energy_scale(s,i[0],i[288])
    expected=v[:288][np.isfinite(v[:288])]
    assert z.observed_hours==287 and z.mean==pytest.approx(expected.mean()) and z.std==pytest.approx(expected.std(ddof=0))

def test_future_changes_do_not_change_scale():
    i,v=series();a=fit_energy_scale(prepare_series(i,v,np.isfinite(v)),i[0],i[288]);v[288:]+=1e8
    b=fit_energy_scale(prepare_series(i,v,np.isfinite(v)),i[0],i[288]);assert a==b

@pytest.mark.parametrize('std',[0,-1,np.nan,np.inf])
def test_bad_scale_rejected(std):
    with pytest.raises(ValueError):EnergyScale(1,std,10,'2008-01-01','2009-01-01')

def test_direct_and_residual_roundtrip_share_energy_scale():
    z=EnergyScale(3,2,100,'2008-01-01','2009-01-01');y=np.arange(24,dtype=float);b=y+3
    np.testing.assert_allclose(z.inverse(z.transform(y)),y)
    np.testing.assert_allclose(z.inverse_residual(z.residual_target(y,b),b),y)
    np.testing.assert_array_equal(z.residual_target(y,b),np.full(24,-1.5))

def test_materialize_half_open_and_references():
    i,v=series();s=prepare_series(i,v,np.isfinite(v));x,y=materialize(s,np.array([168]),i[0],i[192])
    np.testing.assert_array_equal(x[0],v[:168]);np.testing.assert_array_equal(y[0],v[168:192])
    np.testing.assert_array_equal(seasonal_prediction(x,24)[0],v[144:168]);np.testing.assert_array_equal(seasonal_prediction(x,168)[0],v[:24])

def test_target_crossing_rejected():
    i,v=series();s=prepare_series(i,v,np.isfinite(v))
    with pytest.raises(ValueError):materialize(s,np.array([168]),i[0],i[191])

def test_imputed_target_never_scored():
    i,v=series();v[170]=np.nan;s=prepare_series(i,v,np.isfinite(v))
    with pytest.raises(ValueError):materialize(s,np.array([168]),i[0],i[300])

@pytest.mark.parametrize('positions',[np.array([]),np.array([168.,169.]),np.array([168,168]),np.array([-1])])
def test_invalid_origins_rejected(positions):
    i,v=series();s=prepare_series(i,v,np.isfinite(v))
    with pytest.raises(ValueError):materialize(s,positions,i[0],i[300])

def test_test_loading_is_locked_before_reading_files():
    with pytest.raises(PermissionError):load_positions(None,None,None,'test_daily_SEALED')

def test_perfect_forecast_metrics():
    y=np.ones((2,24));q=forecast_metrics(y,y)
    assert q['hourly_MAE_kWh']==0 and q['hourly_RMSE_kWh']==0 and q['daily_total_MAE_kWh']==0 and q['points']==48

def test_total_cancellation_and_negative_values_not_hidden():
    y=np.full((1,24),0.5);p=y+np.array([1,-1]*12)
    q=forecast_metrics(y,p);assert q['hourly_MAE_kWh']==1 and q['hourly_RMSE_kWh']==1 and q['daily_total_MAE_kWh']==0 and q['negative_prediction_fraction']==0.5

@pytest.mark.parametrize('kind',['shape','empty','nan'])
def test_invalid_metrics_rejected(kind):
    y=np.ones((2,24));p=y.copy()
    if kind=='shape':p=p[:,:23]
    if kind=='empty':y=y[:0];p=p[:0]
    if kind=='nan':y[0,0]=np.nan
    with pytest.raises(ValueError):forecast_metrics(y,p)

def test_groups_preserve_origin_weights():
    y=np.ones((2,24));p=np.array([np.ones(24),np.full(24,3.)]);g=grouped_metrics(y,p,['2009-01-01','2009-02-01'],np.array([True,False]))
    assert g['all']['hourly_MAE_kWh']==1 and g['complete_history']['hourly_MAE_kWh']==0 and g['imputed_history']['hourly_MAE_kWh']==2
    assert len(g['by_horizon'])==24 and g['month_2009-01']['origins']==1

def test_ridge_tie_uses_larger_alpha():
    rows=[{'alpha':1.,'hourly_MAE_kWh':0.2},{'alpha':10.,'hourly_MAE_kWh':0.2}]
    assert select_ridge_candidate(rows)['alpha']==10
