"""Behavioral checks for the Action2 environment harness, not real-data policy."""
import importlib.util,csv,math
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
smoke=load("home_energy_action2_smoke","scripts/action2_runtime_smoke.py")
score=load("home_energy_action2_score","scripts/score_smoke_predictions.py")
def fixture_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["origin_index","horizon","y_true","y_pred","valid_mask","data_kind","unit"]);w.writeheader()
        for r in rows:w.writerow({"origin_index":0,"horizon":1,"y_true":1,"y_pred":2,"valid_mask":1,"data_kind":"synthetic_fixture","unit":"fixture_units_not_observed_kWh",**r})
def test_complete_hour_constant():
    assert smoke.integrate_complete_hour([1.0]*60)==pytest.approx(1.0)
def test_complete_hour_mixed():
    assert smoke.integrate_complete_hour([2.0]*30+[0.0]*30)==pytest.approx(1.0)
@pytest.mark.parametrize("values",[[1.0]*59,[1.0]*59+[None],[1.0]*59+[float("nan")]])
def test_missing_minutes_are_not_zero(values):
    with pytest.raises(ValueError):smoke.integrate_complete_hour(values)
def test_hourly_and_total_error_differ():
    r=smoke.reference_metrics([[1,3]],[[2,2]])
    assert r=={"mae":1.0,"rmse":1.0,"total_mae_by_origin":0.0}
def test_nonfinite_reference_rejected():
    with pytest.raises(ValueError):smoke.reference_metrics([[float("nan")]],[[1]])
def test_target_split_bounds():
    smoke.assert_targets_within([0],24,1,24)
    with pytest.raises(ValueError):smoke.assert_targets_within([1],24,1,24)
def test_independent_score_hand_fixture(tmp_path):
    p=tmp_path/"pred.csv";fixture_csv(p,[{"horizon":1,"y_true":1,"y_pred":2},{"horizon":2,"y_true":3,"y_pred":2}])
    r=score.score_file(p)
    assert r["mae"]==pytest.approx(1);assert r["rmse"]==pytest.approx(1);assert r["complete_24h_origins"]==0
def test_independent_score_duplicate_rejected(tmp_path):
    p=tmp_path/"pred.csv";fixture_csv(p,[{},{}])
    with pytest.raises(ValueError):score.score_file(p)
def test_independent_score_nan_rejected(tmp_path):
    p=tmp_path/"pred.csv";fixture_csv(p,[{"y_true":"nan"}])
    with pytest.raises(ValueError):score.score_file(p)
def test_real_data_not_mislabeled_as_smoke(tmp_path):
    p=tmp_path/"pred.csv";fixture_csv(p,[{"data_kind":"real_data"}])
    with pytest.raises(ValueError):score.score_file(p)

def test_dataframe_csv_roundtrip(tmp_path):
    import pandas as pd
    path=tmp_path/"frame.csv"
    pd.DataFrame({"value":np.array([0.5,1.25],dtype=np.float32)}).to_csv(path,index=False)
    restored=pd.read_csv(path)
    assert restored["value"].to_numpy()==pytest.approx([0.5,1.25])
