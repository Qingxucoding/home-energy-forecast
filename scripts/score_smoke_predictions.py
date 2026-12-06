"""Independent standard-library scorer for synthetic engineering fixtures only."""
import argparse,csv,json,math
from pathlib import Path
def score_file(path):
    rows=[]
    with Path(path).open(newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["data_kind"]!="synthetic_fixture":raise ValueError("Only synthetic smoke fixtures accepted")
            if r["unit"]!="fixture_units_not_observed_kWh":raise ValueError("Unexpected unit label")
            origin=int(r["origin_index"]);horizon=int(r["horizon"])
            if horizon<1 or horizon>24:raise ValueError("Invalid horizon")
            if r["valid_mask"] not in {"0","1"}:raise ValueError("Invalid mask")
            truth=float(r["y_true"]);pred=float(r["y_pred"])
            if not math.isfinite(truth) or not math.isfinite(pred):raise ValueError("Nonfinite numeric value")
            rows.append((origin,horizon,truth,pred,int(r["valid_mask"])))
    if not rows:raise ValueError("Empty predictions")
    seen=set();groups={}
    for row in rows:
        key=row[:2]
        if key in seen:raise ValueError("Duplicate origin/horizon")
        seen.add(key);groups.setdefault(row[0],[]).append(row)
    valid=[r for r in rows if r[4]]
    if not valid:raise ValueError("No valid predictions")
    errors=[r[3]-r[2] for r in valid]
    totals=[]
    for group in groups.values():
        if len(group)==24 and all(r[4] for r in group):
            totals.append(abs(sum(r[3] for r in group)-sum(r[2] for r in group)))
    return {"result_kind":"synthetic_engineering_check_not_research_accuracy","unit":"fixture_units_not_observed_kWh","rows":len(rows),"valid_rows":len(valid),"origins":len(groups),"coverage":len(valid)/len(rows),"mae":sum(abs(e) for e in errors)/len(errors),"rmse":math.sqrt(sum(e*e for e in errors)/len(errors)),"complete_24h_origins":len(totals),"total_mae_by_origin":sum(totals)/len(totals) if totals else None}
def main():
    p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    result=score_file(a.input);out=Path(a.output)
    with out.open("x",encoding="utf-8") as f:f.write(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"status":"passed","rows_scored":result["rows"],"result_kind":result["result_kind"]}))
if __name__=="__main__":main()
