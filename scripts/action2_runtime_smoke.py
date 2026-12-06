"""Action2 synthetic runtime acceptance; no public dataset or research score."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for key,value in {"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","MKL_NUM_THREADS":"2","XDG_CACHE_HOME":str(ROOT/".cache"),"CUDA_CACHE_PATH":str(ROOT/".cache/cuda"),"TORCH_HOME":str(ROOT/".cache/torch")}.items():os.environ[key]=value
import argparse,csv,datetime,hashlib,json,math,random,subprocess,sys,time,traceback
import numpy as np
import torch
from sklearn.linear_model import Ridge
def integrate_complete_hour(values):
    if len(values)!=60 or any(v is None or not math.isfinite(float(v)) for v in values):
        raise ValueError("A complete finite 60-minute fixture is required")
    return sum(float(v) for v in values)/60
def reference_metrics(truth,pred):
    y=np.asarray(truth,dtype=np.float64);p=np.asarray(pred,dtype=np.float64)
    if y.shape!=p.shape or y.ndim!=2 or not y.size or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Finite matching two-dimensional arrays required")
    e=p-y
    return {"mae":float(np.abs(e).mean()),"rmse":float(np.sqrt(np.square(e).mean())),"total_mae_by_origin":float(np.abs(p.sum(axis=1)-y.sum(axis=1)).mean())}
def assert_targets_within(origins,horizon,start,end):
    for origin in origins:
        if origin+1<start or origin+horizon>end:raise ValueError("Target window crosses split boundary")
class TinyLSTM(torch.nn.Module):
    def __init__(self,hidden,horizon):
        super().__init__();self.rnn=torch.nn.LSTM(1,hidden,batch_first=True);self.head=torch.nn.Linear(hidden,horizon)
    def forward(self,x):
        sequence,_=self.rnn(x);return self.head(sequence[:,-1,:])
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write_json(path,value):path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def verify_existing(run):
    run=Path(run).resolve()
    if not run.is_relative_to((ROOT/"runs").resolve()):raise ValueError("Run path outside workspace")
    result=json.loads((run/"result.json").read_text())
    manifest=json.loads((run/"artifact_manifest.json").read_text())
    for item in manifest["files"]:
        if digest(run/item["path"])!=item["sha256"]:raise ValueError("Artifact hash mismatch")
    config=json.loads((run/"config.json").read_text())
    torch.manual_seed(config["seed"]);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    arrays=np.load(run/"synthetic_arrays.npz",allow_pickle=False)
    device=torch.device("cuda:0")
    model=TinyLSTM(config["hidden_size"],config["horizon"]).to(device)
    model.load_state_dict(torch.load(run/"model_state.pt",map_location=device,weights_only=True));model.eval()
    with torch.no_grad():fresh=model(torch.from_numpy(arrays["check_x"]).to(device)).cpu().numpy()
    with (run/"predictions.csv").open(newline="",encoding="utf-8") as f:rows=list(csv.DictReader(f))
    stored=np.array([float(x["y_pred"]) for x in rows]).reshape(config["check_samples"],config["horizon"])
    difference=float(np.max(np.abs(fresh-stored)))
    if not np.allclose(fresh,stored,rtol=1e-5,atol=1e-6):raise ValueError("Fresh-process reload prediction mismatch")
    proof={"status":"passed","verification_kind":"fresh_process_cuda_checkpoint_reload","at_utc":now(),"max_abs_difference":difference,"weights_only_load":True,"synthetic_only":True}
    with (run/"fresh_process_reload.json").open("x",encoding="utf-8") as f:f.write(json.dumps(proof,indent=2)+"\n")
    result["fresh_process_reload_verified"]=True;result["fresh_process_reload"]=proof
    write_json(run/"result.json",result)
    print(json.dumps({"status":"passed","run_id":result["run_id"],"fresh_process_reload":proof}))
def execute():
    if os.name!="posix":
        raise RuntimeError("Run only in the verified AutoDL workspace")
    config=json.loads((ROOT/"configs/action2_smoke.json").read_text())
    if config["purpose"]!="synthetic_environment_acceptance_only":raise ValueError("Unexpected smoke purpose")
    run_id="action2_synthetic_smoke_"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run=ROOT/"runs"/run_id;run.mkdir()
    started=time.perf_counter()
    result={"run_id":run_id,"status":"running","started_at_utc":now(),"purpose":config["purpose"],"real_dataset_used":False,"research_accuracy_result":False,"protocol_frozen":False,"fresh_process_reload_verified":False}
    write_json(run/"result.json",result);write_json(run/"config.json",config)
    def log(message):
        with (run/"stdout.log").open("a",encoding="utf-8") as f:f.write(now()+" "+message+"\n")
    try:
        random.seed(config["seed"]);np.random.seed(config["seed"]);torch.manual_seed(config["seed"])
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        gpu=subprocess.run(["nvidia-smi","--query-gpu=name,memory.used,utilization.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True,check=True,timeout=20)
        parts=[x.strip() for x in gpu.stdout.strip().split(",")]
        if len(parts)!=3 or "V100" not in parts[0] or float(parts[1])>1024 or float(parts[2])>20:
            raise RuntimeError("Unexpected or busy GPU; no other process will be stopped")
        if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
        torch.cuda.manual_seed_all(config["seed"]);device=torch.device("cuda:0")
        rng=np.random.default_rng(config["seed"]);n=config["fit_samples"]+config["check_samples"]
        x=rng.uniform(0.1,2.0,size=(n,config["lookback"],1)).astype(np.float32)
        y=(0.7*x[:,-24:,0]+0.3*x[:,-48:-24,0]).astype(np.float32)
        fit_x=x[:config["fit_samples"]];fit_y=y[:config["fit_samples"]]
        check_x=x[config["fit_samples"]:];check_y=y[config["fit_samples"]:]
        np.savez_compressed(run/"synthetic_arrays.npz",fit_x=fit_x,fit_y=fit_y,check_x=check_x,check_y=check_y)
        write_json(run/"synthetic_data_manifest.json",{"data_kind":"synthetic_fixture","unit":"fixture_units_not_observed_kWh","seed":config["seed"],"generator":"uniform inputs; target=0.7*last24+0.3*preceding24","lookback":config["lookback"],"horizon":config["horizon"],"fit_samples":len(fit_x),"check_samples":len(check_x),"actual_dataset_downloaded":False})
        ridge=Ridge(alpha=1.0).fit(fit_x.reshape(len(fit_x),-1),fit_y)
        ridge_pred=ridge.predict(check_x.reshape(len(check_x),-1))
        if ridge_pred.shape!=check_y.shape or not np.isfinite(ridge_pred).all():raise RuntimeError("Ridge multioutput compatibility check failed")
        model=TinyLSTM(config["hidden_size"],config["horizon"]).to(device);model.train()
        optimizer=torch.optim.Adam(model.parameters(),lr=config["learning_rate"]);loss_fn=torch.nn.MSELoss()
        before=[p.detach().clone() for p in model.parameters()]
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();train_start=time.perf_counter();losses=[]
        for step in range(config["steps"]):
            start=(step*config["batch_size"])%len(fit_x);end=start+config["batch_size"]
            bx=torch.from_numpy(fit_x[start:end]).to(device);by=torch.from_numpy(fit_y[start:end]).to(device)
            optimizer.zero_grad(set_to_none=True);prediction=model(bx)
            if prediction.shape!=by.shape:raise RuntimeError("Output shape mismatch")
            loss=loss_fn(prediction,by)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite loss")
            loss.backward()
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            if not grads or not all(bool(torch.isfinite(g).all()) for g in grads) or sum(float(g.abs().sum()) for g in grads)<=0:raise RuntimeError("Gradient check failed")
            optimizer.step();losses.append(float(loss.detach()));log("synthetic_step="+str(step)+" finite_loss="+str(losses[-1]))
        torch.cuda.synchronize();train_seconds=time.perf_counter()-train_start
        change=sum(float((p-b).abs().sum()) for p,b in zip(model.parameters(),before))
        if change<=0:raise RuntimeError("Parameters did not change")
        model.eval()
        with torch.no_grad():pred=model(torch.from_numpy(check_x).to(device)).cpu().numpy()
        if pred.shape!=(config["check_samples"],config["horizon"]) or not np.isfinite(pred).all():raise RuntimeError("Prediction check failed")
        torch.save(model.state_dict(),run/"model_state.pt")
        reloaded=TinyLSTM(config["hidden_size"],config["horizon"]).to(device)
        reloaded.load_state_dict(torch.load(run/"model_state.pt",map_location=device,weights_only=True));reloaded.eval()
        with torch.no_grad():again=reloaded(torch.from_numpy(check_x).to(device)).cpu().numpy()
        if not np.allclose(pred,again,rtol=1e-5,atol=1e-6):raise RuntimeError("Same-process checkpoint reload mismatch")
        with (run/"predictions.csv").open("x",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=["origin_index","horizon","y_true","y_pred","valid_mask","data_kind","unit"]);writer.writeheader()
            for origin in range(config["check_samples"]):
                for h in range(config["horizon"]):
                    writer.writerow({"origin_index":origin,"horizon":h+1,"y_true":float(check_y[origin,h]),"y_pred":float(pred[origin,h]),"valid_mask":1,"data_kind":"synthetic_fixture","unit":"fixture_units_not_observed_kWh"})
        own=reference_metrics(check_y,pred);write_json(run/"metrics_reference.json",{"result_kind":"synthetic_engineering_check_not_research_accuracy",**own})
        scored=subprocess.run([sys.executable,"-B",str(ROOT/"scripts/score_smoke_predictions.py"),"--input",str(run/"predictions.csv"),"--output",str(run/"metrics_independent.json")],capture_output=True,text=True,timeout=60)
        (run/"scorer.log").write_text(scored.stdout+"\n"+scored.stderr,encoding="utf-8")
        if scored.returncode:raise RuntimeError("Independent scorer process failed")
        independent=json.loads((run/"metrics_independent.json").read_text())
        if any(not math.isclose(own[k],independent[k],rel_tol=1e-8,abs_tol=1e-8) for k in own):raise RuntimeError("Independent scoring mismatch")
        wall=time.perf_counter()-started
        cost={"status":"measurement_recorded_price_unknown","wall_seconds":round(wall,6),"cuda_training_wall_seconds":round(train_seconds,6),"cuda_compute_wall_hours":train_seconds/3600,"actual_billed_instance_hours":None,"unit_price":None,"actual_billed_cost":None,"note":"Compute timing is not billed instance uptime"}
        write_json(run/"cost.json",cost)
        code_paths=["scripts/action2_runtime_smoke.py","scripts/score_smoke_predictions.py","tests/test_action2_acceptance.py","configs/action2_smoke.json","configs/requirements.action2.in","configs/constraints.action2.base.txt"]
        write_json(run/"code_manifest.json",{"git_commit":None,"files":[{"path":p,"sha256":digest(ROOT/p)} for p in code_paths]})
        write_json(run/"environment.json",{"python":sys.version,"python_executable":sys.executable,"torch":str(torch.__version__),"cuda_runtime":torch.version.cuda,"numpy":np.__version__,"device":torch.cuda.get_device_name(0),"dtype":"float32","gpu_state_before":gpu.stdout.strip(),"base_inherited":True})
        result.update({"status":"passed","completed_at_utc":now(),"steps":config["steps"],"batch_size":config["batch_size"],"lookback":config["lookback"],"horizon":config["horizon"],"parameters":sum(p.numel() for p in model.parameters()),"dtype":"float32","cuda_training_wall_seconds":round(train_seconds,6),"wall_seconds":round(wall,6),"peak_torch_allocated_bytes":torch.cuda.max_memory_allocated(),"parameter_change_l1":change,"finite_gradients_verified":True,"same_process_reload_verified":True,"independent_scoring_verified":True,"prediction_rows":independent["rows"],"ridge_multioutput_check_passed":True,"arbitrary_fixture_losses":losses,"cost":cost})
        write_json(run/"result.json",result)
        excluded={"artifact_manifest.json","result.json","fresh_process_reload.json"}
        write_json(run/"artifact_manifest.json",{"self_and_mutable_results_excluded":sorted(excluded),"files":[{"path":p.name,"sha256":digest(p),"bytes":p.stat().st_size} for p in sorted(run.iterdir()) if p.is_file() and p.name not in excluded]})
        print(json.dumps({"status":"passed","run_id":run_id,"result":result},ensure_ascii=True))
    except Exception as e:
        result.update({"status":"failed","failed_at_utc":now(),"error":type(e).__name__+": "+str(e),"wall_seconds":time.perf_counter()-started})
        write_json(run/"result.json",result);(run/"failure.log").write_text(traceback.format_exc(),encoding="utf-8");raise
def main():
    p=argparse.ArgumentParser();p.add_argument("--verify-run");a=p.parse_args()
    if a.verify_run:verify_existing(a.verify_run)
    else:execute()
if __name__=="__main__":main()
