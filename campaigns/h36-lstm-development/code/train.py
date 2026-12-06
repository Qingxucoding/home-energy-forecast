"""Fit identical small LSTMs with direct or total-and-shares outputs."""

import argparse
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import ARMS, CAMPAIGN, ROOT, digest, event, now, protocol, read, verify, write


class LoadLSTM(nn.Module):
    def __init__(self, kind, hidden):
        super().__init__()
        self.encoder = nn.LSTM(24, hidden, batch_first=True)
        self.hourly = nn.Linear(hidden + 4 + 24, 24)
        with torch.no_grad():
            self.hourly.weight.mul_(0.10)
            self.hourly.bias.zero_()
        self.total = nn.Linear(hidden + 4 + 24, 1) if kind == "factorized" else None
        if self.total is not None:
            nn.init.zeros_(self.total.weight)
            nn.init.zeros_(self.total.bias)
        self.offset = math.log(math.expm1(1.0))

    def forward(self, energy, phase):
        days = energy.reshape(-1, 7, 24)
        hidden, _ = self.encoder(days)
        context = torch.cat((hidden[:, -1], phase, days.mean(dim=1)), dim=1)
        hourly = self.hourly(context)
        if self.total is None:
            issued = F.softplus(hourly + self.offset)
            return issued, issued.sum(dim=1)
        total = 24 * F.softplus(self.total(context).squeeze(-1) + self.offset)
        return total[:, None] * hourly.softmax(dim=1), total


def initialize(device):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1


def tensors(rows, mask, scale, device):
    x = (rows["x"][mask] - scale["mean"]) / scale["std"]
    y = rows["y"][mask] / scale["mean"] if "y" in rows else None

    def convert(value):
        return torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)).to(device)

    return (convert(x), convert(rows["phase"][mask]), convert(y) if y is not None else None)


def fit(kind, seed, train, settings, device, valid=None, epochs=None):
    torch.manual_seed(seed)
    model = LoadLSTM(kind, settings["hidden_size"]).to(device)
    order = torch.Generator(device=device).manual_seed(seed)
    optim = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    x, phase, y = train
    history = []
    start = time.monotonic()
    for _ in range(epochs):
        model.train()
        random_order = torch.randperm(len(x), generator=order, device=device)
        for indices in random_order.split(settings["batch_size"]):
            optim.zero_grad(set_to_none=True)
            prediction, _ = model(x[indices], phase[indices])
            loss = F.l1_loss(prediction, y[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=settings["grad_clip"])
            optim.step()
        if valid is not None:
            model.eval()
            with torch.inference_mode():
                vx, vp, vy = valid
                check, _ = model(vx, vp)
                value = F.l1_loss(check, vy).item()
            assert math.isfinite(value)
            history.append(value)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return model, history, time.monotonic() - start


def checked_inputs(settings, house):
    registered = settings["inputs"][house]
    shard = ROOT / settings["input_campaign"] / registered["input_shard"]
    training = read(verify(shard / "training_commit.json", registered["training_commit"]))
    queries = read(verify(shard / "prediction_commit.json", registered["prediction_commit"]))
    matched = read(verify(shard / "matched_commit.json", registered["matched_commit"]))
    forecast = read(verify(shard / "forecast_plan.json", matched["sha_clock_plan"]))
    members = (
        (f"fits/{house}/rows.npz", training),
        (f"fits/{house}/baseline/scale.json", training),
        (f"predictions/{house}/inputs.npz", queries),
    )
    rows_file, scale_file, query_file = [
        verify(shard / member, registry["files"][member]) for member, registry in members
    ]
    with np.load(rows_file, allow_pickle=False) as saved:
        rows = dict(saved)
    with np.load(query_file, allow_pickle=False) as saved:
        inputs = dict(saved)
    plan = settings["plan"][house]
    bounds = forecast[house]["bounds"]
    assert bounds["start_inclusive"] == plan["bounds"]["start_inclusive"]
    assert bounds["validation_end_exclusive"] == plan["bounds"]["train_end_exclusive"]
    assert bounds["test_end_exclusive"] == plan["bounds"]["validation_end_exclusive"]
    for data, names in ((rows, {"x", "y", "phase", "clocks"}), (inputs, {"x", "phase", "clocks"})):
        assert set(data) == names and len(data["clocks"])
        assert data["x"].shape == (len(data["clocks"]), 168)
        assert data["phase"].shape == (len(data["clocks"]), 4)
        assert all(np.isfinite(data[key]).all() for key in names - {"clocks"})
        times = data["clocks"].astype("datetime64[h]").astype(np.int64)
        assert (np.diff(times) > 0).all()
    assert rows["y"].shape == (len(rows["clocks"]), 24) and (rows["y"] >= 0).all()
    assert len(rows["clocks"]) == plan["valid_origins"]["train"]
    train_clock = rows["clocks"].astype("datetime64[h]")
    forecast_clock = inputs["clocks"].astype("datetime64[h]")
    train_end = np.datetime64(bounds["validation_end_exclusive"], "h")
    inner = np.datetime64(bounds["train_end_exclusive"], "h")
    horizon = np.timedelta64(24, "h")
    assert (train_clock >= np.datetime64(bounds["start_inclusive"], "h")).all()
    assert (train_clock + horizon <= train_end).all()
    assert (forecast_clock >= train_end).all()
    assert (forecast_clock + horizon <= np.datetime64(bounds["test_end_exclusive"], "h")).all()
    assert (forecast_clock.astype(np.int64) % 24 == 0).all()
    early = train_clock + horizon <= inner
    hold = (train_clock >= inner) & (train_clock.astype(np.int64) % 24 == 0)
    assert early.sum() == forecast[house]["valid_origins"]["train"]
    assert hold.sum() == forecast[house]["valid_origins"]["validation"] and hold.sum() >= 30
    scale = read(scale_file)
    for fold, end in (("selection", bounds["train_end_exclusive"]), ("refit", bounds["validation_end_exclusive"])):
        assert scale[fold]["start_inclusive"] == bounds["start_inclusive"] and scale[fold]["end_exclusive"] == end
        assert scale[fold]["mean"] > 0 and scale[fold]["std"] > 0
    return rows, inputs, scale, early, hold, dict(rows=digest(rows_file), scale=digest(scale_file), query=digest(query_file))


def issue(model, data, mean):
    model.eval()
    with torch.inference_mode():
        forecast, mass = model(*data[:2])
    hourly = forecast.cpu().numpy().astype(np.float64) * mean
    total = mass.cpu().numpy().astype(np.float64) * mean
    assert np.isfinite(hourly).all() and (hourly >= 0).all() and (total > 0).all()
    np.testing.assert_allclose(hourly.sum(axis=1), total, atol=3e-7, rtol=3e-7)
    return hourly, total


def synthetic(device, hidden):
    for kind in ARMS:
        torch.manual_seed(19)
        model = LoadLSTM(kind, hidden).to(device)
        energy = torch.ones((9, 168), device=device)
        phase = torch.zeros((9, 4), device=device)
        pred, total = model(energy, phase)
        assert pred.shape == (9, 24) and bool((pred > 0).all())
        torch.testing.assert_close(pred.sum(dim=1), total)
        F.l1_loss(pred, torch.ones_like(pred) * 0.7).backward()
        assert model.hourly.weight.grad is not None
        if model.total is not None:
            assert bool((model.total.weight.grad.abs() > 0).any())
    return {"status": "passed", "device": str(device), "checks": ["positive issue", "daily mass", "gradient"]}


def run(work):
    settings = protocol()
    job = os.environ["SLURM_JOB_ID"]
    device = torch.device("cuda", 0)
    initialize(device)
    work.mkdir()
    (work / "predictions").mkdir()
    (work / "weights").mkdir()
    write(work / "environment.json", {
        "job_id": job, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device), "numpy": np.__version__,
        "deterministic": True, "tf32": False, "synthetic": synthetic(device, settings["model"]["hidden_size"]),
    })
    log = work / "events.jsonl"
    event(log, "training_started", job_id=job, scope="existing_development_panels", independent_scores=0)
    files = {}
    engineering = {}
    fit_total = 0
    options = settings["model"]
    for house in settings["plan"]:
        rows, inputs, scales, early, hold, source = checked_inputs(settings, house)
        aligned = np.ones(len(rows["clocks"]), dtype=bool)
        selection_data = tensors(rows, early, scales["selection"], device)
        selection_valid = tensors(rows, hold, scales["selection"], device)
        refit_data = tensors(rows, aligned, scales["refit"], device)
        prediction_data = tensors(inputs, slice(None), scales["refit"], device)
        trace = {}
        outputs = {"clocks": inputs["clocks"]}
        for kind in ARMS:
            outputs[kind] = []
            outputs[kind + "_mass"] = []
            for seed in settings["seeds"]:
                first_model, history, selection_seconds = fit(
                    kind, seed, selection_data, options, device, valid=selection_valid, epochs=options["epochs"]
                )
                del first_model
                best_epoch = int(np.argmin(history)) + 1
                model, _, train_seconds = fit(kind, seed, refit_data, options, device, epochs=best_epoch)
                issued, total = issue(model, prediction_data, scales["refit"]["mean"])
                outputs[kind].append(issued)
                outputs[kind + "_mass"].append(total)
                weight_path = work / "weights" / f"{house}_{kind}_{seed}.pt"
                weights = {name: value.cpu() for name, value in model.state_dict().items()}
                with weight_path.open("xb") as stream:
                    torch.save(weights, stream)
                restored = LoadLSTM(kind, options["hidden_size"]).to(device)
                restored.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
                replay, replay_total = issue(restored, prediction_data, scales["refit"]["mean"])
                np.testing.assert_array_equal(replay, issued)
                np.testing.assert_array_equal(replay_total, total)
                files[weight_path.relative_to(work).as_posix()] = digest(weight_path)
                row = dict(epochs=best_epoch, selection_mae_kwh=(np.asarray(history) * scales["selection"]["mean"]).tolist(),
                           fit_seconds=selection_seconds + train_seconds, refit_seconds=train_seconds,
                           parameters=sum(value.numel() for value in model.parameters()), job_id=job)
                trace[f"{kind}_{seed}"] = row
                fit_total += 2
                event(log, "paired_fits_completed", home=house, arm=kind, seed=seed, **row)
        out = work / "predictions" / f"{house}.npz"
        with out.open("xb") as stream:
            np.savez_compressed(stream, **outputs)
        files[out.relative_to(work).as_posix()] = digest(out)
        engineering[house] = dict(
            early_windows=int(early.sum()), selection_origins=int(hold.sum()), refit_windows=int(aligned.sum()),
            issued_origins=len(inputs["clocks"]), source=source, fits=trace,
        )
        print(f"{house} fitted and replayed, {fit_total} fits complete", flush=True)
    assert fit_total == settings["expected_fits"]
    write(work / "training.json", dict(completed_utc=now(), fits=fit_total, houses=engineering))
    files["training.json"] = digest(work / "training.json")
    files["environment.json"] = digest(work / "environment.json")
    write(work / "prediction_commit.json", dict(
        utc=now(), job_id=job, protocol_sha256=digest(CAMPAIGN / "protocol_v1.json"),
        files=files, independent_scores=0, completed_fits=fit_total,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("synthetic", "train"))
    parser.add_argument("--work", type=Path)
    options = parser.parse_args()
    if options.command == "synthetic":
        device = torch.device("cpu")
        initialize(device)
        print(synthetic(device, 48), flush=True)
    else:
        run(options.work)

