"""Prepare and score the prospective eight-home H36 comparison."""

import argparse
import importlib
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

CAMPAIGN = Path(__file__).resolve().parents[1]
ROOT = CAMPAIGN.parents[1]
DEVELOPMENT = ROOT / "campaigns/20261204_topic7_lstm_output_head_dev_80"
sys.path.insert(0, str(DEVELOPMENT / "code"))
from common import ARMS, digest, event, now, read, verify, write
from train import fit, initialize, issue, synthetic, tensors, LoadLSTM
from evaluate import MATCHED, MODELS, SCOPES, compare, metric, paired


def registered():
    manifest = read(CAMPAIGN / "registration.json")
    for member, checksum in manifest["files"].items():
        verify(CAMPAIGN / member, checksum)
    settings = read(CAMPAIGN / "protocol_v1.json")
    for member, checksum in settings["source_commitments"].items():
        verify(ROOT / member, checksum)
    activate = read(CAMPAIGN / "activation.json")
    assert activate["households"] == settings["households"] == list(settings["plan"])
    assert activate["prototype_score_limit"] == 1
    assert activate["protocol_sha256"] == digest(CAMPAIGN / "protocol_v1.json")
    assert settings["stage"] == "independent" and len(set(settings["households"])) == 8
    assert not set(settings["households"]) & set(settings["excluded"])
    return settings


def h33_code(settings, work):
    runner_folder = ROOT / settings["h33_runner"]
    sys.path.insert(0, str(runner_folder.parent))
    runner = importlib.import_module(runner_folder.stem)
    assert Path(runner.__file__).resolve() == runner_folder
    return runner.software(settings, work)


def score_inputs(settings, work, legacy):
    starts = {home: item["bounds"]["test_end_exclusive"] for home, item in settings["plan"].items()}
    frames = legacy.scan(settings, starts)
    for home, frame in frames.items():
        plan = settings["plan"][home]
        bounds = plan["bounds"]
        windows, _, expected = legacy.prep.build_windows(frame, bounds)
        clock = windows["test"].origin_source_clock.to_numpy(dtype="U19")
        assert expected["test"]["valid_origins"] == len(clock) == plan["valid_origins"]["test"]
        _, truth = legacy.prep.materialize_energy(frame, windows["test"].origin_pos.to_numpy(int))
        days = clock.astype("datetime64[D]").astype(np.int64)
        start = int(np.datetime64(bounds["validation_end_exclusive"], "D").astype(np.int64))
        stop = int(np.datetime64(bounds["test_end_exclusive"], "D").astype(np.int64))
        thirds = (days - start) * 3 // (stop - start)
        assert sorted(set(thirds)) == [0, 1, 2]
        with np.load(work / "issued" / f"{home}.npz", allow_pickle=False) as archive:
            issued = dict(archive)
        match = np.searchsorted(issued["clocks"], clock)
        assert (match < len(issued["clocks"])).all()
        np.testing.assert_array_equal(issued["clocks"][match], clock)
        record = dict(y=truth, days=days, third=thirds, reference=issued["reference"][match])
        record.update({arm: issued[arm][:, match] for arm in ("h33", *ARMS)})
        yield home, record


def prepare(settings, work):
    assert "SLURM_JOB_ID" in os.environ
    assert not (CAMPAIGN / "scoring_intent.json").exists()
    work.mkdir()
    for folder in ("analysis", "issued", "neural"):
        (work / folder).mkdir()
    legacy, release, guard, head, bounded, _ = h33_code(settings, work)
    job = os.environ["SLURM_JOB_ID"]
    event(work / "events.jsonl", "pretest_fit_and_lag_only_prediction_started", job_id=job, target_scores=0)
    fit_cutoffs = {home: item["bounds"]["validation_end_exclusive"] for home, item in settings["plan"].items()}
    historical = legacy.scan(settings, fit_cutoffs)
    scan_source = legacy.scan

    def historical_only(request, cutoffs):
        assert cutoffs == fit_cutoffs and request["households"] == settings["households"]
        return historical

    legacy.scan = historical_only
    release.train(settings, legacy, head, first_only=True)
    release.train(settings, legacy, head, first_only=False)
    legacy.scan = scan_source
    release.predict(settings, legacy, head, bounded)
    fit_receipt = legacy.verify_receipt("training_commit.json")
    forecast_receipt = legacy.verify_receipt("prediction_commit.json")
    device = torch.device("cuda", 0)
    initialize(device)
    gpu = {
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
        "synthetic": synthetic(device, settings["model"]["hidden_size"]), "tf32": False,
    }
    records = {}
    files = {}
    options = settings["model"]
    for home, plan in settings["plan"].items():
        bounds = plan["bounds"]
        fold = work / "fits" / home
        query = work / "predictions" / home
        with np.load(fold / "rows.npz", allow_pickle=False) as data:
            rows = dict(data)
        with np.load(query / "inputs.npz", allow_pickle=False) as data:
            inputs = dict(data)
        label = rows["clocks"].astype("datetime64[h]")
        issue_label = inputs["clocks"].astype("datetime64[h]")
        cutoff = np.datetime64(bounds["validation_end_exclusive"], "h")
        select_day = cutoff - np.timedelta64(settings["inner_selection_days"], "D")
        horizon = np.timedelta64(24, "h")
        assert len(label) and (label + horizon <= cutoff).all()
        assert (np.diff(label) > np.timedelta64(0, "h")).all()
        assert (issue_label >= cutoff).all()
        assert (issue_label + horizon <= np.datetime64(bounds["test_end_exclusive"], "h")).all()
        assert (issue_label.astype(np.int64) % 24 == 0).all()
        assert (np.diff(issue_label) > np.timedelta64(0, "h")).all()
        assert len(issue_label) >= plan["valid_origins"]["test"]
        early = label + horizon <= select_day
        validation = (label >= select_day) & (label.astype(np.int64) % 24 == 0)
        assert early.sum() >= 2500 and validation.sum() >= 30
        frame = historical[home]
        start = bounds["start_inclusive"]
        select_end = str(pd.Timestamp(select_day).isoformat(timespec="seconds"))
        early_scale = legacy.prep.fit_scale(frame, start, select_end).to_dict()
        final_scale = read(fold / "baseline" / "scale.json")["refit"]
        assert final_scale["end_exclusive"] == bounds["validation_end_exclusive"]
        assert final_scale["mean"] > 0 and early_scale["mean"] > 0
        selection_data = tensors(rows, early, early_scale, device)
        selection_valid = tensors(rows, validation, early_scale, device)
        fit_data = tensors(rows, slice(None), final_scale, device)
        prediction_data = tensors(inputs, slice(None), final_scale, device)
        reference = np.load(query / "reference.npy", allow_pickle=False)
        assert reference.shape == (len(issue_label), 24) and np.isfinite(reference).all()
        output = {"clocks": inputs["clocks"], "reference": reference}
        controls = []
        for seed in settings["seeds"]:
            with np.load(query / f"s{seed}.npz", allow_pickle=False) as data:
                h23 = data["h23"]
            mixed = 0.8 * h23 + 0.2 * guard.map_shape(reference, h23.sum(axis=1))
            np.testing.assert_allclose(mixed.sum(axis=1), h23.sum(axis=1), rtol=0, atol=2e-10)
            controls.append(mixed)
        output["h33"] = np.stack(controls)
        trace = {}
        for arm in ARMS:
            guesses, masses = [], []
            for seed in settings["seeds"]:
                _, losses, selection_seconds = fit(arm, seed, selection_data, options, device,
                                                  valid=selection_valid, epochs=options["epochs"])
                chosen = int(np.argmin(losses)) + 1
                model, _, refit_seconds = fit(arm, seed, fit_data, options, device, epochs=chosen)
                prediction, mass = issue(model, prediction_data, final_scale["mean"])
                path = work / "neural" / f"{home}_{arm}_{seed}.pt"
                with path.open("xb") as stream:
                    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, stream)
                restored = LoadLSTM(arm, options["hidden_size"]).to(device)
                restored.load_state_dict(torch.load(path, weights_only=True))
                replay, replay_mass = issue(restored, prediction_data, final_scale["mean"])
                np.testing.assert_array_equal(replay, prediction)
                np.testing.assert_array_equal(replay_mass, mass)
                files[path.relative_to(work).as_posix()] = digest(path)
                guesses.append(prediction)
                masses.append(mass)
                trace[f"{arm}_{seed}"] = {
                    "epochs": chosen, "inner_hourly_mae_kwh": (np.asarray(losses) * early_scale["mean"]).tolist(),
                    "seconds": selection_seconds + refit_seconds,
                    "parameters": sum(value.numel() for value in model.parameters()),
                }
            output[arm] = np.stack(guesses)
            output[arm + "_mass"] = np.stack(masses)
        path = work / "issued" / f"{home}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **output)
        files[path.relative_to(work).as_posix()] = digest(path)
        records[home] = dict(early=int(early.sum()), selection=int(validation.sum()), refit=len(label),
                             predictions=len(issue_label), fits=trace, selection_scale=early_scale, refit_scale=final_scale)
        print(f"{home} matched forecasts and replay committed", flush=True)
    trained = dict(h33_baseline_and_tree_fits=fit_receipt["formal_fits"], neural_fits=96, per_home=records, gpu=gpu)
    write(work / "training.json", trained)
    for name in ("training.json", "training_commit.json", "prediction_commit.json"):
        files[name] = digest(work / name)
    write(work / "forecast_commit.json", dict(
        utc=now(), job_id=job, protocol_sha256=digest(CAMPAIGN / "protocol_v1.json"),
        homes=settings["households"], files=files, independent_target_scores=0,
        source_prediction_files=len(forecast_receipt["files"]),
    ))


def checked_forecasts(settings, work):
    lock_file = work / "forecast_commit.json"
    lock = read(lock_file)
    assert lock["protocol_sha256"] == digest(CAMPAIGN / "protocol_v1.json")
    assert lock["homes"] == settings["households"] and lock["independent_target_scores"] == 0
    assert len(lock["files"]) == 8 + 48 + 3
    for member, checksum in lock["files"].items():
        verify(work / member, checksum)
    maximum, changed = 0.0, 0
    for home in settings["households"]:
        with np.load(work / "issued" / f"{home}.npz", allow_pickle=False) as archive:
            n = len(archive["clocks"])
            assert archive["reference"].shape == (n, 24) and np.isfinite(archive["reference"]).all()
            for arm in ("h33", *ARMS):
                values = archive[arm]
                assert values.shape == (3, n, 24) and np.isfinite(values).all() and (values >= 0).all()
                if arm in ARMS:
                    mass = archive[arm + "_mass"]
                    assert mass.shape == values.shape[:2] and (mass > 0).all()
                    np.testing.assert_allclose(mass, values.sum(axis=2), rtol=3e-7, atol=3e-7)
                    maximum = max(maximum, float(np.abs(mass - values.sum(axis=2)).max()))
            changed += int(not np.array_equal(archive["direct"], archive["factorized"]))
    assert changed == 8
    return lock, dict(max_mass_gap_kwh=maximum, output_changed_homes=changed, passed=True)


def summary(settings, scores, mechanism):
    houses = {}
    for home, record in scores.items():
        dates, target, thirds = (record[key] for key in ("days", "y", "third"))
        predictions = {arm: record[arm] for arm in MODELS}
        predictions["reference"] = np.broadcast_to(predictions["reference"], (3, len(target), 24))
        masks = [np.ones(len(dates), dtype=bool), *(thirds == index for index in range(3))]
        if any(not selected.any() for selected in masks):
            raise ValueError(f"Missing temporal third for {home}")
        houses[home] = dict(
            origins=len(dates), days=dates,
            scores={scope: {arm: metric(value[:, selected], target[selected]).tolist()
                            for arm, value in predictions.items()}
                    for scope, selected in zip(SCOPES, masks, strict=True)},
            daily_hourly_mae={arm: np.abs(value - target).mean(axis=(0, 2)) for arm, value in predictions.items()},
            horizon_mae_kwh={arm: np.abs(value - target).mean(axis=(0, 1)).tolist() for arm, value in predictions.items()},
        )
    comparisons = {}
    for arm, base in MATCHED:
        points = compare(houses, houses, arm, base)
        comparisons[f"{arm}_vs_{base}"] = dict(
            mean=points.mean(axis=0).tolist(), by_house=dict(zip(houses, points.tolist(), strict=True)),
            worst_home_hourly=float(points[:, 0].min()),
            last_third_hourly=float(compare(houses, houses, arm, base, "last")[:, 0].mean()),
            paired_hourly_ci95=paired(houses, settings, arm, base),
        )
    candidate = comparisons["factorized_vs_reference"]
    incumbent = comparisons["factorized_vs_h33"]
    direct = comparisons["factorized_vs_direct"]
    a, b, c = candidate["mean"]
    threshold = settings["gates"]
    checks = dict(
        hourly=a >= threshold["hourly_min"], rmse=b >= -threshold["rmse_max_degradation"],
        daily=c >= -threshold["daily_max_degradation"], worst=candidate["worst_home_hourly"] >= -threshold["worst_max_degradation"],
        tail=candidate["last_third_hourly"] >= threshold["tail_min"], mechanism=mechanism["passed"],
        paired_vs_218=candidate["paired_hourly_ci95"]["7"][0] > 0,
        paired_vs_h33=incumbent["paired_hourly_ci95"]["7"][0] > 0,
        positive_vs_direct=direct["mean"][0] > 0,
    )
    absolute = {arm: np.mean([house["scores"]["overall"][arm] for house in houses.values()], axis=(0, 1)).tolist()
                for arm in MODELS}
    return dict(
        scope="independent", origins=sum(row["origins"] for row in houses.values()), independent_scores=1,
        absolute=absolute, comparisons=comparisons, mechanism=mechanism, checks=checks, independent_pass=all(checks.values()),
        leave_one_out_vs_218={omit: float(np.mean([values[0] for home, values in candidate["by_house"].items() if home != omit]))
                              for omit in houses},
        houses={home: {k: v for k, v in row.items() if k in ("origins", "scores", "horizon_mae_kwh")}
                for home, row in houses.items()},
    )


def score(settings, work):
    lock, mechanism = checked_forecasts(settings, work)
    intent = read(CAMPAIGN / "scoring_intent.json")
    assert intent["job_id"] == os.environ["SLURM_JOB_ID"]
    assert intent["protocol_sha256"] == lock["protocol_sha256"]
    assert intent["forecast_sha256"] == digest(work / "forecast_commit.json")
    assert intent["households"] == settings["households"]
    destination = CAMPAIGN / "score"
    destination.mkdir()
    write(destination / "target_access.json", dict(
        utc=now(), job_id=intent["job_id"], households=settings["households"], permanently_exposed=True, score_attempt=1,
    ))
    legacy, _, _, _, _, _ = h33_code(settings, work)
    scores, committed = {}, {}
    for home, record in score_inputs(settings, work, legacy):
        path = destination / f"{home}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **record)
        committed[path.name] = digest(path)
        scores[home] = record
    write(destination / "score_commit.json", {
        "files": committed, "forecast_commit": intent["forecast_sha256"],
        "target_access_sha256": digest(destination / "target_access.json"),
    })
    write(destination / "result.json", summary(settings, scores, mechanism))
    outcome = read(destination / "result.json")
    print({key: outcome[key] for key in ("origins", "independent_pass", "checks")}, flush=True)


def replay(settings, work, output):
    lock, mechanism = checked_forecasts(settings, work)
    destination = CAMPAIGN / "score"
    commit = read(destination / "score_commit.json")
    assert commit["forecast_commit"] == digest(work / "forecast_commit.json")
    verify(destination / "target_access.json", commit["target_access_sha256"])
    saved = {}
    for home in settings["households"]:
        path = verify(destination / f"{home}.npz", commit["files"][f"{home}.npz"])
        with np.load(path, allow_pickle=False) as archive:
            saved[home] = dict(archive)
        n = settings["plan"][home]["valid_origins"]["test"]
        assert len(saved[home]["days"]) == n
        with np.load(work / "issued" / f"{home}.npz", allow_pickle=False) as issued:
            idx = np.searchsorted(issued["clocks"].astype("datetime64[D]").astype(np.int64), saved[home]["days"])
            np.testing.assert_array_equal(issued["clocks"][idx].astype("datetime64[D]").astype(np.int64), saved[home]["days"])
            for arm in MODELS:
                aligned = issued[arm][idx] if arm == "reference" else issued[arm][:, idx]
                np.testing.assert_array_equal(saved[home][arm], aligned)
    write(output, summary(settings, saved, mechanism))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "validate", "score", "replay"))
    parser.add_argument("--attempt", default="prep_a01", choices=("prep_a01", "prep_a02"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plan = registered()
    directory = CAMPAIGN / args.attempt
    if args.action == "prepare":
        prepare(plan, directory)
    elif args.action == "validate":
        print(checked_forecasts(plan, directory)[1], flush=True)
    elif args.action == "score":
        score(plan, directory)
    else:
        replay(plan, directory, args.output)

