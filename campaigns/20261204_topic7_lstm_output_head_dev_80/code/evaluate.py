"""Evaluate locked H36 forecasts on the previously exposed development panels."""

import argparse
from pathlib import Path

import numpy as np

from common import ARMS, CAMPAIGN, bound_archives, control_path, digest, event, protocol, read, verify, write

MODELS = ("reference", "h33", *ARMS)
SCOPES = ("overall", "first", "middle", "last")
MATCHED = (("direct", "reference"), ("factorized", "reference"), ("h33", "reference"),
           ("factorized", "direct"), ("direct", "h33"), ("factorized", "h33"))


def metric(prediction, target):
    error = prediction - target
    return np.stack((
        np.abs(error).mean(axis=(1, 2)),
        np.sqrt((error ** 2).mean(axis=(1, 2))),
        np.abs(error.sum(axis=2)).mean(axis=1),
    ), axis=1)


def read_pairs(settings, work):
    commit = read(work / "prediction_commit.json")
    assert commit["protocol_sha256"] == digest(CAMPAIGN / "protocol_v1.json")
    assert commit["completed_fits"] == settings["expected_fits"] and commit["independent_scores"] == 0
    assert len(commit["files"]) == 16 + 96 + 2
    for path, checksum in commit["files"].items():
        verify(work / path, checksum)
    if (work / "events.jsonl").exists():
        event(work / "events.jsonl", "archived_development_truth_access", independent_scores=0)
    controls = bound_archives(settings)
    houses = {}
    max_mass = 0.0
    changed = 0
    for home, record in settings["plan"].items():
        path = control_path(settings, controls, home)
        with np.load(path, allow_pickle=False) as saved:
            target, dates, third, reference, h33 = (saved[key] for key in ("y", "days", "third", "reference", "fixed20"))
        n = record["valid_origins"]["validation"]
        assert dates.shape == (n,) and target.shape == (n, 24)
        np.testing.assert_array_equal(np.sort(np.unique(third)), [0, 1, 2])
        with np.load(work / "predictions" / f"{home}.npz", allow_pickle=False) as saved:
            issue = dict(saved)
        clocks = issue["clocks"].astype("datetime64[D]").astype(np.int64)
        match = np.searchsorted(clocks, dates)
        assert (match < len(clocks)).all()
        np.testing.assert_array_equal(clocks[match], dates)
        preds = dict(reference=np.broadcast_to(reference, (3, n, 24)), h33=h33)
        for arm in ARMS:
            pred = issue[arm]
            mass = issue[arm + "_mass"]
            assert pred.shape == (3, len(clocks), 24) and mass.shape == (3, len(clocks))
            assert np.isfinite(pred).all() and (pred >= 0).all() and (mass > 0).all()
            gap = np.abs(pred.sum(axis=2) - mass)
            max_mass = max(max_mass, float(gap.max()))
            np.testing.assert_allclose(pred.sum(axis=2), mass, atol=3e-7, rtol=3e-7)
            preds[arm] = pred[:, match]
        changed += int(not np.array_equal(preds["direct"], preds["factorized"]))
        assert all(arr.shape == (3, n, 24) for arr in preds.values())
        error = {key: np.abs(pred - target) for key, pred in preds.items()}
        masks = [np.ones(n, dtype=bool), *(third == index for index in range(3))]
        scores = {scope: {key: metric(pred[:, mask], target[mask]).tolist() for key, pred in preds.items()}
                  for scope, mask in zip(SCOPES, masks, strict=True)}
        houses[home] = dict(origins=n, days=dates, scores=scores,
                            daily_hourly_mae={key: arr.mean(axis=(0, 2)) for key, arr in error.items()},
                            horizon_mae_kwh={key: arr.mean(axis=(0, 1)).tolist() for key, arr in error.items()})
    assert sum(record["origins"] for record in houses.values()) == 2475
    return houses, dict(max_mass_gap_kwh=max_mass, homes_where_outputs_changed=changed, passed=changed == 16)


def compare(houses, home_ids, arm, ref, scope="overall"):
    scores = [houses[home]["scores"][scope] for home in home_ids]
    left = np.stack([np.mean(row[arm], axis=0) for row in scores])
    right = np.stack([np.mean(row[ref], axis=0) for row in scores])
    assert (right > 0).all()
    return 1 - left / right


def paired(houses, settings, arm, ref):
    setup = settings["bootstrap"]
    result = {}
    axes = []
    for panel in settings["panels"]:
        minimum = min(houses[home]["days"][0] for home in panel)
        maximum = max(houses[home]["days"][-1] for home in panel)
        length = int(maximum - minimum + 1)
        axes.append((minimum, length, panel))
    for block in setup["days"]:
        rng = np.random.default_rng(setup["seed"])
        draws = []
        while len(draws) < setup["draws"]:
            contrasts = []
            for minimum, length, panel in axes:
                starts = rng.integers(0, length - block + 1, size=(length + block - 1) // block)
                support = np.bincount((starts[:, None] + np.arange(block)).ravel()[:length], minlength=length)
                for home in panel:
                    rec = houses[home]
                    weights = support[rec["days"] - minimum]
                    denominator = weights @ rec["daily_hourly_mae"][ref]
                    if denominator > 0:
                        contrasts.append(1 - (weights @ rec["daily_hourly_mae"][arm]) / denominator)
            if len(contrasts) == len(houses):
                draws.append(np.mean(contrasts))
        result[str(block)] = np.quantile(draws, (0.025, 0.975)).tolist()
    return result


def summarize(settings, houses, mechanism, job):
    comparisons = {}
    for arm, ref in MATCHED:
        observed = compare(houses, houses, arm, ref)
        tail = compare(houses, houses, arm, ref, "last")
        comparisons[f"{arm}_vs_{ref}"] = dict(
            mean=observed.mean(axis=0).tolist(), worst_home_hourly=float(observed[:, 0].min()),
            last_third_hourly=float(tail[:, 0].mean()),
            by_panel=[compare(houses, panel, arm, ref).mean(axis=0).tolist() for panel in settings["panels"]],
            by_house=dict(zip(houses, observed.tolist(), strict=True)),
            paired_hourly_ci95=paired(houses, settings, arm, ref),
        )
    h33 = comparisons["h33_vs_reference"]
    np.testing.assert_allclose(h33["mean"], settings["control_h33_vs_218"], atol=3e-11, rtol=0)
    candidate = comparisons["factorized_vs_reference"]
    baseline = comparisons["factorized_vs_direct"]
    incumbent = comparisons["factorized_vs_h33"]
    threshold = settings["gates"]
    a, b, c = candidate["mean"]
    checks = dict(hourly=a >= threshold["hourly_min"], rmse=b >= -threshold["rmse_max_degradation"],
                  daily=c >= -threshold["daily_max_degradation"],
                  worst=candidate["worst_home_hourly"] >= -threshold["worst_max_degradation"],
                  tail=candidate["last_third_hourly"] >= threshold["tail_min"],
                  mechanism=mechanism["passed"],
                  positive_vs_h33_in_both_panels=all(row[0] > 0 for row in incumbent["by_panel"]),
                  positive_vs_direct_in_both_panels=all(row[0] > 0 for row in baseline["by_panel"]))
    absolute = {arm: np.mean([house["scores"]["overall"][arm] for house in houses.values()], axis=(0, 1)).tolist()
                for arm in MODELS}
    return dict(
        scope="development", job_id=job, cohorts=settings["panels"], origins=sum(row["origins"] for row in houses.values()),
        independent_scores=0, metric_order=["hourly_mae_kwh", "hourly_rmse_kwh", "daily_mae_kwh"],
        absolute=absolute, comparisons=comparisons, mechanism=mechanism, checks=checks,
        development_pass=all(checks.values()),
        houses={home: {k: v for k, v in row.items() if k in ("origins", "scores", "horizon_mae_kwh")}
                for home, row in houses.items()},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    settings = protocol()
    paired_homes, mechanism = read_pairs(settings, args.work)
    summary = summarize(settings, paired_homes, mechanism, read(args.work / "prediction_commit.json")["job_id"])
    write(args.output, summary)
    print({key: summary[key] for key in ("origins", "development_pass", "checks")})

