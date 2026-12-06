"""Recheck published aggregates and the fixed-20% demo without opening meter data."""
import csv
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "evidence" / name).read_text(encoding="utf-8-sig"))


def close(left, right, *, tolerance=1e-12):
    assert isclose(left, right, rel_tol=0, abs_tol=tolerance), (left, right)


def main():
    batches = read("h33-batches.json")["cohorts"]
    accept = read("h33-acceptance.json")
    assert tuple(batches) == ("h33", "h34", "h36")
    for batch, n, gain in zip(batches.values(), (1252, 1266, 1180), (5.53, 4.93, 3.45), strict=True):
        assert batch["origins"] == n
        point = batch["equal_home_gain_vs_218"][0]
        close(100 * point, gain, tolerance=0.005)
        lo, hi = batch["seven_day_hourly_gain_ci95_vs_218"]
        assert lo <= point <= hi
    assert [r["equal_home_gain_vs_218"][0] >= 0.05 for r in batches.values()] == [True, False, False]
    close(batches["h33"]["equal_home_gain_vs_218"][0], accept["hourly_mae_gain_vs_218"])
    assert accept["historical_replay"] == {"n": 72, "max_abs_delta_kwh": 0}
    assert accept["independent_score_times"] == 1

    development = read("h36-development.json")
    independent = read("h36-independent.json")
    assert development["development_pass"] and not independent["independent_pass"]
    assert (development["origins"], independent["origins"]) == (2475, 1180)
    for result, expected in ((development, 11.87), (independent, 2.04)):
        close(100 * result["comparisons"]["factorized_vs_reference"]["mean"][0], expected, tolerance=0.005)
    factors = read("h36-decomposition.json")["decomposition_vs_h33"]
    for part in factors.values():
        close(part["daily_component"] + part["remainder"], part["hourly"])

    with (ROOT / "evidence/data_quality_by_cohort.csv").open(encoding="utf-8-sig", newline="") as stream:
        coverage = list(csv.DictReader(stream))
    for row in coverage:
        valid = int(row["valid_origins"])
        count = int(row["candidate_origins"])
        excluded = sum(int(row[key]) for key in ("history_only_invalid", "target_only_invalid", "both_invalid"))
        assert valid + excluded == count
        close(float(row["valid_fraction"]), valid / count)

    html = (ROOT / "demo/index.html").read_text(encoding="utf-8")
    marker = '<script type="application/json" id="payload">'
    payload = json.loads(html.split(marker, 1)[1].split("</script>", 1)[0])
    assert payload["data_kind"] == "synthetic_fixture"
    close(payload["summary"]["vs_218"][0], accept["hourly_mae_gain_vs_218"])
    cases = 0
    for name, sample in payload["households"].items():
        assert name.startswith("synthetic-")
        for row in sample["examples"]:
            baseline = row["baseline"]
            assert len(row["actual"]) == len(baseline) == 24
            for forecast in row["seeds"].values():
                h23, h33 = forecast["h23"], forecast["fixed20"]
                assert len(h23) == len(h33) == 24
                close(sum(h23), sum(h33))
                for base, initial, final in zip(baseline, h23, h33, strict=True):
                    close(final, 0.8 * initial + 0.2 * (base / sum(baseline) * sum(h23)))
                cases += 1
    assert cases == 18
    print("Checked 3 archived H33 batches, H36 development/holdout, coverage, and 18 synthetic H33 replays.")


if __name__ == "__main__":
    main()
