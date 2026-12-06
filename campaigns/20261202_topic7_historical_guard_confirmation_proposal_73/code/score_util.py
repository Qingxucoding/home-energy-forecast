from model import *
import math

def gates(relative, worst, last):
    return dict(hourly_MAE=bool(relative[0] <= -.05), RMSE=bool(relative[1] <= .02),
                daily_MAE=bool(relative[2] <= .02), worst_house=bool(worst <= .05),
                last_third=bool(last <= 0))


def bootstrap(days, errors, base):
    lower = min(min(x) for x in days.values())
    upper = max(max(x) for x in days.values())
    n = int(upper - lower) + 1
    idx = {h: x - lower for h, x in days.items()}
    rng = np.random.Generator(np.random.PCG64(20261130))
    draws = []
    for _ in range(2000):
        for _ in range(100):
            starts = rng.integers(0, n - 6, size=(n + 6) // 7)
            samples = (starts[:, None] + np.arange(7)).ravel()[:n]
            counts = np.bincount(samples, minlength=n)
            weights = {h: counts[ii] for h, ii in idx.items()}
            if all(w.sum() for w in weights.values()):
                break
        else:
            raise RuntimeError("Missing household in bootstrap resampling")
        draws.append(np.mean([w @ errors[h] / (w @ base[h]) - 1 for h, w in weights.items()]))
    return np.quantile(draws, [.025, .975]).tolist()


def metric_alternate(y, pr):
    err = pr-y
    flat = err.ravel()
    return np.array([math.fsum(abs(x) for x in flat)/len(flat),
                     math.sqrt(math.fsum(x*x for x in flat)/len(flat)),
                     math.fsum(abs(math.fsum(row)) for row in err)/len(err)])


