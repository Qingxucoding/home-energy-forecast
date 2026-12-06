"""G2 conditional forecasts from the fixed G1 forest, without split training."""
from model import *
from collections import defaultdict
import math


def project(a, total):
    if total == 0:
        return np.zeros_like(a)
    descending = np.sort(a)[::-1]
    index = np.arange(1, len(a)+1)
    cutoff = (np.cumsum(descending)-total)/index
    active = np.flatnonzero(descending>cutoff)
    result = np.maximum(a-cutoff[active[-1]],0)
    np.testing.assert_allclose(result.sum(),total,rtol=0,atol=1e-11)
    return result


def medians(y, members, queries, independent=False):
    """Average equally across trees, each tree uniform on matching training rows."""
    targets = np.column_stack([y, y.sum(axis=1)])
    n = len(y)
    order = np.argsort(targets, axis=0, kind="stable").T
    ordered = np.take_along_axis(targets.T, order, axis=1)
    groups = []
    for t in range(members.shape[1]):
        lookup = defaultdict(list)
        for i, leaf in enumerate(members[:,t]):
            lookup[leaf].append(i)
        groups.append({k:np.asarray(v) for k,v in lookup.items()})
    result = []
    for row in queries:
        support = [lookup[k] for k,lookup in zip(row,groups)]
        if independent:
            ids = np.concatenate(support)
            values = np.concatenate([np.full(len(ix),1/len(ix)) for ix in support])
            w = np.bincount(ids,weights=values,minlength=n)
            med = []
            for j in range(targets.shape[1]):
                sz = w[order[j]]
                idx = np.searchsorted(np.cumsum(sz),len(groups)*.5-1e-10)
                med.append(ordered[j, idx])
        else:
            w = np.zeros(n)
            for ix in support:
                w[ix] += 1/len(ix)
            cumulative = np.cumsum(w[order],axis=1)
            indices = np.argmax(cumulative >= len(groups)*.5-1e-10,axis=1)
            med = ordered[np.arange(order.shape[0]),indices]
        assert abs(w.sum()-len(groups))<1e-9
        result.append(med)
    z = np.asarray(result)
    return z[:,:-1], z[:,-1]

