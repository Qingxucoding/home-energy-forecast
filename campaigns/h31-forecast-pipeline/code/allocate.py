"""Minimize conditional expected hourly absolute error under a fixed daily total."""
from model import *
from collections import defaultdict
import math
from scipy.optimize import linprog


def segments(y, weights):
    support = weights>0
    y, weights = y[support],weights[support]
    n = y.shape[1]
    marginal = []
    for j in range(n):
        order = np.argsort(y[:,j],kind="stable")
        values = y[order,j]
        levels, first = np.unique(values,return_index=True)
        masses = np.add.reduceat(weights[order],first)
        if levels[0]>0:
            levels=np.r_[0.,levels]
            masses=np.r_[0.,masses]
        left=(2*np.cumsum(masses)[:-1]/weights.sum()-1)
        # Round mass-derived slope ties consistently across different accumulation orders.
        marginal.append((np.diff(levels),np.round(left,12)))
    return marginal


def optimize(y, weights, total):
    if total==0:
        return np.zeros(y.shape[1])
    data=segments(y,weights)
    widths=np.concatenate([v[0] for v in data])
    slopes=np.concatenate([v[1] for v in data])
    leads=np.repeat(np.arange(len(data)),[len(v[0]) for v in data])
    order=np.argsort(slopes,kind="stable")
    widths=widths[order]
    cum=np.cumsum(widths)
    used=np.clip(total-(cum-widths),0,widths)
    result=np.bincount(leads[order],weights=used,minlength=y.shape[1])
    remaining=max(total-float(cum[-1]),0) if len(cum) else total
    result[0]+=remaining
    np.testing.assert_allclose(result.sum(),total,atol=2e-10,rtol=0)
    return result


def subgradients(y,w,a):
    norm=math.fsum(w)
    lo=[];hi=[]
    for j in range(len(a)):
        col=y[:,j]
        lo.append(2*math.fsum(w[col<a[j]-1e-10])/norm-1)
        hi.append(2*math.fsum(w[col<=a[j]+1e-10])/norm-1)
    return np.asarray(lo),np.asarray(hi)


def verify_solution(y,w,ans,total):
    np.testing.assert_allclose(math.fsum(ans),total,atol=2e-10,rtol=0)
    assert (ans>=0).all()
    if total:
        lo,hi=subgradients(y,w,ans)
        assert np.max(lo[ans>1e-10])-np.min(hi)<=3e-11


def euclidean(a,total):
    if total==0:
        return np.zeros_like(a)
    u=np.sort(a)[::-1]
    i=np.arange(1,len(a)+1)
    c=(np.cumsum(u)-total)/i
    return np.maximum(a-c[np.flatnonzero(u>c)[-1]],0)


def grouped_weights(members,queries):
    lookups=[]
    for t in range(members.shape[1]):
        q=defaultdict(list)
        for i,tag in enumerate(members[:,t]):
            q[tag].append(i)
        lookups.append({k:np.asarray(v) for k,v in q.items()})
    for row in queries:
        matches=[d[k] for d,k in zip(lookups,row)]
        w=np.zeros(len(members))
        for ids in matches:
            w[ids]+=1/len(ids)
        active=w>0
        yield active,w[active]


def engineering():
    rng=np.random.default_rng(20261130)
    examples=[(np.array([[0.,1.],[0.,3.],[1.,0.],[3.,0.]]),np.array([1.,1.,1.,1.]))]
    examples.extend((rng.integers(0,12,size=(12,4)).astype(float),rng.uniform(.1,2,12)) for _ in range(4))
    for y,w in examples:
        sets=segments(y,w)
        lens=np.concatenate([np.r_[d[0],np.inf] for d in sets])
        slopes=np.concatenate([np.r_[d[1],1.] for d in sets])
        for total in (0.,1.,5.,15.,40.):
            val=optimize(y,w,total)
            verify_solution(y,w,val,total)
            obj=np.dot(w/np.sum(w),abs(val-y).sum(1))
            solved=linprog(slopes,A_eq=np.ones((1,len(lens))),b_eq=[total],
                bounds=[(0,l if np.isfinite(l) else None) for l in lens],method="highs")
            assert solved.success
            constant=np.dot(w/np.sum(w),y.sum(1))
            np.testing.assert_allclose(obj,solved.fun+constant,rtol=0,atol=1e-10)
    write(C/"stages/engineering/assessment.json",dict(status="accepted",lp_comparisons=25,scope="synthetic"))

