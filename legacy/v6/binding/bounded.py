"""Secondary sensitivity to case sampling, seed variation and rare harms.

For independent D_i in [-1,1] under mean_i E[D_i] >= delta, the product
of 1-s+s*(1-D_i)/(1-delta) has expectation at most 1 by independence
and AM-GM, for every fixed s in [0,1]. A fixed mixture is also valid.
Invert against 1/alpha with no distributional limit. This is a sensitivity
analysis conditional on the observed model runs and the sampling design.
"""
import itertools
import math
import numpy as np


STAKES=(1.,.9,.75,.5,.25,.1,.05,.025,.01)
WEIGHTS=(.5,)+(.0625,)*8


def logarithm(d,delta):
    data=np.asarray(d,dtype=np.float64)
    assert -1<=delta<1 and np.isfinite(data).all() and np.max(abs(data))<=1.
    bets=np.asarray(STAKES)[:,None]
    with np.errstate(divide='ignore'):
        logs=np.log((1-bets)+bets*(1.-data[None,:])/(1.-delta)).sum(axis=1)
    return float(np.logaddexp.reduce(np.log(WEIGHTS)+logs))


def upper(d,alpha):
    assert 0<alpha<1 and sum(WEIGHTS)==1. and len(d)>0
    a,b=-1.,1.
    cut=-math.log(alpha)
    for _ in range(48):
        mid=(a+b)*.5
        if logarithm(d,mid)>=cut:b=mid
        else:a=mid
    return b


def seed_permutation(means):
    """Two-sided diagnostic conditional on an exchangeability assumption."""
    v=np.asarray(means,dtype=float)
    signs=np.array(list(itertools.product((1.,-1.),repeat=len(v))))
    return float(np.mean(abs(signs@v)>=abs(sum(v))-1.e-12))


def two_way(x,B=10000):
    """Crossed resampling sensitivity range, not an interval for all seeds."""
    width,n=x.shape
    rng=np.random.default_rng(16827)
    means=[]
    for j in range(0,B,250):
        count=min(250,B-j)
        idx=rng.integers(n,size=(count,n))
        rows=rng.integers(width,size=(count,width))
        sample=x[rows[:,:,None],idx[:,None,:]]
        means.extend(sample.mean(axis=(1,2)))
    return np.quantile(means,[.025,.975]).tolist()


def diagnostic(values,risk_alpha=.05):
    x=np.asarray(values,dtype=float)
    assert x.ndim==2 and len(x)==3 and x.shape[1]>1
    assert np.max(abs(x))<=1 and np.isfinite(x).all()
    per_seed=x.mean(axis=1)
    per_case=x.mean(axis=0)
    drop_one=[float((per_seed.sum()-k)/2) for k in per_seed]
    return dict(n=x.shape[1],seeds=per_seed.tolist(),mean=float(per_case.mean()),
                two_way=two_way(x),leave_one_out=drop_one,seed_sign_p=seed_permutation(per_seed),
                risk_alpha=risk_alpha,upper=upper(per_case,risk_alpha),
                interval=[-upper(-per_case,.025),upper(per_case,.025)],
                cases_up=int(sum(per_case>0.)),cases_down=int(sum(per_case<0.)))


def tests():
    assert math.isclose(sum(WEIGHTS),1.)
    for n in (2,7,240,1024):
        z=np.zeros(n)
        assert 1-.05**(1/n) <= upper(z,.05)<=1-(.05/2)**(1/n)+1e-12
        assert upper(z,.05)<upper(z,.01)
        assert upper(np.ones(n),.05)==1
    assert seed_permutation([1.,2.,3.])==.25
    assert seed_permutation([0.,0.,0.])==1.
    # Finite nonidentical Bernoulli laws on {-1,1} at their average null.
    for probabilities in ((.15,.29,.93),(.78,.49,.12,.63)):
        delta=2*np.mean(probabilities)-1.
        expectation=0.
        for y in itertools.product((1.,-1.),repeat=len(probabilities)):
            probability=math.prod(p if d>0 else 1-p for d,p in zip(y,probabilities,strict=True))
            expectation+=math.exp(logarithm(y,delta))*probability
        assert 0<expectation<=1.+1e-12
    print('Checked fixed mixture, inversion, unequal risks and seed sign enumeration.')


if __name__=='__main__':tests()
