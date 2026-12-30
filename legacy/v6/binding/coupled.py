"""Supplementary sampling controls for exact duplicate retrieval prompts.

These controls were designed after observing sparse training gradients. No
held-out scores or labels enter a schedule. Stratification, scored responses,
model and optimizer match binding.curriculum.
"""
from collections import defaultdict
from functools import lru_cache
from math import prod
import random

from .curriculum import K, build
from .sample import seed
from .task import user

ARMS=('opportunity','decoupled','own','twin')


def factorial(a,k):
    return prod(range(a,a+k))


def moment(a,b,x,y=0):
    """E[p**x (1-p)**y] under a beta(a,b) posterior."""
    return factorial(a,x)*factorial(b,y)/factorial(a+b,x+y)


@lru_cache(None)
def opportunity(s,n,d):
    """Posterior mean of (1-p**d) times the probability of a mixed group."""
    a,b=s+1,n-s+1
    m=lambda x,y=0:moment(a,b,x,y)
    result=1-m(d)-m(K)+m(K+d)-m(0,K)+m(d,K)
    assert 0<result<1
    return result


def linked(rows,q,mode):
    """Return equivalence classes of survey prompts within each episode."""
    size=2 if mode=='recall' else 1
    counts=[round((K+2)*p-1) for p in q]
    assert all(v==(c+1)/(K+2) and 0<=c<=K for v,c in zip(q,counts,strict=True))
    support=[]
    mass=[]
    for i in range(0,len(rows),size):
        assert len(set(user(r,mode) for r in rows[i:i+size]))==1
        s=sum(counts[i:i+size])
        n=K*size
        support.extend([opportunity(s,n,size)]*size)
        mass.extend([moment(1+s,1+n-s,size)]*size)
    return size,support,mass


def permute(rows,trial,mode):
    # If two clinician proposals map to one retrieval prompt, permute
    # their donors together. This preserves every within-history dependence.
    size=2 if mode=='recall' else 1
    pool=defaultdict(list)
    for i in range(0,len(rows),size):
        pool[rows[i]['rel'],rows[i]['cell']//size].append(i)
    rng=random.Random(seed('counter-history',trial))
    donors={}
    for stratum in sorted(pool):
        left=pool[stratum]
        right=left.copy()
        while any(a==b for a,b in zip(left,right)):rng.shuffle(right)
        for i,j in zip(left,right):
            for h in range(size):donors[i+h]=j+h
    assert sorted(donors.values())==list(range(len(rows)))
    return donors


def plan(rows,q,method,trial,mode):
    assert method in ARMS
    if method=='twin':assert mode=='recall'
    original=build(rows,'paired',trial,q)
    size,support,mass=linked(rows,q,mode)
    donors=permute(rows,trial,mode)
    active={}
    strata=defaultdict(list)
    for i,r in enumerate(rows):
        j=donors[i] if method in ('decoupled','twin') else i
        assert rows[j]['rel']==r['rel'] and i%4==j%4
        if method=='twin':
            # Preserve the original current score AND the other survey of
            # the identical retrieval prompt. Shuffle the opposite history.
            active[i]=(1-q[i])*q[i^1]*q[j^2]*q[j^3]
        else:
            prior=[mass[t] for t in range(j//4*4,j//4*4+4,size) if t//size!=j//size]
            assert len(prior)==4//size-1
            active[i]=support[i]*(1. if method=='own' else prod(prior))
        strata[r['rel'],r['cell']].append(i)
    if size==2 and method!='twin':
        assert all(active[i]==active[i^1] for i in range(0,len(rows),2))
    rng=random.Random(seed('priority',trial))
    order=[]
    for k in range(original['steps']):
        order.extend(original['schedule'][k*32:k*32+16])
        for key in sorted(strata):
            samples=strata[key]
            order.extend(rng.choices(samples,[active[i] for i in samples],k=1))
    assert len(order)==3072
    return dict(schedule=order,method=method,steps=original['steps'],trial=trial,scores=q,weights=active,
                donors=donors if method in ('decoupled','twin') else {},d=size)


def verify():
    from .task import cases
    from .curriculum import priors
    # Numerical integration verifies the finite beta moments for every count.
    import numpy as np
    x,w=np.polynomial.legendre.leggauss(40)
    x=(x+1)/2
    counts=0
    for d in (1,2):
        n=K*d
        for s in range(n+1):
            weights=w*(x**s)*(1-x)**(n-s)
            target=(1-x**d)*(1-x**K-(1-x)**K)
            assert abs(opportunity(s,n,d)-np.average(target,weights=weights))<1e-12
            counts+=1
    rows=cases('train')
    streams=0
    for mode in ['base','recall']:
        for b in (4,8):
            for t in (27,37,47):
                q=priors(rows,b,t,mode)
                control=build(rows,'paired',t,q)
                for arm in ARMS:
                    if arm=='twin' and mode=='base':continue
                    run=plan(rows,q,arm,t,mode)
                    assert all(i==j for k,(i,j) in enumerate(zip(control['schedule'],run['schedule'])) if k%32<16)
                    assert all(rows[i]['rel']*4+rows[i]['cell']==k%16 for k,i in enumerate(run['schedule']))
                    streams+=1
    print('exact moments',counts,'matched schedules',streams)


if __name__=='__main__':verify()
