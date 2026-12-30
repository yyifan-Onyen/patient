"""Precompute budgets and a paired, stratified test of prompt selection."""
from math import prod
import random,json,hashlib
from collections import Counter,defaultdict
from .task import cases,train_reward,standard,user
from .sample import seed,OUT

SIZES = (4,8)
TRIALS=(27,37,47)
SAMPLERS=('paired','shuffle','uniform','hard','uncertain','vanilla','paired_flip')
K=8
def quality(r,s,mode):
    if mode=='recall': return float(standard(s)==r['target'])
    if mode=='base': return train_reward(s,r)
    raise ValueError(mode)
def priors(rows,b,trial,mode):
    path=OUT/f'train-{b}-{mode}-{trial}.jsonl'
    estimates=[]
    with path.open() as f:
        for i,r in enumerate(rows):
            prompt_hash=hashlib.sha256(user(r,mode).encode()).hexdigest()
            count=0
            for k in range(K):
                o=json.loads(next(f))
                assert o['idx']==i and o['k']==k and o['prompt_hash']==prompt_hash
                count+=quality(r,o['text'],mode) if o['finish']=='stop' else 0
            estimates.append((1+count)/(K+2))
        assert not f.read()
    return estimates
def build(rows,method,trial,qs=None):
    if method not in SAMPLERS: raise ValueError(method)
    strata=defaultdict(list)
    for idx,r in enumerate(rows):
        assert r['cell']==idx%4
        strata[r['rel'],r['cell']].append(idx)
    keys=sorted(strata)
    assert len(keys)==16 and all(len(x)==64 for x in strata.values())
    steps=128 if method=='vanilla' else 96
    rng=random.Random(seed('partners',trial))
    weighted=random.Random(seed('priority',trial))
    uniform=random.Random(seed('shared',trial))
    weights={}
    donors={}
    for key in keys:
        pool=strata[key]
        p=list(pool)
        # Whole-triplet permutation, with rejection of all fixed points.
        while any(a==b for a,b in zip(pool,p)):
            rng.shuffle(p)
        for i,j in zip(pool,p):
            idx=j if method=='shuffle' else i
            donors[i]=idx
            if method in ('uniform','vanilla'):
                weights[i]=1.
                continue
            q=qs[i]
            other=[qs[t] for t in range(idx//4*4,idx//4*4+4) if t!=idx]
            if method=='hard': w=1-q
            elif method=='uncertain': w=q*(1-q)
            elif method=='paired_flip': w=(1-q)*prod(other)*(1-q**K-(1-q)**K)
            else: w=(1-q)*prod(other)
            weights[i]=w
    seq=[]
    for s in range(steps):
        first=[uniform.choice(strata[key]) for key in keys]
        second=[weighted.choices(strata[key],weights=[weights[i] for i in strata[key]])[0] for key in keys]
        seq+=first+second
    assert 32*steps==len(seq)
    return dict(schedule=seq,scores=qs,weights=weights,donors=donors,method=method,trial=trial,steps=steps)
def plan(b,trial,method,mode='base'):
    rows=cases('train')
    q=None if method=='vanilla' else priors(rows,b,trial,mode)
    return build(rows,method,trial,q)
if __name__=='__main__':
    rows=cases('train')
    q=[(1+i%9)/10 for i in range(1024)]
    a,b=(build(rows,m,27,q) for m in ('paired','shuffle'))
    assert all(i!=j and rows[i]['rel']==rows[j]['rel'] and rows[i]['cell']==rows[j]['cell'] for i,j in b['donors'].items())
    assert sorted(b['donors'].values())==list(range(len(rows)))
    assert all(x==y for n,(x,y) in enumerate(zip(a['schedule'],b['schedule'])) if n%32<16)
    assert a['schedule']!=b['schedule']
    for m in SAMPLERS:
        z=build(rows,m,27,q)
        assert len(z['schedule'])*8+(8192 if m!='vanilla' else 0)==32768
        assert set(Counter((rows[i]['rel'],rows[i]['cell']) for i in z['schedule']).values())=={z['steps']*2}
    print('OK: paired, shuffle, stratum, budget and uniform-half invariants')
