"""Approximate simultaneous bands for all within-size mean differences.

Input data are sources, not individual questions or training trials.
No system is selected here for evaluation on a new set of questions.
"""
from __future__ import annotations

import itertools
import numpy as np


def board(tables, keys, draws=10000, seed=44327):
    """Input is size -> method -> source -> observed value.

    The same source indices must appear in both sizes. A bootstrap replicate
    draws whole sources, preserving dependence among methods and sizes.
    Only within-size comparisons enter the maximum. Raw differences share
    one unit, and constant columns require no special treatment.
    """
    assert len(keys)==len(set(keys))>1 and draws>=100
    labels = {b:sorted(t) for b,t in tables.items()}
    assert all(len(x)>=2 for x in labels.values())
    arrays={}
    for b,table in tables.items():
        assert all(set(vals)==set(keys) for vals in table.values())
        arrays[b]=np.array([[table[method][i] for method in labels[b]] for i in keys],dtype=np.float64)
        assert np.all(np.isfinite(arrays[b])) and np.all((arrays[b]>=0)&(arrays[b]<=1))
    n=len(keys)
    means={b:x.mean(axis=0) for b,x in arrays.items()}
    centered={b:x-means[b] for b,x in arrays.items()}
    rng=np.random.default_rng(seed)
    departures=[]
    agree={b:np.zeros(len(names)) for b,names in labels.items()}
    for pos in range(0,draws,500):
        width=min(500,draws-pos)
        weights=rng.multinomial(n,np.full(n,1/n),width)/n
        worst=np.zeros(width)
        for b,matrix in centered.items():
            d=weights@matrix
            worst=np.maximum(worst,np.ptp(d,axis=1))
            m=d+means[b]
            tied=np.abs(m-np.max(m,axis=1,keepdims=True))<=1.e-12
            agree[b]+=(tied/tied.sum(axis=1,keepdims=True)).sum(axis=0)
        departures.append(worst)
    critical=float(np.quantile(np.concatenate(departures),.95,method="higher"))
    result={}
    for b,names in labels.items():
        table={}
        for j,name in enumerate(names):
            gap=float(means[b].max()-means[b][j])
            assert gap>=0
            others=means[b]-means[b][j]
            above=int((others>critical+1.e-12).sum())
            below=int((others< -critical-1.e-12).sum())
            table[name]=dict(mean=float(means[b][j]),gap=gap,
                    identified_above=above,identified_below=below,
                    possible_best=above==0,rank_low=1+above,rank_high=len(names)-below,
                    leader_share=float(agree[b][j]/draws))
        assert abs(sum(r["leader_share"] for r in table.values())-1)<1.e-9
        result[str(b)]=table
    return dict(critical=critical,alpha=.05,draws=draws,n=n,seed=seed,
                pairs=sum(len(v)*(len(v)-1)//2 for v in labels.values()),scores=result)


def tests():
    # Independent enumeration of every difference for a small table.
    n=19
    names=("a","b","c","d")
    values={k:dict(enumerate([float(i<j) for i in range(n)]))
            for k,j in zip(names,(17,12,12,0),strict=True)}
    tables={4:values,8:{k:{i:1-z for i,z in r.items()} for k,r in values.items()}}
    x=board(tables,list(range(n)),draws=1200)
    rnd=np.random.default_rng(x["seed"])
    w=rnd.multinomial(n,np.full(n,1/n),x['draws'])/n
    differences=[]
    for table in tables.values():
        for a,b in itertools.combinations(names,2):
            v=np.array([table[a][i]-table[b][i] for i in range(n)])
            differences.append(np.abs(w@v-v.mean()))
    q=float(np.quantile(np.max(differences,axis=0),.95,method="higher"))
    assert abs(q-x["critical"])<1.e-12
    assert x["pairs"]==12 and x["scores"]["4"]["a"]["possible_best"]
    assert x["scores"]["8"]["d"]["rank_high"]==1
    assert not x["scores"]["4"]["d"]["possible_best"]
    tied=board({4:{k:values["b"] for k in names}},list(range(n)),draws=100)
    assert tied['critical']==0 and all(z["leader_share"]==.25 for z in tied["scores"]["4"].values())
    print("Checked all pair differences and exact ties",q)


if __name__=="__main__":
    tests()
