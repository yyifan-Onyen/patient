"""Negative control for changes in class and marginal difficulty.

The control permutes exposures in the *weighted half* of the schedule among
inputs with the same relationship, cell, truth direction and number of initial
successes. This preserves even per-update empirical distributions. Singletons
are fixed and counted. No test outcomes, class labels or scores enter text.
"""
from collections import Counter, defaultdict
from itertools import product
import json
import random
from .curriculum import SIZES, TRIALS, K, build, priors
from .task import cases
from .sample import OUT, seed


def balanced(rows, trial, q):
    m = build(rows, 'paired', trial, q)
    strata = defaultdict(list)

    def key(i):
        r = rows[i]
        return (r['rel'], r['cell'], r['match'], q[i])

    for i in range(len(rows)):
        strata[key(i)].append(i)
    rng = random.Random(seed('balance', trial))
    swap = {}
    for key_id in sorted(strata):
        group = strata[key_id]
        target = group.copy()
        if len(group)>1:
            while any(i==j for i,j in zip(group,target)):
                rng.shuffle(target)
        swap.update(zip(group,target))
    original = m['schedule']
    order = [swap[i] if j%32>=16 else i for j,i in enumerate(original)]
    inverse = {i:j for j,i in swap.items()}
    assert sorted(inverse)==list(range(len(rows)))
    assert all(key(i)==key(j) and (i!=j or len(strata[key(i)])==1) for i,j in swap.items())
    assert all((key(i)==key(j) if n%32>=16 else i==j) for n,(i,j) in enumerate(zip(original,order)))
    assert Counter(swap[i] for j,i in enumerate(original) if j%32>=16)==Counter(i for j,i in enumerate(order) if j%32>=16)
    # Under a permutation within identical input scores, the assigned weight
    # equals (1-q_i) times the product of the donor group's other scores.
    return m | dict(method='exact', donors=inverse, weights={i:m['weights'][j] for i,j in inverse.items()},
                    schedule=order, eligible=sum(i!=j for i,j in swap.items()),
                    replaced=sum(i!=j for i,j in zip(original,order)))


def summary(b,mode,t):
    rows=cases('train')
    q=priors(rows,b,t,mode)
    m=balanced(rows,t,q)
    info=dict(size=b,mode=mode,trial=t,eligible=m['eligible'],replaced=m['replaced'])
    for arm in ['paired','shuffle','uniform','hard','uncertain','exact']:
        x=(m if arm=='exact' else build(rows,arm,t,q))['schedule']
        info[arm]=dict(fraction_true=sum(rows[i]['match'] for i in x)/len(x),
                       prior=sum(q[i] for i in x)/len(x), unique=len(set(x)),
                       observed_mixed=sum(.1<q[i]<.9 for i in x)/len(x))
    info['survey_corrections']=sum(round((K+2)*q[i]-1) for i,r in enumerate(rows) if not r['match'])
    return info


if __name__=='__main__':
    records=[summary(*x) for x in product(SIZES, ('base','recall'), TRIALS)]
    for r in records:
        assert all(r['paired'][k]==r['exact'][k] for k in ('fraction_true','prior','observed_mixed'))
        print(r['size'],r['mode'],r['trial'],r['replaced'],round(r['paired']['fraction_true'],3),round(r['shuffle']['fraction_true'],3))
    (OUT/'assignment.json').write_text(json.dumps(records,indent=2)+'\n')
