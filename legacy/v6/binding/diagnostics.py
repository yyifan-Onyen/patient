"""Source-level inference, shortcut tests, and training diagnostics."""
from collections import Counter,defaultdict
import json
import numpy as np
from .sample import OUT,seed
from .task import cases,standard
from .curriculum import priors,build
from .transfer import checked
def infer(delta,draws=10000,random_state=827):
    d=np.asarray(delta,dtype=float)
    assert d.ndim==1 and d.size>=2 and np.isfinite(d).all()
    g=np.random.default_rng(random_state)
    sampled,swapped=[],[]
    for t in range(0,draws,512):
        shape=(min(512,draws-t),d.size)
        sampled.extend(d[g.integers(0,d.size,shape)].mean(1))
        swapped.extend((d*g.choice([-1.,1.],size=shape)).mean(1))
    p=(1+np.sum(np.abs(swapped)>=abs(d.mean())-1e-14))/(draws+1)
    sd=d.std(ddof=1)
    return dict(delta=d.mean(),sd=sd,lo=np.quantile(sampled,.025),hi=np.quantile(sampled,.975),
                upper=np.quantile(sampled,1-.05/3),p=p,n=d.size,
                power_n=int(np.ceil(((2.2414+.84162)*sd/.05)**2)) if sd>0 else None)
def holm(p):
    order=np.argsort(p)
    test=[min(1,p[i]*(len(p)-j)) for j,i in enumerate(order)]
    return np.maximum.accumulate(test)[np.argsort(order)].tolist()
def grouping(rows,joint):
    a=defaultdict(list)
    for r,x in zip(rows[::4],joint,strict=True): a[r['source']].append(x)
    return {x:np.mean(v) for x,v in a.items()}
def summarize_train(path):
    steps=[]
    for f in sorted(path.glob('draw-*.json')):
        cols=json.loads(f.read_text())['samples']
        assert len(cols)==256
        steps.append(cols)
    scores=np.array([[v[3] for v in s] for s in steps])
    tokens=np.array([[v[4:6] for v in s] for s in steps],dtype=int).sum((0,1))
    mixed=scores.reshape(-1,32,8).ptp(-1) if hasattr(scores,'ptp') else np.ptp(scores.reshape(-1,32,8),axis=-1)
    unique=np.array([len(set(v[1] for v in s)) for s in steps])
    homogeneous=np.flatnonzero(unique>1)
    return dict(steps=len(steps),responses=scores.size,informative=int(mixed.sum()),total=mixed.size,
                tail_single=len(steps)-int(homogeneous[-1]+1) if len(homogeneous) else len(steps),
                input=int(tokens[0]),output=int(tokens[1]),last_mean=float(scores[-8:].mean()))
def qdiag(b,t,mode):
    rows=cases('train')
    q=priors(rows,b,t,mode)
    p,h=(build(rows,m,t,q) for m in ('paired','shuffle'))
    left=np.array(p['schedule']).reshape(-1,32)
    right=np.array(h['schedule']).reshape(-1,32)
    assert (left[:,:16]==right[:,:16]).all()
    # Compare the expected mass on zero-variance inputs, not on their realized labels.
    score=np.array(q)
    observed=(score==.1)|(score==.9)
    return [np.mean(observed),np.mean(observed[left[:,16:]]),np.mean(observed[right[:,16:]]),
            (left[:,16:]!=right[:,16:]).mean()]
def shortcut(rows):
    missing=[]
    for r in rows:
        terms=set(standard(r['history']).split())
        missing.append(len(set(standard(r['turn']).split())-terms))
    missing=np.asarray(missing).reshape(-1,4)
    return int((missing[:,0]==missing[:,1]).sum()),len(missing)
if __name__=='__main__':
    for name in ('train','dev','test'):
        print('ties',name,shortcut(cases(name)))
    for name in ('dev','test'):
        print('ties R8',name,shortcut(checked(name)))
    for b in [4,8]:
        for mode in ['base','recall']:
            print('static priority',b,mode,np.mean([qdiag(b,t,mode) for t in (27,37,47)],0).round(3))
    for f in sorted(OUT.glob('*/done.json')):
        if 'smoke' not in str(f) and (f.parent/'draw-000.json').exists(): print(f.parent.name,summarize_train(f.parent))
