"""A certificate for preserving every previously successful episode.

For one masked history H, let x be the ordinary answer. Any exact pair
at which the original reader does everything right must be (H, H[x<->z])
for some allowable z, with the original reader answering z on the second
history. If no such z exists, the answer here cannot be part of any full
success. Only these answers are eligible for replacement. The generator
of proposed replacements is independent of this certificate.

No invocation receives a pair of histories or the asserted value.
"""
import argparse
from collections import Counter
from dataclasses import asdict
from itertools import permutations,product
import time

from .assessment import identity
from .freeze import commit,hashof,load
from .involution import TOKEN,Reader,prompt
from .transpose import ROOT,BATCH,VIEW,SIZES,CONDITIONS,filename,eligible,inputs,plan,code

HERE=ROOT/'witness'
BUDGETS=(0,4,8,16,32,64)
PARTITIONS=('frozen','vanilla')


def label(b,arm):
    assert arm in PARTITIONS
    return f'frozen-{b}' if arm=='frozen' else f'recall-{b}-vanilla-27'


def destination(part,b,arm,condition):
    return HERE/part/label(b,arm)/(condition+'.json')


def neighbors(h,x):
    """The public construction preserves multiplicities of token types."""
    names=h.candidates()
    assert x in names
    counts=Counter(w.lower() for w in TOKEN.findall(h.history))
    for z in names:
        if z==x or counts[z]!=counts[x]:continue
        alt=h.swap(x,z)
        if alt.swap(x,z)==h:
            yield z,alt


def allowed(h,x,read):
    """Scalar implementation for non-neural readers."""
    return not any(read(p)==z for z,p in neighbors(h,x))


def select(row,alternatives,cap=None):
    x,y=row['plain'],row['transposed']
    if x==y:return x
    if cap is not None and len(alternatives)>cap:return x
    return x if any(k==answer for k,answer in alternatives.items()) else y


def one(engine,docs):
    """Branch and bound at depth one or deeper, with exact first-mention ties."""
    jobs=[]
    for h in docs:
        ids,space=prompt(engine.tok,h,VIEW)
        vocabulary={x:engine.encode(x,space) for x in h.candidates()}
        assert len(vocabulary)>=2
        jobs.append(dict(prompt=ids,paths=vocabulary,best=-float('inf'),scores={},queue={():0.}))
    step=0
    while True:
        tasks=[]
        for i,item in enumerate(jobs):
            for prefix,acc in item['queue'].items():
                if acc<item['best']:continue
                group=[(w,toks) for w,toks in item['paths'].items() if len(toks)>step and toks[:step]==prefix]
                assert len(prefix)==step and group
                tasks.append((i,prefix,acc,tuple(sorted({v[step] for w,v in group})),group))
            item['queue']={}
        if not tasks:break
        scores=engine.logps([jobs[i]['prompt']+list(p) for i,p,*_ in tasks],[k for _,_,_,k,_ in tasks])
        for (i,prefix,acc,_,terms),values in zip(tasks,scores,strict=True):
            for word,ids in terms:
                value=acc+values[ids[step]]
                if len(ids)==step+1:
                    jobs[i]['scores'][word]=value
                    jobs[i]['best']=max(jobs[i]['best'],value)
                else:jobs[i]['queue'][ids[:step+1]]=value
        step+=1
        assert step<=24
    return [next(w for w in j['paths'] if j['scores'].get(w)==j['best']) for j in jobs]


def counterfactuals(engine,histories,original):
    """Query all admissible alternatives, in batches. No cross-example lookup."""
    assert len(histories)==len(original)
    requests=[]
    result=[{} for h in histories]
    for i,(h,r) in enumerate(zip(histories,original,strict=True)):
        if r['plain']==r['transposed']:continue
        for z,p in neighbors(h,r['plain']):
            requests.append((i,z,p))
    for offset in range(0,len(requests),1024):
        block=requests[offset:offset+1024]
        answers=one(engine,[p for i,z,p in block])
        for (i,z,p),ans in zip(block,answers,strict=True):
            assert z not in result[i] and ans in p.candidates()
            result[i][z]=ans
    return result


def fingerprint():
    return dict(parent=hashof(plan()),files={k:identity('binding/'+k+'.py') for k in ('witness','witness_report')},
                sizes=list(SIZES),arms=list(PARTITIONS),conditions=list(CONDITIONS),budgets=list(BUDGETS))


def register():
    record=HERE/'registration.json'
    if not record.exists():
        assert not any((ROOT/'test').rglob('*.json'))
    commit(record,fingerprint())
    print('Witness registration',hashof(load(record)))


def run(part,b,arms,conditions):
    selected={v:label(b,v) for v in arms}
    available=eligible(b,part,list(selected.values()))
    design=fingerprint()
    if part=='test':assert load(HERE/'registration.json')==design
    engine=None
    for arm in arms:
        name=selected[arm]
        for c in conditions:
            path=filename(b,part,name,c)
            data=load(path)
            before=data['rows']
            _,docs=inputs(part,c)
            tag=data['tag']
            assert tag['weights']==available[name] and tag['code']==code()
            assert tag['inputs']==hashof([asdict(d) for d in docs])
            assert tag['batch']==BATCH and tag['view']==VIEW and tag['condition']==c
            meta=dict(checkpoint=name,study=hashof(design),part=part,condition=c,parent=identity(str(path)))
            dest=destination(part,b,arm,c)
            if dest.exists():
                assert load(dest)['meta']==meta
                print('done',dest.name,flush=True)
                continue
            if engine is None:engine=Reader(b,batch=BATCH)
            if engine.label!=name:
                assert not name.startswith('frozen-')
                engine.set_weights(name)
            engine.cost.clear()
            now=time.monotonic()
            # Replay all single-history predictions with an independently
            # implemented exact top-1 search. Collect these costs separately.
            replay=one(engine,docs)
            assert replay==[r['plain'] for r in before], 'top-one replay mismatch'
            check=dict(engine.cost)|dict(seconds=time.monotonic()-now)
            engine.cost.clear()
            now=time.monotonic()
            responses=counterfactuals(engine,docs,before)
            cost=dict(engine.cost)|dict(seconds=time.monotonic()-now)
            commit(dest,dict(meta=meta,hardware=engine.placement,replay=check,cost=cost,edges=responses))
            print(name,c,'validated',len(docs),'edges',sum(map(len,responses)),cost,flush=True)


def exhaustive():
    """Check necessity and sufficiency on every three-token deterministic lookup."""
    strings=list(permutations(range(3)))
    todo=[]
    for i,h in enumerate(strings):
        for u in range(3):
            for v in range(u):
                j=strings.index(tuple(v if t==u else u if t==v else t for t in h))
                todo.append((i,j,u,v))
                todo.append((i,j,v,u))
    n=0
    policies=list(product(range(3),repeat=len(strings)))
    for f in policies:
        d=[(i,j,u,v) for i,j,u,v in todo if f[i]==u and f[j]==v]
        witnesses={i for i,j,u,v in todo if f[i]==u and f[j]==v}
        # The certificate only uses the prediction at the local input and
        # the predictions on its swaps.
        frozen=set()
        for i,h in enumerate(strings):
            x=f[i]
            for z in h:
                if z==x:continue
                swapped=tuple(z if y==x else x if y==z else y for y in h)
                if f[strings.index(swapped)]==z:frozen.add(i)
        assert frozen==witnesses
        for g in policies:
            keeps=all(g[i]==u and g[j]==v for i,j,u,v in d)
            assert keeps==all(g[i]==f[i] for i in frozen)
            n+=1
    print(n,'pairs of decision functions checked')


def data_audit():
    for part,c in product(('dev','test'),CONDITIONS):
        rows,docs=inputs(part,c)
        for j in range(0,len(docs),2):
            x=rows[2*j]['target']
            y=rows[2*j+2]['target']
            p,q=docs[j:j+2]
            assert x in p.candidates() and y in q.candidates()
            assert p.swap(x,y)==q and q.swap(x,y)==p
            counts=Counter(w.lower() for w in TOKEN.findall(p.history))
            assert counts[x]==counts[y]
        print(part,c,len(docs)//2,'closed pairs')


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('part',choices=('verify','register','dev','test'))
    a.add_argument('size',nargs='?',type=int,choices=SIZES)
    a.add_argument('--arms',nargs='+',choices=PARTITIONS,default=PARTITIONS)
    a.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=CONDITIONS)
    cfg=a.parse_args()
    if cfg.part=='verify':exhaustive();data_audit()
    elif cfg.part=='register':register()
    else:run(cfg.part,cfg.size,cfg.arms,cfg.conditions)
