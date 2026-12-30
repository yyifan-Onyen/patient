"""Source-clustered evaluator for the lexical certificate.

The partner and reference pair are read here for scoring only, after
the baseline, all local queries and their responses are fixed.
"""
import argparse
from collections import Counter,defaultdict
from itertools import product
from statistics import mean
from .analysis import write
from .assessment import identity
from .diagnostics import infer,holm
from .freeze import hashof,load,commit
from .results import turn_score
from .transpose import filename,inputs,eligible
from .witness import (BUDGETS,CONDITIONS,HERE,PARTITIONS,SIZES,destination,fingerprint,
                      label,neighbors,select)


def score(outputs,rows):
    assert len(outputs)==2 and len(rows)==4
    scores=[turn_score(outputs[i//2],'stop',r,'recall')[0] for i,r in enumerate(rows)]
    correct=[r['hit'] for r in scores]
    assert correct[::2]==correct[1::2]
    return dict(joint=int(all(correct)),hit=mean(correct),outside=mean(s['outside'] for s in scores),
                misreject=mean(s['misreject'] for s in scores if 'misreject' in s))


def analyze(part,b,arm,c):
    name=label(b,arm)
    path=filename(b,part,name,c)
    cert=destination(part,b,arm,c)
    witnesses=load(cert)
    baseline=load(path)
    allowed=eligible(b,part,[name])
    assert baseline['tag']['weights']==allowed[name]
    assert witnesses['meta']==dict(checkpoint=name,study=hashof(fingerprint()),part=part,condition=c,parent=identity(str(path)))
    r,d=inputs(part,c)
    orig=baseline['rows']
    edges=witnesses['edges']
    checks=Counter()
    for i,(entry,h,tests) in enumerate(zip(orig,d,edges,strict=True)):
        x=entry['plain']
        if x==entry['transposed']:
            assert not tests
            continue
        expected={z for z,_ in neighbors(h,x)}
        assert set(tests)==expected
        checks['challenges']+=1
        checks['queries']+=len(tests)
        checks['held']+=int(any(k==v for k,v in tests.items()))
        # Check equality of actual partner predictions, never use it to
        # construct a new answer. Exposes shape or kernel drift.
        if x==r[2*i]['target']:
            z=r[2*(i^1)]['target']
            assert h.swap(x,z)==d[i^1] and tests[z]==orig[i^1]['plain']
            checks['partner_replays']+=1
    rows=[]
    policies=('ordinary','mirror','checked')+tuple(f'limit_{k}' for k in BUDGETS)
    for j in range(0,len(d),2):
        group=r[2*j:2*j+4]
        units=list(zip(orig[j:j+2],edges[j:j+2],strict=True))
        preds=dict(ordinary=[x['plain'] for x,t in units],mirror=[x['transposed'] for x,t in units],
                   checked=[select(x,t) for x,t in units])
        preds.update({f'limit_{k}':[select(x,t,k) for x,t in units] for k in BUDGETS})
        v=dict(episode=group[0]['group'],source=group[0]['source'])
        for policy,outputs in preds.items():
            for metric,z in score(outputs,group).items():
                v[policy+'_'+metric]=z
            if policy not in ('ordinary','mirror'):
                assert v[policy+'_joint']>=v['ordinary_joint']
        rows.append(v)
    def paired(a,b,metric):
        parts=defaultdict(list)
        for v in rows:parts[v['source']].append(v[a+'_'+metric]-v[b+'_'+metric])
        result=infer([mean(s) for _,s in sorted(parts.items())])
        changes=Counter(v[a+'_'+metric]-v[b+'_'+metric] for v in rows)
        result.update(improved=sum(n for k,n in changes.items() if k>0),degraded=sum(n for k,n in changes.items() if k<0))
        return result
    effects={a+'-'+v+'-'+m:paired(a,v,m) for a,v in (
             ('checked','ordinary'),('mirror','ordinary'),('checked','mirror')) for m in (
             'joint','hit','outside','misreject')}
    avg={k:mean(v[k] for v in rows) for k in rows[0] if k not in ('episode','source')}
    capped={k:sum(len(tests) for tests in edges if len(tests)<=k) for k in BUDGETS}
    record=dict(avg=avg,cases=rows,checks=dict(checks),capped=capped,effects=effects,
                seconds=witnesses['cost']['seconds']+baseline['seconds'],baseline=baseline['seconds'],
                overhead=witnesses['cost'],replay=witnesses['replay'],queries_per_history=checks['queries']/len(d),
                parents={str(p):identity(str(p)) for p in (path,cert)})
    print(b,arm,c,len(rows),'joint',*[round(100*avg[p+'_joint'],2) for p in policies[:3]],
          'hit',*[round(100*avg[p+'_hit'],2) for p in policies[:3]],dict(checks),flush=True)
    return record


def report(part):
    if part=='test':assert load(HERE/'registration.json')==fingerprint()
    records={}
    for b,arm,c in product(SIZES,PARTITIONS,CONDITIONS):
        if part=='dev' and not destination(part,b,arm,c).exists():continue
        records[f'{b}-{arm}-{c}']=analyze(part,b,arm,c)
    if part=='test':
        assert len(records)==16
        # A finite descriptive family distinct from the two causal
        # comparisons of the training method.
        commit(HERE/'receipt.json',dict(scope=hashof(fingerprint()),files={k:v['parents'] for k,v in records.items()}))
    if records:
        adjusted=holm([d['effects']['checked-ordinary-joint']['p'] for d in records.values()])
        for d,p in zip(records.values(),adjusted,strict=True):
            d['effects']['checked-ordinary-joint']['holm']=p
    write(HERE/'reports'/f'{part}.json',records)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('part',choices=('dev','test'))
    report(p.parse_args().part)
