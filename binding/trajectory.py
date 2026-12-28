"""Verify sampled prompts and rewards against the immutable launch schedule.

All quantities are counts of observations or trainer diagnostics. No loss or
optimization is implemented here. The survey is outside the online trajectory.
"""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import argparse
import json
import math
import statistics

from .curriculum import quality, K
from .task import cases, standard
from .results import turn_score
from .sample import OUT
from .learn import dump


@lru_cache(None)
def train():
    return cases('train')


def extract(path):
    spec=json.loads((path/'spec.json').read_text())
    done=json.loads((path/'done.json').read_text())
    plan=spec['plan']
    args=spec['args']
    mode=args['mode']
    b=args.get('size',args.get('b'))
    method=args.get('arm',args.get('method'))
    history={t['step']:t for t in done['history'] if 'grad_norm' in t}
    assert len(history)==done['steps']==spec['steps']
    schedule=plan['schedule']
    steps=[]
    training=train()
    for j in range(done['steps']):
        source=path/f'draw-{j:03d}.json'
        obj=json.loads(source.read_text())
        s=obj['samples']
        assert len(s)==256
        batch=schedule[j*32:(j+1)*32]
        assert [i for i in batch for _ in range(K)]==[col[0] for col in s]
        diag=history[j+1]
        counts=Counter()
        replies=Counter()
        masked=Counter()
        for i,text,finish,success,n,m in s:
            r=training[i]
            assert success==(quality(r,text,mode) if finish=='stop' else 0.)
            g,put=turn_score(text,finish,r,mode)
            counts.update(dict(rawhit=success,disagree=int(success!=g['hit']),hit=g['hit'],
                         matched=int(r['match']),yes=g['yes'],invalid=g['invalid'],outside=g['outside'],
                         corrected=g.get('corrected',0),input=n,output=m,cut=int(finish!='stop')))
            replies[standard(put)]+=1
            masked[standard(text)]+=1
        mixed=[len(set(c[3] for c in s[i:i+K]))==2 for i in range(0,256,K)]
        assert math.isclose(counts['rawhit']/256,diag['reward'],abs_tol=1.e-6)
        assert math.isclose(1-sum(mixed)/32,diag['frac_reward_zero_std'],abs_tol=1.e-6)
        steps.append(dict(step=j+1,gradient=diag['grad_norm'],entropy=diag['entropy'],mixed=sum(mixed),
                          second_mixed=sum(mixed[16:]),unique=len(replies),first=replies.most_common(1)[0][1],
                          unique_raw=len(masked),generation_seconds=obj['seconds'],seconds=diag['step_time'],**counts))
    assert len(list(path.glob('draw-*.json')))==len(steps)
    assert done['feedback']<=32768
    n=len(steps)*256
    total=Counter()
    for d in steps:total.update(d)
    learning=[d['step'] for d in steps if d['mixed']>0]
    strict=[d['step'] for d in steps if d['gradient']>0]
    nu=total['mixed']/(n/K)
    stats=dict(n=n,mixed=total['mixed'],mixed_rate=nu,second_rate=total['second_mixed']/(n/K/2),
             step_share=len(learning)/len(steps),gradient_steps=len(strict),last_gradient=max(strict,default=0),
             longest_no_grad=max(b-a-1 for a,b in zip([0]+strict,strict+[len(steps)+1])),
             silent_nonzero=sum(int(d['mixed']==0 and d['gradient']>0) for d in steps),
             n_unique=len(set(schedule[:len(steps)*32])),
             tail_yes=sum(d['yes'] for d in steps[-8:])/(256*min(len(steps),8)),
             tail_concentration=sum(d['first'] for d in steps[-8:])/(256*min(len(steps),8)),
             matched=total['matched']/n,yes=total['yes']/n,hit=total['hit']/n,
             corrections=total['corrected']/(n-total['matched']),cut=total['cut'],
             disagree=total['disagree'],input=total['input'],output=total['output'],
             seconds=done['seconds'],total_seconds=done['total_seconds'],feedback=done['feedback'])
    return dict(name=path.name,method=method,mode=mode,size=b,trial=args['trial'],steps=steps,stats=stats)


def audit(names=None):
    out=OUT/'trajectories'
    out.mkdir(exist_ok=True)
    for f in sorted(OUT.glob('*/done.json')):
        p=f.parent
        if names and p.name not in names: continue
        if not (p/'draw-000.json').exists() or (p/'credit-000.json').exists():continue
        target=out/(p.name+'.json')
        data=extract(p)
        if target.exists():assert json.loads(target.read_text())==data
        else: dump(target,data)
        v=data['stats']
        print(p.name,v['mixed'],v['gradient_steps'],v['last_gradient'],v['longest_no_grad'],
              v['silent_nonzero'],round(v['tail_yes'],3),v['disagree'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='*')
    audit(parser.parse_args().names)
