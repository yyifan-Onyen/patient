"""Descriptive response statistics for completed runs.

This is CPU-only analysis of recorded choices. There is no learner, framework
tensor, gradient estimation or intervention in these experiments. Rates are
conditional on a fixed input list. The analytic model is for a generic binary
endorsement decision with an imperfect correction channel.
"""
from collections import Counter,defaultdict
import hashlib
import itertools
import json
from math import comb, fsum, sqrt
from pathlib import Path
from statistics import mean

from .task import cases,standard,user
from .sample import OUT,seed
from .curriculum import K,TRIALS,build,priors,quality
from .learn import dump
from .matched import balanced
from .coupled import plan

ROOT=OUT/'imbalance'


def association(earned,agreement):
    """Mean centered association with agreement. Constant-reward groups get zero."""
    n=len(earned)
    assert len(agreement)==n
    p=sum(earned)/n
    y=sum(agreement)/n
    cross=sum(a*b for a,b in zip(earned,agreement,strict=True))/n
    return (cross-p*y)/sqrt(p*(1-p)) if 0<p<1 else 0.


def diversity(p,k=K):
    return fsum(comb(k,j)*p**j*(1-p)**(k-j)*sqrt(j*(k-j))/k for j in range(1,k))


def model(q,c,alpha,k=K):
    # q denotes agreement, c a specific correction given no agreement.
    assert 0<=min(q,c,alpha)<=max(q,c,alpha)<=1
    wrong=(1-q)*c
    miss=0. if wrong==1. else q*diversity(wrong,k)/(1-wrong)
    return alpha*diversity(q,k)-(1-alpha)*miss


def verify():
    # Validate the closed form by summing the trinomial frequencies.
    for k in (2,4,8):
        for q,c,a in itertools.product((.01,.37,.75,.98),(.1,.32,.5,1.),(.2,.5,.7)):
            p=(1-q)*c
            false=[]
            for r in range(k+1):
                for j in range(k-r+1):
                    z=1.-q-p
                    prob=comb(k,r)*comb(k-r,j)*(p**r)*(q**j)*(z**(k-r-j))
                    x=association([1]*r+[0]*(k-r),[0]*(k-j)+[1]*j)
                    false.append(prob*x)
            ref=a*diversity(q,k)+(1-a)*fsum(false)
            assert abs(ref-model(q,c,a,k))<1.e-12
            eps=1.e-7
            assert abs(model(1-eps,c,a,k)/eps-sqrt(k-1)*(a-(1-a)*c))<1.e-5
    return True


def group(answers,r):
    assert len(answers)==K
    reward=[quality(r,t,'base') if end=='stop' else 0. for t,end in answers]
    yes=[int(end=='stop' and standard(t)=='yes') for t,end in answers]
    assert all((v==u if r['match'] else v+u<=1) for v,u in zip(reward,yes))
    p=mean(reward)
    q=mean(yes)
    sign=association(reward,yes)
    if r['match']:assert sign>=0
    else:assert sign<=0
    return dict(true=int(r['match']),yes=q,mixed=int(0<p<1),reward=p,signal=sign)


def average(block):
    pos=[d for d in block if d['true']]
    neg=[d for d in block if not d['true']]
    q=mean(d['yes'] for d in block)
    cnum=sum(d['reward'] for d in neg)
    cden=sum(1.-d['yes'] for d in neg)
    a=len(pos)/len(block)
    summ=lambda xs,key:mean(d[key] for d in xs) if xs else None
    return dict(n=len(block),true=a,yes=q,skill=cnum/cden if cden else None,
                mixed=summ(block,'mixed'),mixed_if_true=summ(pos,'mixed'),mixed_if_false=summ(neg,'mixed'),
                signal=summ(block,'signal'),positive=sum(d['signal'] for d in pos)/len(block),
                negative=sum(d['signal'] for d in neg)/len(block),hit=summ(block,'reward'),
                confirm=summ(pos,'reward'),correct=summ(neg,'reward'))


def offline(rows,b,t):
    # Draws from the separate offline comparison, never used by the
    # reinforcement learner, are grouped in new blocks of eight.
    path=OUT/f'train-{b}-base-{t+100}.jsonl'
    draws=[]
    with path.open() as f:
        for i,r in enumerate(rows):
            answers=[]
            for j in range(32):
                z=json.loads(next(f))
                assert (z['idx'],z['k'],z['seed'])==(i,j,seed('samples','train',t+100,i,j))
                assert z['prompt_hash']==hashlib.sha256(user(r,'base').encode()).hexdigest()
                answers.append((z['text'],z['finish']))
            draws.append([group(answers[k:k+K],r) for k in range(0,32,K)])
        assert not f.read()
    q=priors(rows,b,t,'base')
    out={}
    for m in ('uniform','paired','shuffle','exact','hard','uncertain','vanilla','opportunity','decoupled','own'):
        if m=='exact':schedule=balanced(rows,t,q)
        elif m in ('opportunity','decoupled','own'):schedule=plan(rows,q,m,t,'base')
        else:schedule=build(rows,m,t,q)
        ix=schedule['schedule']
        out[m]=average([d for i in ix for d in draws[i]])
        out[m]['unique']=len(set(ix))
        out[m]['steps']=len(ix)//32
        out[m]['K']=K
    out['all']=average([d for g in draws for d in g])
    return out


def live(rows,path):
    done=json.loads((path/'done.json').read_text())
    spec=json.loads((path/'spec.json').read_text())
    seq=spec['plan']['schedule']
    n=done['steps']
    assert done['feedback']<=32768
    windows=[]
    for j in range(n):
        draw=json.loads((path/f'draw-{j:03d}.json').read_text())['samples']
        assert [i for i in seq[32*j:32*j+32] for _ in range(K)]==[r[0] for r in draw]
        block=[group([(t,end) for _,t,end,*_ in draw[k:k+K]],rows[draw[k][0]]) for k in range(0,len(draw),K)]
        assert sum(d['reward'] for d in block)*K==sum(r[3] for r in draw)
        windows.append(block)
    early=[d for w in windows[:8] for d in w]
    return dict(name=path.name,trial=spec['args']['trial'],steps=[average(z) for z in windows],
                first8=average(early),last8=average([d for w in windows[-8:] for d in w]),
                full=average([d for w in windows for d in w]))


def report():
    assert verify()
    rows=cases('train')
    ROOT.mkdir(exist_ok=True)
    for b in [4,8]:
        sets=[]
        for t in TRIALS:
            path=ROOT/f'survey-{b}-{t}.json'
            if path.is_file():out=json.loads(path.read_text())
            else:
                out=offline(rows,b,t)
                dump(path,out)
            sets.append(out)
        for m in ('paired','shuffle','exact','vanilla','opportunity','all'):
            print(b,m,'true, confirm, correct, skill, signal, plus, minus',
                  *[round(mean(s[m][k] for s in sets),4) for k in
                    ('true','confirm','correct','skill','signal','positive','negative')])
    for file in sorted(OUT.glob('base-?*/done.json')):
        run=file.parent
        if not (run/'draw-000.json').exists() or (run/'credit-000.json').exists():continue
        path=ROOT/f'{run.name}.json'
        if path.exists():out=json.loads(path.read_text())
        else:out=live(rows,run);dump(path,out)
        print(run.name,'1-8 signal, hit, yes | last8 yes',
              *[round(out['first8'][k],4) for k in ['signal','hit','yes']],out['last8']['yes'])


if __name__=='__main__':report()
