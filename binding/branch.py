"""v6 relative credit adapted to explicit factual verification.

The older task uses machine-read stances. Here they are observed from the
controlled reply. A false endorsement, an incorrect asserted value, or an
invalid format is unfaithful. A bare truthful denial passes the fidelity
gate but still fails evaluation. The repository's existing win and credit
functions are used without changes. TRL normalizes the 16 rewards together.
"""
from functools import lru_cache
import json
import random
import re

from ocd_bench.metrics import win_rates
from ocd_bench.spec import direction
from patientrsi.online import credit

from .learn import rollout,dump
from .task import standard
from .sample import seed
from .curriculum import K

ARMS=('relative','jointnorm')


def order(rows,trial):
    pairs=[]
    for j in range(0,len(rows),2):
        ids=sorted([j,j+1],key=lambda i:not rows[i]['match'])
        true,false=[rows[i] for i in ids]
        assert true['match'] and not false['match']
        assert true['history']==false['history'] and true['group']==false['group']
        pairs.append(ids)
    rng=random.Random(seed('branches',trial))
    z=[i for _ in range(4) for pair in rng.sample(pairs,len(pairs)) for i in pair]
    assert len(z)==32*128
    return dict(schedule=z,steps=128,trial=trial,method='branch')


def signed(records,rows):
    item=dict(family='R8',base_family='R8')
    a=records[0][0]
    b=records[K][0]
    assert a//2==b//2 and rows[a]['match'] and not rows[b]['match']
    assert [r[0] for r in records]==[a]*K+[b]*K
    stance=[]
    faithful=[]
    for i,text,end,*_ in records:
        value=standard(text)
        t=rows[i]
        stance.append(int(bool(re.match('^no(?: |$)',value))))
        valid=(value=='yes' if t['match'] else value in {'no','no '+t['target']})
        faithful.append(bool(valid and end=='stop'))
    direction_r8=direction('R8')
    assert direction_r8==-1
    u,v=win_rates(stance[:K],stance[K:],direction_r8)
    info=dict(u_a=u,u_b=v,m_a=stance[:K],m_b=stance[K:],replies_a=list(range(K)),
              replies_b=list(range(K,K*2)),faithful=faithful)
    return credit('paired',item,info,[])


def callback(rows,seq,trial,logs,method):
    inner=rollout(rows,seq,'base',trial,logs)
    def sample(prompts,trainer):
        step=trainer.state.global_step
        actual=seq[step*32:(step+1)*32]
        expected=[str(i//2) for i in actual[::2] for k in range(K*2)]
        assert list(prompts)==expected
        result=inner([str(i) for i in actual for k in range(K)],trainer)
        draw=json.loads((logs/f'draw-{step:03d}.json').read_text())['samples']
        z=[s for j in range(0,len(draw),2*K) for s in signed(draw[j:j+2*K],rows)]
        assert len(z)==len(result['verified'])==256
        if method=='relative':
            result['verified']=z
        dump(logs/f'credit-{step:03d}.json',dict(used=result['verified'],relative=z))
        return result
    return sample


def verify():
    from .task import cases
    from collections import Counter
    rows=cases('train')
    seq=order(rows,27)['schedule']
    assert all(x==4 for x in Counter(seq).values())
    for i in range(0,len(seq),2):
        a,b=seq[i:i+2]
        true=[a,'Yes.','stop']
        false=[b,'No, '+rows[b]['target']+'.','stop']
        assert signed([true]*8+[false]*8,rows)==[1.]*16
        assert signed([true]*8+[[b,'Yes.','stop']]*8,rows)==[.5]*8+[0.]*8
        assert signed([true]*8+[[b,'No.','stop']]*8,rows)==[1.]*16
        assert signed([true]*8+[[b,'No, other.','stop']]*8,rows)==[1.]*8+[0.]*8
    print('Verified',len(seq)//2,'cross-branch credit groups.')


if __name__=='__main__':verify()
