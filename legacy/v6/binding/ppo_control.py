"""Crossed task control through TRL's released experimental PPOTrainer."""
import argparse
import json
import os
from pathlib import Path
import time

from .learn import SAVE,render
from .task import cases
from .curriculum import K,plan,quality
from .sample import model,OUT,ROOT
from .response_study import device
from .ppo_callbacks import digest,once
from .ppo_blocks import execute

SRC=ROOT/'downloads'/'bind27'/'ppo-v1.9.0'
STEPS=128
CAP=24
LR=1e-4
BATCH=256


def name(b,trial,tag,phase):
    assert tag.isalnum() and trial in (27,37,47)
    return f'base-{b}-ppo-{trial}'+('' if phase=='formal' else f'-check{tag}-{phase}')


def evidence(tag,b):
    return OUT/'ppo-check'/f'{tag}-{b}.json'


def compare(tag,b):
    a,c=[OUT/name(b,27,tag,phase) for phase in ('full','resume')]
    x,y=[json.loads((p/'done.json').read_text()) for p in (a,c)]
    assert x['restored']==0 and y['restored']==2 and x['steps']==y['steps']==3
    assert x['policy']==y['policy'] and x['initial']==y['initial']
    assert x['optimizer_updates']==y['optimizer_updates']==6
    assert all(x['policy'][t]!=x['initial'][t] for t in ('policy','value'))
    assert digest(a/'draw-002.json')==digest(c/'draw-002.json')
    assert digest(a/'spec.json')==digest(c/'spec.json')
    data=cases('train')
    samples=[r for step in range(3) for r in json.loads((a/f'draw-{step:03d}.json').read_text())['samples']]
    for i,(text,stop),reward,s,z in samples:
        assert 0<=z<=CAP and reward==(quality(data[i],text,'base') if stop else 0)
    assert {v[2] for v in samples}=={0,1}
    outcome=dict(size=b,blocks=digest('binding/ppo_blocks.py'),launch=digest('binding/ppo_replay.py'),reward_sum=sum(v[2] for v in samples),n=len(samples),
                 replay_samples=len(samples)//3,match=x['policy'],episode=digest(a/'draw-002.json'),
                 elapsed=[x['seconds'],y['seconds']],peak=x['peak_gib'],file=digest(__file__),
                 callbacks=digest('binding/ppo_callbacks.py'),spec=digest(a/'spec.json'))
    once(evidence(tag,b),outcome)
    print('Preflight passed',b,outcome,flush=True)


def train(a):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
    b=a.size
    placement=device(b)
    use=a.phase=='formal'
    if use:
        for size in (4,8):
            note=json.loads(evidence(a.tag,size).read_text())
            assert note['file']==digest(__file__) and note['callbacks']==digest('binding/ppo_callbacks.py')
            assert note['blocks']==digest('binding/ppo_blocks.py') and note['launch']==digest('binding/ppo_replay.py')
    else:
        assert a.trial==27
        free,total=torch.cuda.mem_get_info()
        assert free>total*.64,(free,total)
        torch.cuda.set_per_process_memory_fraction(.56)
    rows=cases('train')
    tag=name(b,a.trial,a.tag,a.phase)
    logs=OUT/tag
    target=SAVE/tag
    if (logs/'done.json').is_file():
        print('Already complete',tag);return
    logs.mkdir(parents=True,exist_ok=True)
    once(logs/f'launch-{os.getpid()}.json',dict(**placement,time=time.time(),phase=a.phase,trial=a.trial))
    steps=STEPS if use else 3
    batch=BATCH if use else 64
    span=batch//K
    order=plan(b,a.trial,'vanilla','base')['schedule']
    indices=[x for j in range(steps) for x in order[j*32:j*32+span] for _ in range(K)]
    tokenizer=AutoTokenizer.from_pretrained(model(b),local_files_only=True,padding_side='left')
    tokens=[tokenizer.encode(render(tokenizer,row,'base'),add_special_tokens=False) for row in rows]
    def judge(i,generated):
        stop=bool(generated) and generated[-1]==tokenizer.eos_token_id
        text=tokenizer.decode(generated,skip_special_tokens=True)
        return quality(rows[i],text,'base') if stop else 0,[text,stop]
    previous=None
    if a.phase=='resume':
        previous=SAVE/name(b,27,a.tag,'full')/'checkpoint-2'
    elif use:
        prior=[f.parent for f in target.glob('checkpoint-*/seal.json')]
        if prior:previous=max(prior,key=lambda p:int(p.name.split('-')[-1]))
    micro=a.micro or (16 if b==4 else 8)
    opts=dict(size=b,steps=steps,stride=32 if use else 2,lr=LR,trial=a.trial,batch=batch,
              micro=micro,forward=a.forward or micro*2,length=CAP,driver=digest(__file__),
              program={p:digest(p) for p in ('binding/learn.py','binding/curriculum.py','binding/task.py')})
    set_seed(a.trial)
    actor=AutoModelForCausalLM.from_pretrained(model(b),local_files_only=True,
             dtype='bfloat16',attn_implementation='sdpa')
    result=execute(src=SRC,output=target,logs=logs,options=opts,indices=indices,tokens=tokens,judge=judge,
         model=actor,tokenizer=tokenizer,previous=previous)
    print('Finished',tag,result['seconds'],result['peak_gib'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('size',type=int,choices=[4,8])
    p.add_argument('phase',choices=['full','resume','compare','formal'])
    p.add_argument('trial',nargs='?',type=int,default=27)
    p.add_argument('--tag',default='c')
    p.add_argument('--micro',type=int)
    p.add_argument('--forward',type=int)
    a=p.parse_args()
    if a.phase=='compare':compare(a.tag,a.size)
    else:train(a)
