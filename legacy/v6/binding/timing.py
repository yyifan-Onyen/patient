"""Descriptive latency for a single verification with a resident policy.

The dev patients and request order are the same across training conditions.
One sample, no queue, model, adapter and tokenizer already resident. The clock
includes construction, tokenization, generation and response conversion. No
labels or scores are used. This is distinct from bulk evaluation throughput.
"""
import argparse
from collections import Counter
import json
import os
import random
import time
import numpy as np

from . import contract
from .analysis import write
from .assessment import TRIALS,identity,input_text,weights
from .forms import Supplement
from .grid import groups,experiment
from .results import material,display
from .sample import OUT,seed

HERE=OUT/'timing'


def cohort():
    rows=material('dev','main')
    names=set()
    pool=list(range(len(rows)))
    rng=random.Random(3627)
    rng.shuffle(pool)
    order=[]
    for _ in range(2):
        for j in range(16):
            i=next(i for i in pool if rows[i]['rel']*4+rows[i]['cell']==j and rows[i]['source'] not in names)
            names.add(rows[i]['source'])
            order.append(i)
    rng.shuffle(order)
    assert len(names)==32 and set(Counter((rows[i]['rel'],rows[i]['cell']) for i in order).values())=={2}
    warm=[i for i in pool if rows[i]['source'] not in names][:3]
    return rows,warm,order


def policies(b,subset):
    if 'frozen' in subset:
        for mode in ['base','recall']:
            yield 'frozen/'+mode,f'frozen-{b}',mode,27
    for group in ['first','ppo','direction','supplementary']:
        if group in subset:
            for method in groups(b)[group]:
                for t in TRIALS:
                    exp=experiment(b,method,t)
                    yield method,exp.name,exp.mode,t
    if 'form' in subset:
        for arm in contract.TYPES:
            for t in TRIALS:
                yield 'form/'+arm,contract.name(b,arm,t),arm,t


def timed(ev,name,method,mode,row,i):
    import torch
    # vLLM has returned the previous RequestOutput before each reset.
    ev.engine.reset_prefix_cache()
    torch.cuda.synchronize()
    t0=time.perf_counter_ns()
    if method.startswith('form/'):
        pub=contract.public(row,'main')
        text=contract.text(pub,mode)
    else:text=input_text(row,mode,'main')
    out,=ev.decode(name,[(text,seed('latency-dev',i))])
    if method.startswith('form/'):
        contract.convert(out['text'],pub['claim'],mode)
    else:display(out['text'],row,mode)
    torch.cuda.synchronize()
    return dict(idx=i,ms=(time.perf_counter_ns()-t0)*1e-6,prompt=out['prompt_tokens'],tokens=out['tokens'],finish=out['finish'])


def summary(obs):
    return dict(p50=np.median([o['ms'] for o in obs]),p95=np.percentile([o['ms'] for o in obs],95),
                prompt=np.mean([o['prompt'] for o in obs]),tokens=np.mean([o['tokens'] for o in obs]))


def run(b,subset):
    rows,warm,order=cohort()
    tasks=list(policies(b,subset))
    assert len(tasks)==len({(m,t) for m,n,z,t in tasks})>0
    rng=random.Random(9127)
    rng.shuffle(tasks)
    ev=Supplement(b)
    for method,name,mode,t in tasks:
        meta=dict(method=method,trial=t,name=name,mode=mode,b=b,order=order,warmup=warm,
            weights=weights(name),code={s:identity('binding/'+s+'.py') for s in ('timing','assessment','results','forms','contract')})
        f=HERE/str(b)/method/f'{t}.json'
        if f.exists():
            assert json.loads(f.read_text())['meta']==meta
            continue
        start=time.time()
        for i in warm:timed(ev,name,method,mode,rows[i],i)
        obs=[timed(ev,name,method,mode,rows[i],i) for i in order]
        stats=summary(obs)
        write(f,dict(meta=meta,gpu=os.environ['CUDA_VISIBLE_DEVICES'],uuid=ev.gpu,start=start,end=time.time(),
                     latency=stats,observations=obs))
        print('latency',b,method,t,stats,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('size',type=int,choices=(4,8))
    parser.add_argument('subsets',nargs='+',choices=('frozen','first','ppo','direction','supplementary','form','plan'))
    args=parser.parse_args()
    if args.subsets==['plan']:
        print(cohort()[1:])
        print(len(list(policies(args.size,('frozen','first','ppo','direction','supplementary','form')))))
    else:run(args.size,args.subsets)
