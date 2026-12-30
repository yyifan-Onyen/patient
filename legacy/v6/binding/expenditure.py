"""Reconstruct per-method costs without scoring a generation.

Logical tokens include shared survey rows once per learner. Trainer counters
are reported separately. A warm start is charged for the support fit and
for its *same* survey, without duplicating the 8,192 responses.
"""
import argparse
from functools import lru_cache
import json
from statistics import mean

from . import contract
from .analysis import verify_holdout,write
from .assessment import TRIALS,identity
from .forms import destination
from .grid import all_runs
from .results import record_path,material
from .sample import OUT,seed
from .timing import HERE as TIMING

HERE=OUT/'costs'


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=None)
def batch(path,split,n,k,t):
    ip=op=0
    elapsed=0.
    with path.open() as f:
        for j,z in enumerate(map(json.loads,f)):
            i,l=divmod(j,k)
            assert (z['idx'],z['k'])==(i,l)
            assert z['seed']==seed('samples',split,t,i,l),(path,j)
            assert z['prompt_tokens']>0 and z['tokens']>=0
            ip+=z['prompt_tokens']
            op+=z['tokens']
            elapsed+=z['elapsed']
    assert j+1==n*k,(path,j+1,n*k)
    return dict(path=str(path.relative_to(OUT)),sha=identity(str(path)),n=n*k,
                input=ip,output=op,seconds=elapsed)


def survey(b,mode,t,count):
    assert count in (0,8192,32768)
    if count==0:return dict(n=0,input=0,output=0,seconds=0.)
    src=t+(100 if count==32768 else 0)
    return batch(OUT/f'train-{b}-{mode}-{src}.jsonl','train',1024,count//1024,src)


def rollouts(path,steps,ppo):
    records=sorted(path.glob('draw-*.json'))
    assert len(records) in (0,steps)
    ip=op=0
    seconds=0.
    for step,file in enumerate(records):
        assert file==path/f'draw-{step:03d}.json'
        payload=read(file)
        samples=payload['samples']
        assert len(samples)==256
        for row in samples:
            assert len(row)==(5 if ppo else 6)
            assert 0<row[-2]<=512 and 0<=row[-1]<=24
            ip+=row[-2]
            op+=row[-1]
        if not ppo:seconds+=payload['seconds']
    return dict(n=256*len(records),input=ip,output=op,seconds=None if ppo else seconds,
                # PPO also evaluates padded continuations up to 24.
                fixed_generation_slots=24*256*len(records) if ppo else None)


def learner(b,name,mode,t):
    root=OUT/name
    if not (root/'done.json').is_file():return None
    meta=read(root/'done.json')
    ppo='-ppo-' in name
    steps=meta['steps']
    assert read(root/'spec.json').get('steps',steps)==steps
    gen=rollouts(root,steps,ppo)
    budget=meta['feedback']
    frozen=survey(b,mode,t,budget-gen['n'])
    assert frozen['n']+gen['n']==budget== (8192 if '-support-' in name else 32768)
    if ppo:
        start=min(read(q)['time'] for q in root.glob('launch-*.json'))
        assert meta['optimizer_updates']==2*steps
    else:start=meta['start']
    train_tokens=max((s['num_tokens'] for s in meta['history'] if 'num_tokens' in s),default=None)
    if gen['n'] and not ppo:
        assert train_tokens==gen['input']+gen['output'],(name,train_tokens,gen)
    parent=meta.get('initialization')
    precursor=learner(b,parent,mode,t) if parent else None
    if parent:
        assert precursor['survey']==frozen and not precursor['rollout']['n']
        assert f'base-{b}-support-{t}'==parent
    extra_h=(precursor['all_seconds']-frozen['seconds']) if precursor else 0.
    extra_tokens=precursor['trainer_tokens'] if precursor else 0.
    return dict(spec=identity(str(root/'spec.json')),stats=identity(str(root/'done.json')),
        steps=steps,optimizer_updates=meta.get('optimizer_updates',steps),initialization=parent,
        alias=name,feedback=budget,survey=frozen,rollout=gen,
        seconds=meta['seconds'],start=start,end=meta['end'],parent_seconds=extra_h,
        peak_gib=meta['peak_gib'],resumed=bool(meta.get('resumed') or meta.get('restored')),
        trainer_tokens=train_tokens+extra_tokens if train_tokens else None,
        all_seconds=meta['end']-start+extra_h+frozen['seconds'],
        logical_input=frozen['input']+gen['input'],logical_output=frozen['output']+gen['output'])


def plan(b,part):
    for r in all_runs(b):
        yield r.method,r.name,r.mode,r.trial,record_path(*r.args(part,'main'))
    for arm in contract.TYPES:
        for t in TRIALS:
            yield 'form/'+arm,contract.name(b,arm,t),'recall',t,destination(b,arm,t,part,'main')


def compile_runs(b,part,complete):
    n=len(material(part,'main'))
    entries={}
    for key,name,mode,t,path in plan(b,part):
        row=dict(name=name,trial=t)
        if not name.startswith(('legacy-','frozen-')):
            fit=learner(b,name,mode,t)
            if complete:assert fit is not None,name
            if not fit:continue
            row.update(fit=fit)
        if path.exists():row['evaluation']=batch(path,part,n,8,t)
        elif complete:raise FileNotFoundError(path)
        fn=TIMING/str(b)/key/f'{t}.json'
        if fn.exists():
            latency=read(fn)
            assert latency['meta']['name']==name
            row.update(latency=latency['latency'])
        entries.setdefault(key,[]).append(row)
    write(HERE/part/f'{b}.json',dict(code=identity(__file__),size=b,split=part,methods=entries))
    for key,rows in entries.items():
        if not rows or 'fit' not in rows[0]:continue
        avg=lambda k:mean(v['fit'][k] for v in rows)
        print(b,key,len(rows),'M input/output %.3f %.3f h %.3f peak %.1f eval %d latency %d'%(
            avg('logical_input')/1e6,avg('logical_output')/1e6,avg('all_seconds')/3600,avg('peak_gib'),
            sum('evaluation' in v for v in rows),sum('latency' in v for v in rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['dev','test'])
    p.add_argument('--complete',action='store_true')
    args=p.parse_args()
    verify_holdout(args.split)
    for size in (4,8):compile_runs(size,args.split,args.complete)
