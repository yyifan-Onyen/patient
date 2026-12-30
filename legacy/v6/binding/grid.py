"""Stable mapping from method names to held runs and evaluation prompts."""
from dataclasses import dataclass
import argparse
import json
import os
from .sample import OUT
from .assessment import TRIALS,Evaluator,adapter

PRIMARY=('paired','shuffle','uniform','vanilla')
DIRECT=PRIMARY+('hard','uncertain','exact','sft','dpo')
AUX=('relative','jointnorm','support','paired+anchor','shuffle+anchor','uniform+anchor',
     'paired+low','shuffle+low','uniform+low','opportunity','decoupled','own')
MASKED=('hard','uncertain','exact','opportunity','decoupled','own','twin')
STATIC=('base','blank','recall','persona','rules','demo','contrast','bm25','raw')
LEGACY=('vanilla','paired','sft','dpo')


@dataclass(frozen=True)
class Run:
    size:int
    method:str
    name:str
    mode:str
    trial:int

    def readable(self):
        if self.name.startswith(('legacy-','frozen-')):return True
        return (OUT/self.name/'done.json').is_file()

    def key(self):
        return self.name,self.mode,self.trial

    def args(self,split,condition):
        return self.name,self.mode,split,condition,self.trial


def experiment(b,method,t):
    if method.startswith('frozen/'):
        mode=method.split('/')[1]
        assert mode in STATIC
        return Run(b,method,f'frozen-{b}',f'bm25_{b}_{t}' if mode=='bm25' else mode,t)
    if method.startswith('legacy/'):
        arm=method.split('/')[1]
        assert b==4 and arm in LEGACY
        return Run(b,method,f'legacy-{arm}-20261207','base',t)
    mode,label=method.split('/')
    assert label in (DIRECT+AUX+('ppo','signal','signalshuffle') if mode=='base' else PRIMARY+MASKED)
    arm,_,tag=label.partition('+')
    name=f'{mode}-{b}-{arm}-{t}'+('-'+tag if tag else '')
    return Run(b,method,name,mode,t)


def groups(b):
    return {
        'first':['base/'+a for a in DIRECT]+['recall/'+a for a in PRIMARY],
        'ppo':['base/ppo'],
        'direction':['base/signal','base/signalshuffle'],
        'supplementary':['base/'+a for a in AUX]+['recall/'+a for a in MASKED],
        'static':['frozen/'+m for m in STATIC],
        'archive':['legacy/'+a for a in LEGACY] if b==4 else [],
    }


def all_runs(b):
    return [experiment(b,method,t) for methods in groups(b).values() for method in methods for t in TRIALS]


def ready(b,phase):
    g=groups(b)
    phases={'core':('first','static','archive'),'training':('first','supplementary'),
            'full':('first','supplementary','static','archive'),'supplementary':('supplementary',),'static':('static','archive')}[phase]
    for t in TRIALS:
        for f in phases:
            for method in g[f]:
                r=experiment(b,method,t)
                if not r.readable():print('Missing',r.name,flush=True);continue
                yield r


def development(b,phase):
    runs=list(ready(b,phase))
    print('development',b,phase,len(runs),flush=True)
    engine=Evaluator(b)
    for r in runs:
        engine.run(*r.args('dev','main'))


def check():
    for b in (4,8):
        data=all_runs(b)
        assert len({x.key() for x in data})==len(data)
        assert all(experiment(b,x.method,x.trial)==x for x in data)
        print(b,len(data),'evaluation columns',sum(x.readable() for x in data),'available')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('b',nargs='?',type=int,choices=(4,8))
    p.add_argument('--phase',choices=('core','training','full','static','supplementary'),default='core')
    args=p.parse_args()
    if args.b:development(args.b,args.phase)
    else:check()
