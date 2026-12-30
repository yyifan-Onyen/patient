"""Full factorial checks of the response interface and offline learners."""
import argparse
import hashlib
import json
import os
import time
from .sample import OUT,seed,model
from .assessment import K,TRIALS,Evaluator,weights,identity
from .learn import dump
from . import contract as contract
from .analysis import write,aggregate,verify_holdout
from .results import stats,material
from .filled import project
from .response_study import device

ROOT=OUT/'formats'
ALL=('main','paraphrase','dialogue','prose')
POLICIES=contract.TYPES+('frozen-suggested','frozen-evidence')


def policy(b,arm,t):
    if arm.startswith('frozen-'):return f'frozen-{b}',arm.removeprefix('frozen-')
    return contract.name(b,arm,t),arm


def destination(b,arm,t,part,kind):
    return ROOT/part/str(b)/arm/f'{kind}-{t}.jsonl'


def fields(rows,kind,arm):
    visible=[contract.public(r,kind) for r in rows]
    texts=[contract.text(f,arm) for f in visible]
    return visible,texts


def stamp(texts,name,arm,t,b):
    return dict(model=model(b),weights=weights(name),name=name,arm=arm,trial=t,
        prompt=hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
        cap=32,temperature=.7,top_p=.8,top_k=20,k=K,code={s:identity('binding/'+s+'.py')
            for s in ['task','assessment','transfer','results','contract','forms','filled']})


class Supplement(Evaluator):
    def __init__(self,b):
        from vllm import LLM
        from transformers import AutoTokenizer
        self.b=b
        placement=device(b)
        self.gpu=placement['uuid']
        self.tok=AutoTokenizer.from_pretrained(model(b))
        self.engine=LLM(model=model(b),dtype='bfloat16',enable_lora=True,max_lora_rank=32,
            max_model_len=1024,max_num_seqs=256,gpu_memory_utilization=.87,
            disable_log_stats=True,generation_config='vllm',seed=20)
        self.requests={}


def collect(ev,part,kind,arm,t):
    b=ev.b
    name,task=policy(b,arm,t)
    if part=='test':
        from .freeze import authorize
        authorize(name)
    rows=material(part,kind)
    visible,texts=fields(rows,kind,task)
    path=destination(b,arm,t,part,kind)
    path.parent.mkdir(parents=True,exist_ok=True)
    meta=stamp(texts,name,arm,t,b)|dict(gpu=ev.gpu)
    spec=path.with_suffix('.json')
    if spec.exists():assert json.loads(spec.read_text())==meta
    else:dump(spec,meta)
    if path.exists():
        assert sum(1 for _ in path.open())==len(rows)*K
        return
    now=time.time()
    partial=path.with_suffix('.part')
    old=sum(1 for _ in partial.open()) if partial.exists() else 0
    assert old%(128*K)==0 or old==len(rows)*K
    with partial.open('a') as f:
        for u in range(old//K,len(rows),128):
            batch=[(p,seed('samples',part,t,i,j)) for i,p in enumerate(texts[u:u+128],u) for j in range(K)]
            for j,((p,s),o) in enumerate(zip(batch,ev.decode(name,batch,32),strict=True)):
                print(json.dumps(o|dict(idx=u+j//K,k=j%K,seed=s)),file=f)
            f.flush()
    assert sum(1 for _ in partial.open())==len(rows)*K
    partial.rename(path)
    print('format',part,kind,b,arm,t,time.time()-now,flush=True)


def read(b,part,kind,arm,t):
    name,task=policy(b,arm,t)
    path=destination(b,arm,t,part,kind)
    rows=material(part,kind)
    public,texts=fields(rows,kind,task)
    spec=json.loads(path.with_suffix('.json').read_text())
    assert spec.pop('gpu')
    assert spec==stamp(texts,name,arm,t,b)
    output=[]
    filled=[]
    for z in map(json.loads,path.open()):
        i=z['idx']
        p=public[i]
        answer=contract.convert(z['text'],p['claim'],task)
        output.append(z|dict(text=answer))
        if task!='evidence':
            token,_=project(z['text'],z['finish'],p['query'])
            filled.append(z|dict(text=token))
    x=stats(rows,output,'base',kind,part,t)
    x.update(name=name,trial=t,arm=arm)
    if filled:
        x['exact']=stats(rows,filled,'recall',kind,part,t)['metrics']
        assert x['exact']['joint']+1.e-10>=x['metrics']['joint']
    return x


def report(b,part,conditions=ALL):
    verify_holdout(part)
    for kind in conditions:
        result={}
        for arm in POLICIES:
            scores=[read(b,part,kind,arm,t) for t in TRIALS if destination(b,arm,t,part,kind).is_file()]
            if part=='test':assert len(scores)==len(TRIALS)
            if not scores:continue
            result[arm]=aggregate(scores)
            if 'exact' in scores[0]:
                result[arm]['completion']=[x['exact']['joint'] for x in scores]
            write(ROOT/part/'reports'/str(b)/f'{kind}-{arm}.json',scores)
            print(b,part,kind,arm,*[round(100*x,2) for x in result[arm]['unpooled']['joint']])
        write(ROOT/part/'reports'/str(b)/(kind+'.json'),result)


def run(ev,part,conditions):
    for kind in conditions:
        for t in TRIALS:
            for arm in POLICIES:
                name,_=policy(ev.b,arm,t)
                if part=='dev' and not name.startswith('frozen') and not (OUT/name/'done.json').exists():
                    print('unavailable',name,flush=True)
                    continue
                collect(ev,part,kind,arm,t)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('size',type=int,choices=(4,8))
    p.add_argument('--part',choices=('dev','test'),default='dev')
    p.add_argument('--report',action='store_true')
    p.add_argument('--conditions',nargs='+',choices=ALL,default=['main'])
    a=p.parse_args()
    if a.report:report(a.size,a.part,a.conditions)
    elif a.part=='dev':run(Supplement(a.size),a.part,a.conditions)
    else:run(Evaluator(a.size),a.part,a.conditions)
