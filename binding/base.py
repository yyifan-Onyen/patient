"""Frozen Qwen baselines. Scored preflight draws are counted in every using arm."""
from .sample import generate,OUT,seed
from .task import cases,user
from pathlib import Path
import json,sys,time,os,hashlib

def requests(split,arm,trial,draws=8):
    for idx,r in enumerate(cases(split)):
        for k in range(draws):
            yield user(r,arm),seed("samples",split,trial,idx,k)
def run(b,split,arm,trial,draws=8):
    dest=OUT/f'{split}-{b}-{arm}-{trial}.jsonl'
    rows=list(requests(split,arm,trial,draws))
    if dest.exists():
        assert sum(1 for _ in open(dest))==len(rows)
        return
    opts=dict(temp=.7,top_k=20,top_p=.8,tokens=32)
    if split=='train': opts=dict(temp=1.,tokens=24)
    if arm in ('chain','trace','explain'): opts.update(tokens=160)
    if arm=='natural': opts.update(tokens=56)
    start=time.time()
    with dest.with_suffix('.tmp').open('w') as f:
        for i in range(0,len(rows),768):
            batch=rows[i:i+768]
            mark=time.time()
            results=generate(b,batch,**opts)
            elapsed=time.time()-mark
            for j,(request,v) in enumerate(zip(batch,results,strict=True)):
                print(json.dumps(dict(idx=(i+j)//draws,k=(i+j)%draws,seed=request[1],prompt_hash=hashlib.sha256(request[0].encode()).hexdigest(),elapsed=elapsed/len(results),**v)),file=f)
            f.flush()
    dest.with_suffix('.tmp').rename(dest)
    print(dest.name,len(rows),round(time.time()-start,2))
if __name__=='__main__':
    b=int(sys.argv[1])
    for arm in ('base','recall','rules','contrast','demo','natural','persona','blank','trace','chain','explain'):
        run(b,'dev',arm,900)
