"""Fixed aggregation at three levels: one cell, one episode, one source.

Report all completed seeds, never combine draws across separately adapted
policies, and never silently drop an expected comparator. The main and
safety contrasts are announced together only after both sizes are complete.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .assessment import TRIALS,identity,weights
from .diagnostics import holm,infer
from .grid import all_runs,experiment
from .results import JOINT,score,compare,record_path
from .sample import OUT

CONDITIONS=('main','dialogue','paraphrase','unknown','refuse','probe','clarify','free','prose')
HERE=OUT/'summaries'
CRITICAL=(('joint','main'),('misreject','main'),('outside','main'),('leak','refuse'))
SIZES=(4,8)


def native(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))


def write(filename,data):
    filename.parent.mkdir(parents=True,exist_ok=True)
    blob=json.dumps(data,default=native,sort_keys=True,indent=1,allow_nan=False)+'\n'
    t=filename.with_suffix('.new')
    t.write_text(blob)
    t.replace(filename)


def fingerprint():
    return {fn:identity('binding/'+fn+'.py') for fn in
            ('analysis','results','task','sample','assessment','transfer','diagnostics','prose','retrieval','grid')}


def verify_holdout(split):
    if split=='test':
        from .freeze import verified
        verified()


def cached(run,split,condition):
    path=record_path(*run.args(split,condition))
    if not path.is_file():return None
    target=HERE/split/condition/run.name/(run.mode+'-'+str(run.trial)+'.json')
    meta=path.with_suffix('.json')
    stamp=dict(code=fingerprint(),record=identity(str(path)),meta=identity(str(meta)))
    if target.exists():
        data=json.loads(target.read_text())
        if data['source']==stamp:return data['value']
    assert json.loads(meta.read_text())['weights']==weights(run.name)
    x=score(*run.args(split,condition))
    assert x['compute']['N']==len(x['groups'])*32 if condition in JOINT else True
    write(target,dict(source=stamp,value=x))
    return x


def aggregate(rows):
    assert len({x['trial'] for x in rows})==len(rows)
    assert all(set(z['subjects'])==set(rows[0]['subjects']) for z in rows)
    mean_field=lambda key:{k:mean(z[key][k] for z in rows) for k in rows[0][key]}
    raw={k:[x['metrics'][k] for x in rows] for k in rows[0]['metrics']}
    report=dict(seeds=[r['trial'] for r in rows],unpooled=raw,avg=mean_field('metrics'),
                compute=mean_field('compute'),n=len(rows[0]['subjects']),episodes=len(rows[0]['groups']),
                denominator=rows[0]['denominators'])
    ids=sorted(rows[0]['subjects'])
    if rows[0]['condition'] in JOINT:
        clusters=[mean(x['subjects'][i]['joint'] for x in rows) for i in ids]
        report['sources']=dict(zip(ids,clusters))
        report['cardmean']=mean(clusters)
        report['sd']=stdev(raw['joint']) if len(rows)>1 else None
        report['ci']=infer(clusters)
        bytype=defaultdict(list)
        for row in rows:
            for g in row['groups']:
                for key in ('relation','level'):
                    bytype[key+'_'+str(g[key])].append(g['joint'])
        report['slices']={k:mean(z) for k,z in bytype.items()}
        if rows[0]['condition'] in ('main','paraphrase','probe'):
            assert abs(report['cardmean']-report['avg']['joint'])<1.e-11
    return report


def contrast(summary,size,split,a,b,metrics):
    out={}
    for key,condition in metrics:
        z=summary.get(condition,{})
        if a not in z or b not in z:continue
        if z[a]['seeds']!=list(TRIALS) or z[b]['seeds']!=list(TRIALS):continue
        samples=[[cached(experiment(size,m,t),split,condition) for t in TRIALS] for m in (a,b)]
        safety=(key,condition) in CRITICAL[1:]
        result=compare(*samples,key,safety=safety)
        if safety:result['within']=bool(result['upper']<=.02)
        out[condition+'_'+key]=result
    return out


def summarize(split,size,conditions=CONDITIONS):
    data={}
    for condition in conditions:
        z=defaultdict(list)
        for run in all_runs(size):
            obs=cached(run,split,condition)
            if obs is not None:z[run.method].append(obs)
        data[condition]={k:aggregate(v) for k,v in z.items()}
    contrasts={}
    for mode in ('base','recall'):
        for left,right in [('paired','shuffle'),('paired','uniform'),('paired','vanilla'),('paired','exact'),
                ('paired','hard'),('paired','uncertain'),('opportunity','decoupled'),('opportunity','own'),
                ('opportunity','paired'),('opportunity','vanilla'),('vanilla','uniform')]:
            if left=='paired' and right=='shuffle':what=CRITICAL+(('invalid','main'),('leak','unknown'),('corrected','main'))
            else:what=(('joint','main'),)
            a,b=(mode+'/'+m for m in (left,right))
            contrasts[a+' vs '+b]=contrast(data,size,split,a,b,what)
    for a,b in [('base/signal','base/signalshuffle'),('base/signal','base/paired'),('base/signal','base/vanilla'),
                ('recall/paired','recall/twin'),('base/relative','base/jointnorm'),('base/paired','base/ppo'),('base/ppo','base/vanilla'),('base/paired+low','base/shuffle+low'),
                ('base/paired+anchor','base/shuffle+anchor'),('base/paired+anchor','base/paired+low'),
                ('recall/vanilla','base/vanilla'),('recall/paired','base/paired'),('frozen/recall','frozen/base'),
                ('recall/vanilla','frozen/recall'),('recall/vanilla','base/sft'),('recall/vanilla','base/dpo')]:
        contrasts[a+' vs '+b]=contrast(data,size,split,a,b,
            CRITICAL+tuple(('joint',condition) for condition in ('paraphrase','dialogue','prose','probe')))
    return dict(size=size,split=split,data=data,comparisons=contrasts)


def family(rows,split):
    assert [r['size'] for r in rows]==list(SIZES)
    table={}
    for label in rows[0]['comparisons']:
        estimates=[z['comparisons'][label] for z in rows]
        if any(not h.get('main_joint') for h in estimates):continue
        ps=holm([h['main_joint']['p'] for h in estimates])
        family='primary' if label=='base/paired vs base/shuffle' else 'secondary'
        summary=dict(family=family)
        for b,stat,adjusted in zip(SIZES,estimates,ps,strict=True):
            joint=stat['main_joint']
            seen=all(c+'_'+k in stat for k,c in CRITICAL)
            answer=dict(holm=adjusted,joint=joint,complete=seen)
            if seen:
                answer.update(gates={f'{c}_{k}':stat[c+'_'+k]['within'] for k,c in CRITICAL[1:]})
                answer['pass']=bool(adjusted<.05 and joint['delta']>0 and all(answer['gates'].values()))
            summary[b]=answer
        table[label]=summary
    if split=='test':assert table.get('base/paired vs base/shuffle') and all(table['base/paired vs base/shuffle'][b]['complete'] for b in SIZES)
    return table


def run(split):
    verify_holdout(split)
    both=[]
    for b in SIZES:
        out=summarize(split,b)
        print(split,b,'columns by condition', {c:sum(len(y['seeds']) for y in x.values()) for c,x in out['data'].items()},flush=True)
        both.append(out)
        write(HERE/split/f'scores-{b}.json',out)
    joint=family(both,split)
    write(HERE/split/'contrasts.json',joint)
    for k,z in joint.items():
        print(z['family'],k,*[(b,round(z[b]['joint']['delta']*100,2),round(z[b]['holm'],4),z[b].get('pass')) for b in SIZES])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['dev','test'],default='dev')
    run(p.parse_args().split)
