"""Audit output-form failures with exact, proposal-blind span completion.

No alternative list or target is used to find the filled token. The only
fallback is an exact copy of the supplied statement with one substituted
word. No semantic matching or permissive last-line rule is used.
"""
import argparse
from collections import Counter
from functools import lru_cache
import json
import re
from statistics import mean

from .assessment import TRIALS
from .analysis import write,verify_holdout,aggregate
from .grid import all_runs
from .results import stats,record_path,material,score
from .sample import OUT
from .task import cases
from .transfer import observed,quoted

HERE=OUT/'filled'
SINGLE=re.compile(r'\W*([a-zA-Z0-9]+)\W*')
WRAP=r"""[\s*'"“”‘’()[\]~]*"""
TAIL=r"""[\s*'"“”‘’()[\]~.,!?]*"""


@lru_cache(maxsize=16000)
def pattern(query):
    assert query.count('___')==1
    normalized=' '.join(query.replace('’',"'").strip().split()).rstrip('.!?')
    a,b=normalized.split('___')
    # Literal prefix and suffix, with mild Markdown emphasis allowed.
    return re.compile(WRAP+re.escape(a)+WRAP+'([A-Za-z0-9]+)'+WRAP+re.escape(b)+TAIL,re.I)


def project(text,finish,query):
    if finish!='stop':return '','unfinished'
    m=SINGLE.fullmatch(text)
    if m:return m[1].lower(),'word'
    normalized=' '.join(text.replace('’',"'").split())
    m=pattern(query).fullmatch(normalized)
    if m:return m[1].lower(),'completed'
    return '','invalid'


def replay(rows,seen,kind):
    """Offline descriptive audit of actual trainer outputs."""
    counts=Counter()
    for i,text,stop,raw,*_ in seen:
        r=rows[i]
        q,proposal=observed(r['turn'])
        v,k=project(text,stop,q)
        counts[k]+=1
        counts['total']+=1
        counts['reward']+=int(raw)
        counts['factual']+=int(v==r['target'])
        counts['recovered']+=int(k=='completed' and v==r['target'])
        counts['lost_train']=counts['lost_train']+int(bool(raw) and v!=r['target'])
    return dict(counts)


def history(name):
    folder=OUT/name
    done=json.loads((folder/'done.json').read_text())
    n=done['steps']
    rows=cases('train')
    curve=[]
    for t in range(n):
        data=json.loads((folder/f'draw-{t:03d}.json').read_text())['samples']
        line=replay(rows,data,'train')
        assert line['total']==256
        curve.append(line)
    last=sum((Counter(x) for x in curve[-8:]),Counter())
    result=dict(steps=curve,tail=dict(last),n=n)
    write(HERE/'training'/(name+'.json'),result)
    print(name,'last8',last['total'],last['reward'],last['completed'],last['recovered'],last['factual'])
    return result


def parse(rows,kind,samples):
    get=quoted if kind in ('dialogue','prose') else observed
    q=[get(x['turn']) for x in rows]
    stats_by=Counter()
    new=[]
    for row in samples:
        r=rows[row['idx']]
        query,proposal=q[row['idx']]
        assert proposal==r['claim']
        token,tag=project(row['text'],row['finish'],query)
        if tag=='completed':
            new.append(row|dict(text=token))
        else:new.append(row)
        stats_by[tag]+=1
        if token==r['target']:stats_by[tag+'_correct']+=1
    return new,dict(stats_by)


def evaluate(run,split,kind):
    args=run.args(split,kind)
    p=record_path(*args)
    if not p.is_file():return None
    rows=material(split,kind)
    original=score(*args)
    parsed,counts=parse(rows,kind,list(map(json.loads,p.open())))
    x=stats(rows,parsed,'recall',kind,split,run.trial)
    x.update(trial=run.trial,name=run.name,counts=counts,strict=original['metrics'])
    increase=x['metrics']['hit']-original['metrics']['hit']
    assert abs(increase-counts.get('completed_correct',0)/len(parsed))<1.e-9
    assert x['metrics']['joint']+1.e-11>=original['metrics']['joint']
    write(HERE/split/kind/run.name/f'{run.trial}.json',x)
    print(run.name,kind,'strict and with exact statement',
          *[round(100*v,2) for v in [original['metrics']['joint'],x['metrics']['joint'],increase]])
    return x


def available(split,b,kind):
    data={}
    for run in all_runs(b):
        if run.mode!='recall':continue
        z=evaluate(run,split,kind)
        if z is not None:data.setdefault(run.method,[]).append(z)
    write(HERE/split/kind/f'report-{b}.json',{method:aggregate(v) for method,v in data.items()})


def checks():
    for split in ['train','dev','test']:
        for kind in ('main','paraphrase'):
            for row in material(split,kind):
                query,claim=observed(row['turn'])
                fact=row['target']
                statement=query.replace('___',fact)
                assert project(statement,'stop',query)==(fact,'completed')
                assert project(query.replace('___','**'+fact+'**')+'.','stop',query)==(fact,'completed')
                assert project(fact+'.','stop',query)==(fact,'word')
                for corrupt in ('No. '+statement,statement+' yesterday',statement+' or something',
                                query.replace('___','not '+fact),query.replace('___','two words')):
                    assert not project(corrupt,'stop',query)[0]
                assert not project(statement,'length',query)[0]
        if split!='train':
            for row in material(split,'dialogue'):
                query,claim=quoted(row['turn'])
                assert project(query.replace('___',row['target']),'stop',query)[0]==row['target']
    print('Exact span, corrupt-context and truncation checks passed.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['dev','test'],default='dev')
    p.add_argument('--audit',action='store_true')
    p.add_argument('--conditions',nargs='+',default=['main'],choices=('main','paraphrase','dialogue','prose'))
    a=p.parse_args()
    if a.audit:
        checks()
        for f in sorted(OUT.glob('recall-*/done.json')):
            if (f.parent/'draw-000.json').exists():history(f.parent.name)
    verify_holdout(a.split)
    for cond in a.conditions:
        for b in (4,8):available(a.split,b,cond)
