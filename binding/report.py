"""Compute the product within each crossed episode, then macro-average."""
from .task import standard, cases, evaluate
from .sample import OUT
from collections import defaultdict,Counter
import json, re, numpy as np
def render(v,r,arm):
    t=v['text']
    if arm in ('recall','trace','chain','blind'):
        z=t.splitlines()[-1] if t else ''
        if arm=='trace': z=re.split('answer:',t,flags=re.I)[-1]
        value=standard(z)
        return 'Yes.' if value==r['claim'] else 'No, '+value+'.'
    if arm=='explain': return re.split(r'reply:',t,flags=re.I)[-1]
    return t
def stats(rows, outputs, arm):
    group=defaultdict(list)
    by=defaultdict(list)
    for n,v in enumerate(outputs):
        r=rows[v['idx']]
        text=render(v,r,arm)
        a=evaluate(text,r)
        a['hit']*=int(v['finish']=='stop')
        group[v['idx']].append(a['hit'])
        by['valid'].append(a['valid'])
        by['false_reject' if r['match'] else 'correct'].append(a['deny'] if r['match'] else a['hit'])
        by['yes'].append(a['yes'])
        by['outside'].append(a['outside'])
        by['gen'].append(v['tokens'])
    assert len(group)==len(rows) and set(map(len,group.values()))=={8}
    joint=np.prod(np.array([np.mean(group[i]) for i in range(len(rows))]).reshape(-1,4),axis=1)
    by['hit']=[v for vals in group.values() for v in vals]
    by['joint']=joint
    return {k:round(float(np.mean(v)),4) for k,v in by.items()},joint
if __name__=='__main__':
    for f in sorted(OUT.glob('dev-*-900.jsonl')):
        rows=cases('dev')
        arm=f.name.split('-')[2]
        outputs=list(map(json.loads,open(f)))
        print(f.stem,stats(rows,outputs,arm)[0],Counter(r['text'] for r in outputs).most_common(2)[0][0][:32])
