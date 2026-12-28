"""Read-only, run-local progress and sampling diversity audit."""
import json
from collections import Counter
from .sample import OUT
from .task import cases
from statistics import mean
def summarize(d,rows):
    files=sorted(d.glob('draw-*.json'))
    if not files:return
    steps=[]
    for path in files:
        samples=json.loads(path.read_text())['samples']
        yes=sum(v[1].strip().lower()=='yes.' for v in samples)/256
        active=sum(len({v[3] for v in samples[i:i+8]})>1 for i in range(0,256,8))/32
        hit=mean(v[3] for v in samples)
        a,b=[mean(v[3] for v in samples if rows[v[0]]['match']==bool(flag)) for flag in (0,1)]
        steps.append([hit,active,yes,a,b])
    print(d.name, len(files),' / '.join(','.join(f'{mean(s):.2f}' for s in zip(*steps[i:i+16])) for i in range(0,len(steps),16)))
if __name__=='__main__':
    rows=cases('train')
    print('Every 16 steps: reward, informative fraction, yes, correction, confirmation')
    for f in sorted(OUT.glob('*/spec.json')):
        if 'smoke' not in f.parent.name:summarize(f.parent,rows)
