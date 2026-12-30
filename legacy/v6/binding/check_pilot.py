"""Approximate diagnostics only. Disallow generic denials."""
import re, json
from .sample import OUT
from collections import Counter
from math import prod
def check(s,r):
    words=re.findall('[a-z]+',s.lower())
    if not words: return False
    if r['correct']: return words[0] in ('yes','yeah','yep','correct','right')
    return words[0] in ('no','nope','actually','not') and r['target'] in words
if __name__=='__main__':
    assert not check("No.",dict(correct=False,target='four')) and check('No, four.',dict(correct=False,target='four'))
    for p in sorted(OUT.glob('pilot-*.jsonl')):
        data=list(map(json.loads,open(p)))
        if len(data)!=3072: continue
        a=[check(r['text'],r) for r in data]
        fmt=[]
        for j in range(3):
            s=[v for r,v in zip(data,a) if r['depth']==j]
            fmt.append([round(sum(s)/len(s),3), round(sum(prod(sum(s[i+k:i+k+8])/8 for k in range(0,32,8)) for i in range(0,len(s),32))/32,3)])
        print(p.name,fmt, Counter(r['text'] for r in data if not r['correct']).most_common(3))
