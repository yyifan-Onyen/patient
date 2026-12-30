"""Characterize exposure independently of policy scores.

Templates are fixed by split. We also audit unobserved values, semantic keys,
and word-level overlap after removing profile/style and verification boilerplate.
"""
from collections import Counter,defaultdict
from itertools import combinations
from .sample import OUT
from .task import cases,standard
from .transfer import observed,words,checked
from .learn import dump


def grams(text):
    tokens=words(text)
    return set(zip(tokens,tokens[1:],tokens[2:]))


def phrase_index(data):
    inv=defaultdict(set)
    units=[]
    for d in data:
        g=grams(d['history'])
        for item in g:inv[item].add(len(units))
        units.append(g)
    def nearest(history):
        s=grams(history)
        nearby={idx for key in s for idx in inv.get(key,())}
        return max((len(s&units[i])/len(s|units[i]) for i in nearby),default=0.)
    return nearest


def signatures(r):
    q,x=observed(r['turn'])
    return [
        (r['rel'],frozenset(r['choices'])),
        (q,frozenset(r['choices'])),
        (q,r['level'],frozenset(r['choices']))
    ]


def describe():
    train=cases('train')
    sig=[set(s) for s in zip(*(signatures(r) for r in train[::4]))]
    known={w for r in train for w in r['choices']}
    nearest=phrase_index(train[::2])
    personal={s:{r['source'] for r in cases(s)} for s in ('pilot','train','tune','dev','test')}
    for a,b in combinations(personal,2):assert not personal[a].intersection(personal[b])
    data={}
    counts={}
    for split in ['dev','test']:
        examples=cases(split)
        info={}
        total=Counter()
        for i in range(0,len(examples),4):
            r=examples[i]
            overlap=[int(x in ok) for x,ok in zip(signatures(r),sig,strict=True)]
            jaccard=max(nearest(t['history']) for t in examples[i:i+4:2])
            stats=dict(pair_seen=overlap[0],slot_pair_seen=overlap[1],same_structure_seen=overlap[2],
                   new_word=int(bool(set(r['choices'])-known)),jaccard_above_half=int(jaccard>=.5),
                   repeated_prompt=int(any(t['history']==r['history'] for t in train)),episodes=1)
            total.update(stats)
            info[r['group']]=stats|dict(max_jaccard=jaccard)
        # The source mapping and grouping are construction checks only.
        aux=checked(split)
        counts[split]=dict(**total,max_jaccard=max(v['max_jaccard'] for v in info.values()),
               sources=len(personal[split]),dialogue=len(aux)//4,
               dialogue_sources=len(set(r['source'] for r in aux)))
        data[split]=info
    return dict(episodes=data,summary=counts)


if __name__=='__main__':
    d=describe()
    dump(OUT/'overlap.json',d)
    print(d['summary'])
