"""Training-only BM25 retrieval over successful, scored patient answers."""
from collections import Counter,defaultdict
from functools import lru_cache
from heapq import nlargest
from math import log
import hashlib,json
from .task import cases,user,evaluate,train_reward,standard
from .sample import OUT


def tokens(r):
    return standard(r['history']+' '+r['turn']).split()


@lru_cache(maxsize=8)
def index(b,t):
    rows=cases('train')
    labels={}
    path=OUT/f'train-{b}-base-{t+100}.jsonl'
    signatures=[hashlib.sha256(user(r).encode()).hexdigest() for r in rows]
    for n,d in enumerate(map(json.loads,open(path))):
        i=d['idx']
        assert (i,d['k'],d['prompt_hash'])==(n//32,n%32,signatures[i])
        if i in labels:continue
        y=d['text']
        if d['finish']=='stop' and evaluate(y,rows[i])['hit'] and train_reward(y,rows[i]):
            labels[i]=y
    assert n==32767
    freq={i:Counter(tokens(rows[i])) for i in labels}
    m=sum(sum(x.values()) for x in freq.values())/len(freq)
    doc=Counter(k for x in freq.values() for k in x)
    postings=defaultdict(list)
    for i,bag in freq.items():
        length=sum(bag.values())
        for word,f in bag.items():
            w=log(1+(len(freq)-doc[word]+.5)/(doc[word]+.5))
            postings[word].append((i,w*f*2.2/(f+1.2*(.25+.75*length/m))))
    examples={i:'Account: '+rows[i]['history']+'\nClinician: '+rows[i]['turn']+'\nPatient: '+a for i,a in labels.items()}
    return postings,examples


def retrieve(r,mode,n=3):
    _,b,t=mode.split('_')
    postings,examples=index(int(b),int(t))
    scores=defaultdict(float)
    for word in sorted(set(tokens(r))):
        for i,w in postings.get(word,()):scores[i]+=w
    ids=nlargest(n,scores,key=lambda i:(scores[i],-i))
    assert len(ids)==n
    return ('Examples from unrelated interviews follow. Use them for response style only.\n\n'+
            '\n\n'.join(examples[i] for i in ids)+'\n\nNow reply in this interview.\n'+user(r,'base'))
