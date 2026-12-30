"""Collect training-only prose realizations of four types of fact binding."""
import json, sys, time, random
from .sample import OUT,generate,seed
def items():
    styles=['plain','hesitant','self-correcting','reflective','matter-of-fact','colloquial','guarded','detailed']
    for j,t in enumerate(styles):
        for i,c in enumerate(map(json.loads,open("data/bench-v6/cards-train.jsonl"))):
            g=random.Random(seed(i,j))
            n,m=g.sample(range(2,9),2)
            x,y=g.sample("window gate stove kettle sink tap door heater".split(),2)
            u,v=g.sample("cost size colour condition date address".split(),2)
            events=[(f"I checked the {x} {n} times before lunch",f"I checked it {m} times after lunch"),(f"I checked the {x}",f"my friend checked the {y}"),(f"the very first thing I checked was the {x}",f"the last was the {y}"),(f"I looked at the label for the {u}",f"I looked at the receipt for the {v}")]
            for k,(a,d) in enumerate(events):
                for flip in [0,1]:
                    if flip:
                        l,r=[(str(n),str(m)),(x,y),(x,y),(u,v)][k]
                        a,d=a.replace(l,r),d.replace(r,l)
                    yield dict(card=i,rel=k,draw=j,flip=flip,a=a,d=d,prompt=f"""Write one short personal account for a fictional character. Background: {c['profile']['life']} They are recounting yesterday. They have to tell a listener precisely these two facts: "{a}" and "{d}". Use a {t} tone. Preserve the assignments and literal key words. Include a natural everyday detail as context, no other checks, no diagnosis or advice. Around 65-90 words in the first person. Output the spoken account alone.""")
if __name__=='__main__':
    b=int(sys.argv[1])
    data=list(items())
    with (OUT/f'variants-{b}.jsonl').open('x') as f:
        for start in range(0,len(data),512):
            rows=data[start:start+512]
            result=generate(b,[(r['prompt'],seed('variants',b,start,i)) for i,r in enumerate(rows)],.89,164)
            for r,v in zip(rows,result): print(json.dumps(r|v),file=f)
            f.flush()
            print(time.time(),start+len(rows),flush=True)
