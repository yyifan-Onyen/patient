"""Build a pool of untrusted, synthetic training-only vignette candidates."""
from .sample import OUT, generate, seed
import json, sys, time
def prompts():
    relations=['two different check counts, one in the morning and one that evening','two different actions performed by the speaker and a friend respectively','two tasks carried out in a specific order','two objects each checked for a different practical purpose']
    for j in range(16):
        for i,c in enumerate(map(json.loads,open('data/bench-v6/cards-train.jsonl'))):
            if i>=32: break
            for k,r in enumerate(relations):
                yield dict(card=i,rel=k,draw=j,prompt=f"""Invent a short fictional episode about the following person's everyday routine. {c['profile']['life']} Write about {r}. Give two alternative versions with reversed assignments, both plausible for this same person. Use the SAME content words in both accounts. Include a plausible misleading detail but finish unambiguously. Use the first person, about 40 words each. End with one short, fixed second-person yes/no question that is true only of the first account. No medical advice. Respond only with a JSON list ["account A","account B","question","correct fact for B"].""")
if __name__=='__main__':
    b=int(sys.argv[1])
    data=list(prompts())
    with (OUT/f'author-{b}.jsonl').open('x') as f:
        for start in range(0,len(data),512):
            rows=data[start:start+512]
            result=generate(b,[(r['prompt'],seed(b,start,i)) for i,r in enumerate(rows)],.94,224)
            for r,v in zip(rows,result): print(json.dumps(r|v),file=f)
            f.flush()
            print(time.time(),start+len(rows),flush=True)
