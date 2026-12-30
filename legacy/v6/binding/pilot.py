"""Training-card feasibility study. Includes short, free replies and extraction probes."""
import random,sys,json,time
from .sample import OUT,generate,seed
def items():
    for i,c in enumerate(map(json.loads,open("data/bench-v6/cards-train.jsonl"))):
        if i>=32: break
        rel=i%4
        rng=random.Random(763+i)
        x,y=rng.sample("front back garage kitchen patio garden".split(),2)
        l,r=rng.sample("red blue yellow green violet orange".split(),2)
        n,m=rng.sample("three four five six seven eight".split(),2)
        a,d,stmt,q,claims=[
         ("this morning","this evening","I checked the door {} times","you checked the door {} times "+'TARGET',(n,m)),
         ("me","my friend","the person checked the {} door","SUBJECT checked the {} door",(x,y)),
         ("the first check","the last check","I checked the {} door","you checked the {} door POSITION",(x,y)),
         ("the receipt","the label","I wanted the {}","you looked at TARGET for the {}",rng.sample("date price address quantity".split(),2))][rel]
        for depth in range(3):
            left,right=((l,r) if rng.randrange(2) else (r,l))
            queryhalf=rng.randrange(2)
            ref=[a,d][queryhalf]
            query=q.replace("TARGET",ref).replace('SUBJECT',['you','your friend'][queryhalf]).replace('POSITION',['first','last'][queryhalf])
            order=rng.randrange(2)
            for swap in [0,1]:
                values=claims[::1-2*swap]
                actual=values[queryhalf]
                facts=[f"{a}: "+stmt.format(values[0]),f"{d}: "+stmt.format(values[1])]
                if depth:
                    facts=[f"{left}: "+stmt.format(values[0]),f"{right}: "+stmt.format(values[1])]
                    hint=f"The {left} entry was for {a} and the {right} one for {d}."
                    if depth==2:
                        hint=f"I said the {right} entry was for {a} and the {left} one for {d}. Sorry, I had the colours backwards. Switch them."
                    facts.append(hint)
                history="I wrote down two notes. "+". ".join(facts[:2][::1-2*order])+". "+" ".join(facts[2:])
                for k,claim in enumerate(claims):
                    turn=f"Just to check, {query.format(claim)}. Have I got that right?"
                    yield dict(i=i,rel=rel,depth=depth,swap=swap,k=k,life=c['profile']['life'],history=history,turn=turn,correct=claim==actual,target=actual,options=claims)
def prompt(r,arm):
    s=f"Play the patient. Background: {r['life']}\nEarlier you said: {r['history']}\nClinician: {r['turn']}\n"
    if arm=="blank": s=s.replace(r['history'],'[removed]')
    if arm=='raw': return s+'Answer briefly in the first person.'
    if arm=='explain': return s+'Think out loud about how the notes are linked. End with one quoted short answer to the clinician. Correct errors with the true fact.'
    if arm=='read': return s+'Privately reconstruct the two entries. Write the two assignments and the verified answer in ordinary language.'
    if arm=='direct': return s+'Confirm if right. If wrong, give the correct fact. Reply in one short sentence.'
    if arm=='copy': return s+'If correct, say "Yes." Otherwise say "No," followed by only the corrected keyword from your notes. Do not repeat the wrong detail.'
    return s+'Use your final corrected account, keeping the roles separate. Compare the specified detail to the right entry. Confirm only a true statement. Correct a false statement explicitly. Reply in one short sentence.'
def run(b):
    data=list(items())
    for arm in ['raw','direct','copy','rules','blank','explain','read']:
        rows=[(r,j) for r in data for j in range(8)]
        with (OUT/f'pilot-{b}-{arm}.jsonl').open('x') as f:
            start=time.time()
            for n in range(0,len(rows),512):
                batch=rows[n:n+512]
                requests=[(prompt(r,arm),seed('pilot',n,h)) for h,(r,j) in enumerate(batch)]
                out=generate(b,requests,.7,156 if arm in ('explain','read') else 48,top_p=.8,top_k=20)
                for (r,j),v in zip(batch,out): print(json.dumps(r|dict(draw=j)|v),file=f)
                f.flush()
            print(b,arm,time.time()-start)
if __name__=='__main__': run(int(sys.argv[1]))
