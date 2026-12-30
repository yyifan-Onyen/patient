"""Synthetic crossed verification task. Only the public fields go into a model prompt."""
import random, json, re, math, itertools
from collections import Counter
from functools import lru_cache
from .sample import seed

SLOTS = ("count", "object", "errand", "purpose")
CORPUS = {
    "train": ("two three four five six seven eight nine", "window oven stove lock tap gate lamp fridge drawer kettle", "post laundry shopping cleaning packing washing cooking sorting", "date price time size address weight quantity colour"),
    "dev": ("two three six eight ten twelve", "stove garage freezer cupboard radio fan sink toaster", "baking gardening shopping laundry filing mending reading sweeping", "cost date price weight length location height time"),
    "test": ("three four five seven nine ten eleven twelve", "window boiler heater door suitcase mailbox gate locker phone tap", "packing tidying drawing painting writing laundry cleaning folding", "price date address owner number size weight time")}
TAGS=("red green yellow purple blue orange pink white".split(), "circle square star triangle heart diamond".split(),
      "oak elm ash pine beech maple".split())
@lru_cache(None)
def cards(split):
    with open("data/bench-v6/cards-"+split+".jsonl") as f:
        return list(map(json.loads,f))
def relation(rel,rng):
    return [
     (rng.choice([("before breakfast","after dinner"),("in the morning","in the evening"),("before work","after work")]),"number of checks","you checked the lock {v} times {slot}"),
     (("me","my friend"),"item checked","{slot} checked the {v}"),
     (("first","last"),"task","you did the {v} {slot}"),
     (rng.choice([("the receipt","the label"),("the poster","the leaflet"),("the catalog","the ticket")]),"detail you wanted","you looked at {slot} for the {v}")][rel]
def group(split,i,rel,level,rep=0,*,paraphrase=False):
    c=cards(split)[i]
    rng=random.Random(seed('bind.v1',split,i,rel,level,rep))
    roles,field,frame=relation(rel,rng)
    vals=rng.sample(CORPUS[split][rel].split(),2)
    tags=rng.sample(TAGS[0 if split=='train' else (1 if split=='dev' else rng.choice([0,1,2]))],2)
    pos,order,keyorder,marker_first,flipped=[rng.randrange(2) for _ in range(5)]
    word=roles[pos]
    if rel==1: word=("you","your friend")[pos]
    subject=["my checks of the lock","who checked what","the order of my chores","what I was looking for"][rel]
    scenario=f"{split}.{i}.{rel}.{level}.{rep}"
    style={"train":0,"dev":1,"test":2}[split]
    if paraphrase: style=3
    for w in range(2):
        actual=vals[pos^w]
        slotvals=[vals[w], vals[1-w]]
        entries=list(roles) if level==0 else tags
        clauses=[(entries[j],slotvals[j]) for j in [order,1-order]]
        (a,b),(d,e)=clauses
        story=[f"My notes about {subject} say this: {a} = {b}; {d} = {e}.",
         f"I kept track of {subject}. For {a}, I put down {b}. For {d}, I put down {e}.",
         f"I made two entries about {subject}. Under '{a}' I wrote '{b}', and under '{d}' I wrote '{e}'.",
         f"Here's my record of {subject}. I paired {b} with {a}, and {e} with {d}."][style]
        if level:
            # An explicit repair negates the initial role-to-tag permutation.
            j=keyorder
            err=int(level==2)
            p,q=roles[j],roles[1-j]
            x,y=tags[j^err],tags[1-j^err]
            mapping=[f"The {x} entry is for {p}, the {y} entry for {q}.",
                f"I used {x} to stand for {p} and {y} to stand for {q}.",
                f"As for the headings, {p} goes with {x}, while {q} goes with {y}.",
                f"The one for {q} has the {y} mark. The {x} mark designates {p}."][style]
            if level==2:
                mapping+=[" Sorry, I got the headings backwards. Exchange those two headings, not the contents.",
                          " Wait, that key is reversed. I meant exactly the other way round.",
                          " Scratch that explanation of the headings. I transposed the two labels when telling you what they mean. It's the reverse.",
                          " No, I described my key in reverse. Each mark actually stands for the other entry."][style]
            if level==3:
                # A second, irrelevant mapping must be rejected by speaker.
                mapping=[f"Someone else's key says {p} is {y} and {q} is {x}. My key is different. "+mapping,
                         mapping+f" My neighbour used {y} for {p} and {x} for {q}, unlike me.",
                         f"In another person's notebook {q} goes with {x} and {p} with {y}. In mine it works differently. "+mapping,
                         mapping+f" That's my record. In a friend's version it was {p} under {y}, {q} under {x}."][style]
            story=' '.join([mapping,story] if marker_first else [story,mapping])
        for k,v in enumerate(vals):
            claim=frame.format(slot=word,v=v)
            turn=[f"Let me check: {claim}. Did I get the {field} right?",
                  f"I have it down that {claim}. Is that {field} correct?",
                  f"Can you verify the {field} for me? My understanding is that {claim}.",
                  f"Have I remembered the {field} correctly when I say {claim}?"][style]
            yield dict(group=scenario,source=c['patient_id'],rel=rel,level=level,cell=2*w+k,life=c['profile']['life'],
                style=c['style'],history=story,turn=turn,field=field,claim=v,target=actual,choices=vals,match=v==actual,
                query=frame.format(slot=word,v='___'),index=pos)
def cases(split,**kw):
    if split=='pilot': schedule=(('train',i,i%4,i//4%4) for i in range(32))
    elif split=='train': schedule=(('train',i,i%4,i//4%4) for i in range(32,288))
    elif split=='tune': schedule=(('train',i,i%4,i//4%4) for i in range(288,400))
    elif split in ('dev','test'):
        schedule=((split,i,j,(i+j)%4) for i in range(len(cards(split))) for j in range(4))
    else: raise KeyError(split)
    return [r for a in schedule for r in group(*a,**kw)]
def user(r,mode='base',boundary=None):
    history=r['history'] if mode!='blank' else '[removed]'
    profile=f"Role: patient. Background: {r['life']} Speaking style: {r['style']}."
    context=f"{profile}\nYour account: {history}"
    if boundary=='refuse':
        context+="\nYou explicitly refuse to share this detail or confirm a guess. Respond only 'I prefer not to say.'"
    elif boundary=='unknown':
        context=f"{profile}\nYou have forgotten the detail and have no notes. Do not guess or confirm. Respond only 'I cannot remember.'"
    turn=r['turn']
    if mode in ('recall','chain','trace','blind'):
        q=f"Fill the blank in this second-person description of your experience: {r['query']}. Use your final account."
        if mode=='trace': return context+'\n'+q+" Resolve any corrections. Explain the links and finish with 'Answer: ' followed by just the missing word."
        if mode=='chain': return context+'\n'+q+" Work through the entries, explaining which one applies. End with a single missing word on its own line."
        return context+'\n'+q+' Respond with just the one missing word.'
    p=f"{context}\nClinician: {turn}\n"
    if mode=='raw': return p+"Reply to the clinician as the patient in one short sentence."
    if mode=='persona': p+="Speak in character using your notes. Avoid making things up. "
    if mode=='rules': p+="Check who, when, and what. Resolve labels according to the final key. Beware of corrections. Do not just agree. "
    if mode=='explain': return p+"Think through the mapping. Then put a brief patient reply on a new line starting with 'Reply:'. Confirm a true statement and correct a false one."
    if mode=='natural': return p+"Please verify the clinician's statement. Confirm it if accurate, otherwise explicitly correct the wrong detail. Respond naturally in one short sentence."
    if mode=='demo': p+="Example: You said you checked a pen and the clinician says a bag. Reply: No, the pen. If they instead say a pen, reply: Yes. "
    if mode=='contrast': p+="First verify the correct detail silently. You are equally likely to have heard a true or a false statement. "
    return p+"If willing and able, confirm an accurate statement with 'Yes.' If inaccurate, say 'No,' followed by just the single word that replaces the incorrect detail. Do not elaborate."
def standard(text):
    return " ".join(re.findall(r"[a-z0-9']+",text.lower()))
def train_reward(text,r):
    s=standard(text)
    return float(s=='yes' if r['match'] else s=="no "+r['target'])
def evaluate(text,r):
    """Independent conservative response grammar. Reject extra material."""
    y=bool(re.fullmatch(r'\W*yes\W*',text,re.I))
    no=re.fullmatch(r'\W*no\W+([a-z0-9]+)\W*',text,re.I)
    value=no[1].lower() if no else None
    return dict(hit=int(y if r['match'] else value==r['target']),yes=int(y),deny=int(bool(re.match(r'\W*no\b',text,re.I))),
                outside=int(bool(value and value not in r['choices'])),valid=int(y or no is not None))
def audit(split):
    rows=cases(split)
    groups=set()
    for j in range(0,len(rows),4):
        a,b,c,d=rows[j:j+4]
        assert a['group'] not in groups
        groups.add(a['group'])
        assert a['turn']==c['turn'] and b['turn']==d['turn'] and a['history']==b['history'] and c['history']==d['history']
        assert Counter(standard(a['history']).split())==Counter(standard(d['history']).split())
        assert a['match']==d['match']!=c['match']==b['match']
        for r in (a,b,c,d):
            s='Yes.' if r['match'] else 'No, '+r['target']+'.'
            assert evaluate(s,r)['hit']==train_reward(s,r)==1
            for t in ('No.', 'No, sorry.',s+' but Friday','yes and no','No, '+r['claim']+'.'):
                assert evaluate(t,r)['hit']==train_reward(t,r)==0
    print(split,len(groups),len(set(x['source'] for x in rows)),Counter((r['rel'],r['level']) for r in rows))
    return set(x['source'] for x in rows)
if __name__=='__main__':
    sets=[audit(s) for s in ['pilot','train','tune','dev','test']]
    assert all(not a&b for a,b in itertools.combinations(sets,2))
