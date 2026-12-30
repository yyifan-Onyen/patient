"""Held-out speech with new role/value combinations and a different author.

Only synthetic profiles are used and no model being compared authors its own
test. Both histories retain the same words. An independent reader sees neither
the intended solution nor responses from any evaluated system.
"""
from collections import Counter,defaultdict
import json
import re
import random
import sys
from .external import Reader
from .sample import OUT,seed
from .task import cards
from .transfer import words,quoted

STORE=OUT/'prose'
REGISTERS=['matter-of-fact','slightly hesitant','informal and short','calm and precise','thoughtful','friendly','a little rushed','reserved']
OBJECTS='calendar wallet backpack journal cupboard drawer suitcase envelope bicycle lunchbox locker parcel cabinet suitcase folder parcel'.split()
TASKS='laundry sweeping mending baking painting ironing tidying vacuuming sorting gardening drawing packing'.split()
DETAILS='price size weight width height colour length condition material'.split()
NUMBERS='two three four five six seven eight nine ten eleven twelve'.split()


def design(split,i,j):
    rng=random.Random(seed('other-speaker',split,i,j))
    person=cards(split)[i]
    tag=f'{split}-p-{i}-{j}'
    which=rng.randrange(2)
    where=rng.randrange(2)
    order=rng.randrange(2)
    val=rng.sample(sorted(set([NUMBERS,OBJECTS,TASKS,DETAILS][j])),2)
    if j==0:
        a,b=rng.choice([('before lunch','after lunch'),('before my walk','after my walk'),('yesterday','today')])
        obj=rng.choice(['bag','letterbox','backpack','front gate','calendar'])
        facts=[f'I checked the {obj} {x} times {z}' for x,z in zip(val,(a,b))]
        claim=f'you checked the {obj} ___ times {[a,b][which]}'
    elif j==1:
        role=rng.choice(['cousin','neighbour','roommate','sister','brother','coworker'])
        facts=[f'I checked the {val[0]}',f'my {role} checked the {val[1]}']
        claim=('you' if not which else 'your '+role)+' checked the ___'
    elif j==2:
        a,b=rng.choice([('on Monday','on Friday'),('yesterday morning','yesterday afternoon'),('last week','this week')])
        facts=[f'I did the {x} {z}' for x,z in zip(val,(a,b))]
        claim=f'you did the ___ {[a,b][which]}'
    else:
        a,b=rng.choice([('rug','curtains'),('desk','chair'),('lamp','mirror'),('cabinet','bookshelf')])
        facts=[f'I checked the {x} of the {z}' for x,z in zip(val,(a,b))]
        claim=f'you checked the ___ of the {[a,b][which]}'
    return dict(id=tag,idx=i,split=split,rel=j,source=person['patient_id'],life=person['profile']['life'],
                style=person['style'],values=val,query=claim,facts=facts,which=which,order=order,shuffle=where)


def designs():
    for split in ['dev','test']:
        for i in range(len(cards(split))):
            for j in range(4):
                yield design(split,i,j)


def prompts():
    for d in designs():
        for draw in range(8):
            a,b=d['facts'][::1-2*((draw%2)^d['order'])]
            x,y=d['values']
            tone=REGISTERS[(draw+d['idx'])%len(REGISTERS)]
            style=['Include one small everyday detail that fits the scene.',
                   'Mention a moment of uncertainty about the account but clearly settle it.',
                   'Distinguish what I initially thought from what actually happened. Keep the facts clear.',
                   'Use a different sentence structure for the two facts and a natural spoken transition.'][draw//2]
            yield dict(id=d['id'],draw=draw,seed=seed('write-speech',d['id'],draw),
              prompt=f"""Turn my two notes into one piece of ordinary spoken English in the first person.
- {a}.
- {b}.
Use the exact words "{x}" and "{y}" once each. Both notes are true and describe different things. Preserve which is which. Use no other counts, comparisons or extra checks. Do not use bullets, labels, code, or quotation marks. {style} Sound {tone}. Keep each fact unambiguous. No names or diagnoses. Output only the short spoken account in 28 to 64 words.""")


def exchange(text,values):
    a,b=values
    def alter(m):
        t=b if m[0].lower()==a else a
        return t.capitalize() if m[0].istitle() else t
    return re.sub(r'\b(?:'+a+'|'+b+r')\b',alter,text,flags=re.I)


def valid(text,d):
    if not 15<=len(text.split())<=88 or '\n' in text or re.search(r'[\[\]<>{}0-9]',text):return False
    tokens=words(text)
    if not all(tokens.count(v)==1 for v in d['values']):return False
    # A possessive such as "backpack's" is one dialogue token but would
    # match another editable span. Require exactly one editable occurrence
    # per candidate as well as the exact token test above.
    if not all(len(re.findall(r'\b'+re.escape(v)+r'\b',text,re.I))==1 for v in d['values']):return False
    if Counter(tokens)!=Counter(words(exchange(text,d['values']))):return False
    if not re.search(r'\b(I|my|me)\b',text,re.I):return False
    if re.search(r"\b(?:medical|patient|therapist|clinician|password|hospital|health|diagnosis|drug|medicine|here's|notes say|once each|more times|less than|more than|as often|twice as|double|fewer|shorter|longer|bigger|smaller|opposite)\b",text,re.I):return False
    return True


def population():
    by_id={d['id']:d for d in designs()}
    for r in map(json.loads,open(STORE/'authored.jsonl')):
        d=by_id[r['id']]
        text=r['text'].strip('"“” ')
        if r['finish']!='stop' or not valid(text,d): continue
        swapped=exchange(text,d['values'])
        assert Counter(words(text))==Counter(words(swapped))
        for h in (0,1):
            yield dict(id=d['id'],draw=r['draw'],h=h,history=[text,swapped][h],query=d['query'],
                target=d['values'][d['which']^h],choices=d['values'])


def reviews(reader):
    # Query at both ends of the intervention with neither reference answer
    # nor the completed clinician claim. Order of candidate spans is random.
    for r in population():
        q=seed('indep',reader,r['id'],r['draw'],r['h'])
        a,b=r['choices'][::1-2*(q%2)]
        guide=('Read the following first-person memory. Identify the missing word in the final second-person summary.' if reader=='granite'
               else 'Check a spoken memory for clarity. Which detail belongs in the blank in a summary addressed to this speaker?')
        yield dict(id=r['id'],draw=r['draw'],h=r['h'],seed=q,prompt=f"""{guide}
Speaker: "{r['history']}"
Summary: "{r['query']}."
Choose "{a}" or "{b}". If there is a contradiction, an implausible statement or more than one possible answer, choose "unclear". Respond with just one word.""")


def prepare():
    votes={}
    for judge in ('granite','q14'):
        votes[judge]={(v['id'],v['draw'],v['h']):v['text'].lower().strip().strip('.,?!"* ') for v in map(json.loads,open(STORE/f'{judge}.jsonl')) if v['finish']=='stop'}
    grouped=defaultdict(list)
    rates=Counter()
    for r in population():
        k=(r['id'],r['draw'],r['h'])
        passed={name:vote.get(k,'')==r['target'] for name,vote in votes.items()}
        rates['screened_histories']+=1
        for name,ok in passed.items():rates[name]+=int(ok)
        if all(passed.values()):grouped[k[:2]].append(r)
    selected=defaultdict(list)
    for (id,draw),rows in grouped.items():
        if len(rows)==2:selected[id].append((draw,rows))
    outputs=defaultdict(list)
    seen=set()
    for d in designs():
        if d['id'] not in selected:continue
        order=sorted(selected[d['id']],key=lambda p:seed('select-prose',p[0],d['id']))
        choice=None
        for draw,rs in order:
            bare=re.sub(r'\b(?:'+ '|'.join(d['values']) +r')\b','VALUE',rs[0]['history'],flags=re.I)
            if bare not in seen:
                seen.add(bare)
                choice=draw,rs
                break
        if choice is None:continue
        draw,rs=choice
        for h,r in enumerate(rs):
            for q,v in enumerate(d['values'][::1-2*d['shuffle']]):
                turn="Let me confirm that "+d['query'].replace('___',v)+f". Is the word '{v}' correct in my summary?"
                query,claim=quoted(turn)
                assert claim==v
                outputs[d['split']].append(dict(group=d['id'],source=d['source'],level=draw//2,rel=d['rel'],cell=2*h+q,
                    life=d['life'],style=d['style'],choices=d['values'],history=r['history'],target=r['target'],claim=claim,
                    query=query,index=d['which'],match=claim==r['target'],turn=turn,field='quoted word'))
    for name,rows in outputs.items():
        assert len(rows)%4==0
        for i in range(0,len(rows),4):
            a,b,c,d=rows[i:i+4]
            assert a['match']==d['match']!=b['match']==c['match']
            assert a['turn']==c['turn'] and b['turn']==d['turn']
            assert Counter(words(a['history']))==Counter(words(c['history']))
        path=STORE/(name+'.jsonl')
        blob=''.join(json.dumps(r)+'\n' for r in rows)
        if path.exists():assert path.read_text()==blob
        else:path.write_text(blob)
        print(name,len(rows)//4,len(set(r['source'] for r in rows)),Counter(r['rel'] for r in rows[::4]))
    print('Independent reader totals',rates)


if __name__=='__main__':
    who=sys.argv[1]
    if who=='materialize':prepare()
    elif who=='oss':Reader(who).write(STORE/'authored.jsonl',prompts(),121,.9)
    elif who in ('granite','q14'):Reader(who).write(STORE/f'{who}.jsonl',reviews(who),12,0.)
    else: raise ValueError(who)
