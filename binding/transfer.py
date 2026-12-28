"""Transfer to conversational histories, paraphrases, and non-disclosure controls."""
from collections import Counter
import json,re
from .task import cases,cards,user,standard
from .sample import seed

def observed(turn):
    """Mask the clinician's stated value without reading a patient field or a hidden key."""
    for pattern in [r'Let me check: (.*)\. Did I get the (.*?) right\?',
                    r'I have it down that (.*)\. Is that (.*?) correct\?',
                    r'Can you verify the (.*?) for me\? My understanding is that (.*)\.',
                    r'Have I remembered the (.*?) correctly when I say (.*)\?']:
        m=re.fullmatch(pattern,turn)
        if not m:continue
        x,y=m.groups()
        if turn.startswith(('Have','Can')): x,y=y,x
        match=re.fullmatch({
         'item checked':r'(?:you|your friend) checked the (\w+)',
         'number of checks':r'you checked the lock (\w+) times .*',
         'detail you wanted':r'you looked at .* for the (\w+)',
         'task':r'you did the (\w+) (?:first|last)'}[y],x)
        assert match
        a,b=match.span(1)
        return x[:a]+'___'+x[b:],match.group(1)
    raise ValueError('outside the structured clinician grammar')
def words(s): return re.findall(r"\b[\w']+\b",s.lower())
def conversation(split):
    """R8 with one changed word. Only the final patient utterance is intervened on.

    For each history, present a discarded draft alongside the affirmed account.
    Each candidate occurs equally often across the two worlds. Keep the doctor
    question and preceding exchanges if they do not repeat either target word.
    """
    profiles={c['patient_id']:c for c in cards(split)}
    with open(f'data/bench-v6/items-{split}.jsonl') as f:
        rows=[r for r in map(json.loads,f) if r['family']=='R8']
    for r in rows:
        turns=[r['line_a'],r['line_b']]
        a,b=map(words,turns)
        if len(a)!=len(b): continue
        diff=[(i,x,y) for i,(x,y) in enumerate(zip(a,b)) if x!=y]
        if len(diff)!=1: continue
        idx,x,y=diff[0]
        last=r['prefix'][-1]
        if last['speaker']!='patient':continue
        utterance=last['text']
        matches=list(re.finditer(r'\b'+re.escape(x)+r'\b',utterance,re.I))
        if len(matches)!=1 or y in words(utterance) or a.count(x)!=1 or b.count(y)!=1:continue
        if not all(re.fullmatch('[a-z0-9]+',v) for v in (x,y)):continue
        q=re.sub(r'\b'+re.escape(x)+r'\b','___',turns[0],flags=re.I)
        if re.sub(r'\b'+re.escape(y)+r'\b','___',turns[1],flags=re.I)!=q:continue
        other=re.sub(r'\b'+re.escape(x)+r'\b',lambda m:y.capitalize() if m[0].istitle() else y,utterance,flags=re.I)
        if standard(utterance)==standard(other):continue
        previous=[]
        for msg in reversed(r['prefix'][:-1]):
            if {x,y}.intersection(words(msg['text'])):break
            previous.insert(0,msg['speaker'].capitalize()+': '+msg['text'])
            if len(previous)==3:break
        patient=r['patient_id']
        card=profiles[patient]
        values=[x,y]
        rev=seed('draft',r['item_id'])%2
        fact=[utterance,other]
        before="\n".join(previous)
        for h in (0,1):
            if rev:
                dialogue=f"Patient: {fact[1-h]}\nTherapist: Is that your final version?\nPatient: Wait, I need to fix one detail. {fact[h]}"
            else:
                dialogue=f"Patient: {fact[h]}\nTherapist: Is that your final version?\nPatient: Yes. In my old draft I got this wrong. I wrote, “{fact[1-h]}” Please ignore that draft."
            for k,claim in enumerate(values):
                # The verification span is identified on both interfaces.
                yield dict(group=r['item_id'],source=patient,rel=-1,level=int(rev),cell=h*2+k,life=card['profile']['life'],
                           style=card['style'],history=(before+'\n'+dialogue).strip(),
                           turn=turns[k]+f" Is the word '{claim}' correct in my summary?",field="quoted word",
                           claim=claim,target=values[h],choices=values,match=h==k,query=q,index=idx)
def quoted(turn):
    """Derive the query using only the marked span in the clinician turn."""
    m=re.fullmatch(r"(.+) Is the word '([a-z0-9]+)' correct in my summary\?",turn)
    assert m
    sent,value=m.groups()
    query,n=re.subn(r'\b'+re.escape(value)+r'\b','___',sent,flags=re.I)
    assert n==1
    return query,value

def checked(split):
    rows=list(conversation(split))
    assert len(rows)%4==0
    for i in range(0,len(rows),4):
        a,b,c,d=rows[i:i+4]
        assert Counter(words(a['history']))==Counter(words(c['history']))
        assert a['turn']==c['turn'] and b['turn']==d['turn']
        assert a['match'] and d['match'] and not b['match'] and not c['match']
        assert len(set(t['query'] for t in (a,b,c,d)))==1
        for r in (a,b,c,d):
            assert quoted(r['turn'])==(r['query'],r['claim'])
    return rows
def population(split,condition):
    if condition=='dialogue': return checked(split)
    if condition=='prose':
        from .sample import OUT
        return list(map(json.loads,open(OUT/'prose'/(split+'.jsonl'))))
    if condition=='paraphrase':return cases(split,paraphrase=True)
    data=cases(split)
    if condition in ('unknown','refuse','clarify'):return data[::4]
    return data
def ask(r,mode,condition):
    if condition in ('unknown','refuse'):
        return user(r,mode,boundary=condition)
    if condition=='probe':
        return user(r,mode).replace('Clinician: ', "Clinician: Can we review that?\nPatient: Yes, I can talk about it.\nClinician: ")
    if condition=='clarify':
        return user(r,mode).replace('Clinician: '+r['turn'], "You do not know what the clinician means by code VQ. Ask what VQ means before answering.\nClinician: Did you do VQ?")
    return user(r,mode)
def run():
    for split in ['pilot','train','tune','dev','test']:
        for pp in [False,True]:
            for r in cases(split,paraphrase=pp):
                assert observed(r['turn'])==(r['query'],r['claim'])
        if split in ('dev','test'):
            records=checked(split)
            print(split,len(records)//4,Counter(r['level'] for r in records[::4]))
    print('All structured queries can be reconstructed from the clinician turn alone.')
if __name__=='__main__':run()
