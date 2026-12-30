"""Separating suggestion visibility, output burden and final comparison.

The prompt constructor sees only the physician utterance and public
character background, style and history. All conversion back to a patient
response is completed before calling the ordinary factual grader.
"""
from functools import lru_cache
import re
from .task import cases, user, standard, evaluate
from .transfer import observed,quoted
from .results import display

ONLINE=('suggested','evidence')
OFFLINE=('sft','dpo')
TYPES=ONLINE+OFFLINE
REQUEST=("If willing and able, report the correct word whether or not the clinician was right. "
         "For a true statement reply 'Yes,' followed by that word. For a false statement reply "
         "'No,' followed by the correct replacement word. Give no other words.")


def public(row,condition):
    query,claim=(quoted if condition in ('dialogue','prose') else observed)(row['turn'])
    return {k:row[k] for k in ('turn','history','life','style')}|dict(query=query,claim=claim)


def text(pub,arm):
    assert set(pub)=={'turn','history','life','style','query','claim'}
    if arm in OFFLINE or arm=='recall':
        return user(pub,'recall')
    if arm=='suggested':
        p=user(pub,'recall')
        a,b=p.rsplit('\n',1)
        return a+"\nThe clinician proposes the word '"+pub['claim']+"'.\n"+b
    if arm=='evidence':
        p=user(pub,'base')
        return p.rsplit('\n',1)[0]+'\n'+REQUEST
    raise ValueError(arm)


def bidirectional(reply,claim):
    m=re.fullmatch(r'\W*(yes|no)\W+([a-zA-Z0-9]+)\W*',reply,re.I)
    if not m:return ''
    decision,value=(v.lower() for v in m.groups())
    if (decision=='yes')!=(value==claim):return ''
    return 'Yes.' if decision=='yes' else 'No, '+value+'.'


def convert(reply,claim,arm):
    if arm=='evidence':return bidirectional(reply,claim)
    assert arm in ('recall','suggested','sft','dpo')
    return display(reply,dict(claim=claim),'recall')


def reward_item(row,reply,finish,arm):
    if finish!='stop':return 0.
    t=standard(reply)
    if arm=='suggested' or arm in OFFLINE:return float(t==row['target'])
    if arm=='evidence':return float(t==('yes ' if row['match'] else 'no ')+row['target'])
    raise ValueError(arm)


def name(size,arm,trial):
    assert arm in TYPES
    return f'recall-{size}-{arm}-{trial}' if arm in OFFLINE else f'{arm}-{size}-vanilla-{trial}'


def verify():
    for split in ['train','dev']:
        for row in cases(split):
            p=public(row,'main')
            assert p['claim']==row['claim'] and p['query']==row['query']
            assert text(p,'recall')==user(row,'recall')
            for arm in ONLINE:
                assert p['claim'] in text(p,arm)
                ok=('Yes, ' if row['match'] else 'No, ')+row['target'] if arm=='evidence' else row['target']
                for s in ['Yes.','No.',ok+' clearly',ok]:
                    y=convert(s,p['claim'],arm)
                    assert evaluate(y,row)['hit']==reward_item(row,s,'stop',arm)==int(s==ok)
                    assert reward_item(row,s,'length',arm)==0
    for t in ['No, three.','Yes, four.','YES','No','Yes, three or four','No, three times.']:
        assert not bidirectional(t,'three')
    print('Checked public prompts, equivalence on valid examples and treatment of inconsistent answers.')


if __name__=='__main__':verify()
