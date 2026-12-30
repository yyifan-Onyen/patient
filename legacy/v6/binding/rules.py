"""Visible-text controls. No case IDs, outcome, candidate list or paired inputs.

The format-aware oracle parser is an explicit ceiling on the controlled
note grammar. It deliberately knows the realization language. The transfer
control has only a local overlap cue.
"""
import re
from .task import cases, standard
from .transfer import observed,checked
def parse_notes(history):
    # Four openly specified note conventions. Parse entries, not answers.
    patterns=[r"([a-z ]+) = ([a-z]+)",r"For ([a-z ]+), I put down ([a-z]+)",r"under '([a-z ]+)' I wrote '([a-z]+)'"]
    for pat in patterns:
        pairs=re.findall(pat,history,re.I)
        if len(pairs)==2: break
    else:
        pairs=[(k,v) for v,k in re.findall(r"([a-z]+) with ([a-z ]+?)(?:,|\.)",history)]
    if len(pairs)!=2:raise ValueError(history)
    return {k.strip().lower():v.lower() for k,v in pairs}
def target_slot(query):
    if query.startswith('you checked the lock'):return query.partition(' times ')[2]
    if query.endswith(' checked the ___'):return 'me' if query.startswith('you ') else 'my friend'
    if query.startswith('you did the'):return query.split()[-1]
    return query.partition('at ')[2].partition(' for the')[0]
def read_notes(history,turn):
    query,v=observed(turn)
    slot=target_slot(query)
    book=parse_notes(history)
    if slot in book:return book[slot]
    # Read the speaker's own first-person legend only.
    for expr in [r"the (\w+) entry (?:is )?for "+slot+r"\b",r"(\w+) to stand for "+slot+r"\b",
                 r"\b"+slot+r" goes with (\w+)",r"one for "+slot+r" has the (\w+) mark",r"(\w+) mark designates "+slot+r"\b"]:
        found=re.findall(expr,history,re.I)
        if found:break
    if not found: raise ValueError((history,slot))
    tag=found[-1].lower()
    if any(token in history for token in ('backwards','key is reversed','transposed','key in reverse')):
        tag=next(key for key in book if key!=tag)
    return book[tag]
def run():
    for split in ['train','dev']:
        for paraphrase in (False,True):
            data=cases(split,paraphrase=paraphrase)
            ok=[read_notes(r['history'],r['turn'])==r['target'] for r in data]
            print(split,paraphrase,len(ok),sum(ok),sum(all(ok[i:i+4]) for i in range(0,len(ok),4)))
if __name__=='__main__': run()
