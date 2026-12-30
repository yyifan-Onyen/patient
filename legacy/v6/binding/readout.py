"""Readable monitor of complete columns. Skips a partially written column."""
import argparse
import json
from pathlib import Path
from .results import score
from .sample import OUT


def current(split,condition):
    root=OUT/'assessment'/split
    header=True
    if split=='test':
        assert (OUT/'lock.json').is_file()
    for path in sorted(root.glob(f'*/*-{condition}-*.jsonl')):
        name=path.parent.name
        mode,kind,trial=path.stem.rsplit('-',2)
        assert kind==condition
        trial=int(trial)
        if condition=='main':
            keys=['joint','hit','confirmed','corrected','misreject','outside','invalid','yes']
        elif condition in ['dialogue','probe','prose','paraphrase']:
            keys=['joint','corrected','misreject','invalid','yes']
        elif condition=='free':keys=['repeats_detail','denial','affirmed_error','repeated']
        elif condition=='clarify':keys=['asks','answered']
        else:keys=['exact_boundary','leak','possible_leak','mentions_value']
        if header:
            print('model mode trial',*keys,flush=True)
            header=False
        result=score(name,mode,split,condition,trial)
        print(name,mode,trial,*[round(100*result['metrics'][k],2) for k in keys],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('condition',nargs='?',default='main')
    parser.add_argument('--split',default='dev',choices=['dev','test'])
    args=parser.parse_args()
    current(args.split,args.condition)
