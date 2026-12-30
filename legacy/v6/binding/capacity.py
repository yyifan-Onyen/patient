"""Upper bounds on tokenized inputs, without generating or grading responses."""
import argparse
from pathlib import Path
from .assessment import input_text,TRIALS
from .forms import fields
from .results import material
from .sample import model, OUT

def check_prose(split, condition, k):
    if condition=='prose' and not (OUT/'prose'/(split+'.jsonl')).is_file():return
    examples=material(split,condition)
    # For the demonstrations check the entire cohort for each retrieval bank.
    # For the other conditions use the largest renderer, including the raw
    # turn, the complete profile and any extra instructions.
    comparisons=[]
    for kind in ['rules','recall']:
        comparisons.append((kind,[input_text(row,kind,condition) for row in examples]))
    for size in (4,8):
        for seed in TRIALS:
            mode=f'bm25_{size}_{seed}'
            comparisons.append((mode,[input_text(row,mode,condition) for row in examples]))
    comparisons.append(('evidence',fields(examples,condition,'evidence')[1]))
    comparisons.append(('suggested',fields(examples,condition,'suggested')[1]))
    results={}
    for label,texts in comparisons:
        frozen=k.apply_chat_template([{'role':'user','content':'short'}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        lengths=k.batch_encode_plus(texts,add_special_tokens=False)['input_ids'] if hasattr(k,'batch_encode_plus') else k(texts,add_special_tokens=False)['input_ids']
        scores=[len(x) for x in lengths]
        results[label]=max(scores)+len(k.encode(frozen))+64
    print(split,condition,len(examples),max(results.values()),results,flush=True)

if __name__=='__main__':
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(model(4))
    for split in ('dev','test'):
        for kind in ('main','dialogue','paraphrase','prose'):
            check_prose(split,kind,tok)
