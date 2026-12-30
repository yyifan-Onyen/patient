"""Local generation for independent authors and readers of synthetic text.

These workers never connect to a network endpoint. Harmony final-channel
prefixes and Qwen's disabled thinking keep only visible responses.
"""
import json
import os
import time
from pathlib import Path
from .sample import ROOT,OUT
from .assessment import match_gpu

WRITERS={'oss':'gpt-oss-20b-6cee5e81','granite':'granite-3.3-8b-instruct-51dd4bc2',
         'q14':'Qwen3-14B-40c06982','olmo':'OLMo-2-1124-7B-Instruct-470b1fba'}


class Reader:
    def __init__(self,name):
        from vllm import LLM
        from transformers import AutoTokenizer
        self.uid=match_gpu({'6':4,'7':8}[os.environ['CUDA_VISIBLE_DEVICES']])
        self.name=name
        path=ROOT/'models'/WRITERS[name]
        self.tok=AutoTokenizer.from_pretrained(str(path))
        self.engine=LLM(model=str(path),dtype='bfloat16',max_model_len=1536,max_num_seqs=256,
                        gpu_memory_utilization=.85,generation_config='vllm',disable_log_stats=True,seed=713)

    def render(self,p):
        args={'reasoning_effort':'low'} if self.name=='oss' else {'enable_thinking':False}
        text=self.tok.apply_chat_template([dict(role='user',content=p)],tokenize=False,add_generation_prompt=True,**args)
        return text+('<|channel|>final<|message|>' if self.name=='oss' else '')

    def generate(self,items,cap,temp):
        from vllm import SamplingParams
        texts=[self.render(row['prompt']) for row in items]
        params=[SamplingParams(max_tokens=cap,temperature=temp,seed=row['seed']) for row in items]
        start=time.time()
        answers=self.engine.generate(texts,params,use_tqdm=False)
        seconds=(time.time()-start)/len(items)
        for a in answers:
            s=a.outputs[0]
            text=s.text.strip()
            if '<think>' in text or '<|channel|>' in text:text=''
            yield dict(text=text,seconds=seconds,tokens=len(s.token_ids),input=len(a.prompt_token_ids),
                       finish=s.finish_reason,author=self.name)

    def write(self,path,rows,cap,temp):
        rows=list(rows)
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            prev=list(map(json.loads,open(path)))
            assert len(prev)==len(rows)
            assert all(a['seed']==b['seed'] and a['prompt']==b['prompt'] and a['author']==self.name for a,b in zip(prev,rows))
            return
        part=path.with_suffix('.partial')
        n=sum(1 for _ in part.open()) if part.exists() else 0
        with part.open('a') as f:
            for i in range(n,len(rows),512):
                batch=rows[i:i+512]
                mark=time.time()
                for a,b in zip(batch,self.generate(batch,cap,temp),strict=True):
                    print(json.dumps(a|b),file=f)
                f.flush()
                print(self.name,path.name,i+len(batch),len(rows),round(time.time()-mark,2),flush=True)
        part.rename(path)
