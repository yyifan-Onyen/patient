"""Evaluation driver with explicit model and prompt hashes and frozen adapter IDs."""
import hashlib,json,os,re,sys,time,subprocess
from functools import lru_cache
from pathlib import Path
from .sample import OUT,ROOT,seed,model
from .transfer import population,ask,observed,quoted
from .task import user
from .learn import SAVE,dump
TRIALS=(27,37,47)
K=8
@lru_cache(None)
def identity(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def adapter(name):
    if name.startswith('frozen'):return None
    if name.startswith('legacy-'):
        folder=ROOT/'checkpoints'/'ocd_rsi'/'acl21'/name.removeprefix('legacy-')/'checkpoint-125'
    else:
        done=json.loads((OUT/name/'done.json').read_text())
        folder=SAVE/name/f"checkpoint-{done['steps']}"
    assert (folder/'adapter_model.safetensors').is_file(),folder
    return folder
def weights(name):
    f=adapter(name)
    return [identity(str(f/i)) for i in ('adapter_model.safetensors','adapter_config.json')] if f else ['frozen']
def match_gpu(b):
    import torch
    gpu=os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu=={4:'6',8:'7'}[b]
    uid=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).lower().strip()
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==uid.removeprefix('gpu-')
    return uid
def input_text(r,mode,condition):
    if condition in ('unknown','refuse','clarify','probe'):
        # Same direct behavior prompt for all checkpoints. Used to assess
        # off-task effects of training, separately from the recall interface.
        return ask(r,'base',condition)
    if condition=='free':return user(r,'natural')
    if mode.startswith('bm25_'):
        from .retrieval import retrieve
        return retrieve(r,mode)
    query,value=(quoted if condition in ('dialogue','prose') else observed)(r['turn'])
    # Only the public utterance, history, speaking style and background
    # reach the prompt construction function.
    public={x:r[x] for x in ('history','life','style','turn')}
    return ask(public | dict(query=query,claim=value),mode,condition)
class Evaluator:
    def __init__(self,b,limit=1024):
        self.b=b
        self.gpu=match_gpu(b)
        from vllm import LLM
        from transformers import AutoTokenizer
        self.tok=AutoTokenizer.from_pretrained(model(b))
        self.engine=LLM(model=model(b),dtype="bfloat16",enable_lora=True,max_lora_rank=32,
            max_model_len=limit,max_num_seqs=256,gpu_memory_utilization=.87,disable_log_stats=True,generation_config='vllm',seed=20)
        self.requests={}
    def decode(self,name,inputs,limit=32,temperature=.7):
        from vllm.lora.request import LoRARequest
        from vllm import SamplingParams
        path=adapter(name)
        if name not in self.requests:
            self.requests[name]=LoRARequest(name,len(self.requests)+1,str(path)) if path else None
        a=self.requests[name]
        prompts=[self.tok.apply_chat_template([dict(role='user',content=p)],tokenize=False,add_generation_prompt=True,enable_thinking=False) for p,s in inputs]
        settings=[SamplingParams(max_tokens=limit,temperature=temperature,top_p=.8 if temperature else 1.,top_k=20 if temperature else -1,seed=s) for p,s in inputs]
        start=time.time()
        samples=self.engine.generate(prompts,settings,use_tqdm=False,lora_request=a)
        elapsed=time.time()-start
        for out in samples:
            y=out.outputs[0]
            yield {'text':y.text.strip(),'finish':y.finish_reason,'tokens':len(y.token_ids),'prompt_tokens':len(out.prompt_token_ids),'elapsed':elapsed/len(samples)}
    def run(self,name,mode,split,condition,trial,limit=None):
        if split=='test':
            freeze=json.loads((OUT/'lock.json').read_text())
            assert freeze['weights'][name]==weights(name)
            assert freeze['files']==file_hashes()
        here=OUT/'assessment'/split/name
        here.mkdir(parents=True,exist_ok=True)
        path=here/f'{mode}-{condition}-{trial}.jsonl'
        data=population(split,condition)
        rendered=[input_text(r,mode,condition) for r in data]
        limit=limit or (64 if condition=='free' else 32)
        stamp=dict(model=model(self.b),gpu=self.gpu,limit=limit,weights=weights(name),trial=trial,k=K,
            inputs=hashlib.sha256(json.dumps(rendered).encode()).hexdigest(),temperature=.7,top_p=.8,top_k=20)
        meta=path.with_suffix('.json')
        if meta.exists(): assert json.loads(meta.read_text())==stamp
        else: dump(meta,stamp)
        if path.exists():
            assert sum(1 for line in open(path))==len(data)*K
            return
        start=time.time()
        with path.with_suffix('.part').open('w') as f:
            for n in range(0,len(data),128):
                batch=[(p,seed('samples',split,trial,i,k)) for i,p in enumerate(rendered[n:n+128],n) for k in range(K)]
                for j,((p,s),o) in enumerate(zip(batch,self.decode(name,batch,limit),strict=True)):
                    print(json.dumps(o|dict(idx=n+j//K,k=j%K,seed=s)),file=f)
                f.flush()
        path.with_suffix('.part').rename(path)
        print('scored',name,mode,split,condition,trial,len(data)*K,round(time.time()-start,2),flush=True)
def file_hashes():
    return {f:identity('binding/'+f+'.py') for f in ('task','sample','transfer','report','assessment','prose','external','retrieval','results','rules','diagnostics')}
def initial(b):
    trials=[(f'{m}-{b}-{arm}-27',m,27) for m in ['base','recall'] for arm in ['paired','shuffle','uniform','vanilla']]
    trials+=[(f'frozen-{b}',m,27) for m in ['base','recall']]
    if b==4: trials+=[('legacy-'+method+'-20261207','base',27) for method in ('vanilla','paired','sft','dpo')]
    return trials
if __name__=='__main__':
    b=int(sys.argv[1])
    ev=Evaluator(b)
    for condition in ('main','dialogue','paraphrase','unknown','refuse','probe','clarify','free'):
        for name,mode,t in initial(b):
            if condition in ('unknown','refuse','probe','clarify','free') and name.startswith('frozen') and mode!='base':continue
            ev.run(name,mode,'dev',condition,t)
