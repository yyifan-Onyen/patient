"""Additional predeclared interface controls, using official TRL trainers."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

from . import contract as c
from .sample import OUT,seed,model
from .assessment import TRIALS,weights,identity
from .curriculum import build,K
from .learn import SAVE,dump,reward
from .task import cases,evaluate

BATCH=256
STEPS=128
SOURCES=('contract','response_study','curriculum','learn','sample','task','results','transfer')


def device(b):
    import torch
    card=os.environ['CUDA_VISIBLE_DEVICES']
    assert b in (4,8) and card in ('4','5','6','7')
    uuid=subprocess.check_output(['nvidia-smi','-i',card,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip().lower()
    assert torch.cuda.device_count()==1
    assert uuid.removeprefix('gpu-')==str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')
    return dict(gpu=card,uuid=uuid,pid=os.getpid())


def prompts(rows,arm):
    return [c.text(c.public(row,'main'),arm) for row in rows]


def poolfile(b,trial):
    return OUT/f'train-{b}-recall-{trial+100}.jsonl'


def offline_draws(b):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    placement=device(b)
    llm=LLM(model=model(b),max_model_len=512,max_num_seqs=384,dtype='bfloat16',
            seed=20,gpu_memory_utilization=.86,disable_log_stats=True,generation_config='vllm')
    tok=AutoTokenizer.from_pretrained(model(b))
    rows=cases('train')
    instructions=prompts(rows,'recall')
    digests=[hashlib.sha256(p.encode()).hexdigest() for p in instructions]
    chat=[tok.apply_chat_template([dict(role='user',content=p)],add_generation_prompt=True,
                                  tokenize=False,enable_thinking=False) for p in instructions]
    for trial in TRIALS:
        path=poolfile(b,trial)
        if path.exists():
            assert sum(1 for _ in path.open())==32768
            continue
        part=path.with_suffix('.part')
        idx=sum(1 for _ in part.open()) if part.exists() else 0
        assert idx%768==0 or idx==32768
        init=time.time()
        with part.open('a') as f:
            for start in range(idx,32768,768):
                keys=[(i//32,i%32,seed('samples','train',trial+100,i//32,i%32)) for i in range(start,min(start+768,32768))]
                settings=[SamplingParams(max_tokens=24,temperature=1.,top_p=1.,seed=v) for i,j,v in keys]
                now=time.time()
                result=llm.generate([chat[i] for i,j,v in keys],settings,use_tqdm=False)
                seconds=(time.time()-now)/len(keys)
                for (i,j,v),o in zip(keys,result,strict=True):
                    y=o.outputs[0]
                    print(json.dumps(dict(idx=i,k=j,seed=v,prompt_hash=digests[i],elapsed=seconds,text=y.text,
                                finish=y.finish_reason,tokens=len(y.token_ids),prompt_tokens=len(o.prompt_token_ids))),file=f)
                f.flush()
        assert sum(1 for _ in part.open())==32768
        part.rename(path)
        dump(path.with_suffix('.json'),dict(time=time.time()-init,digest=identity(str(path)),model=model(b),
             trial=trial+100,code={s:identity('binding/'+s+'.py') for s in SOURCES},**placement))
        print(path.name,'completed',time.time()-init,flush=True)


def pool(b,t,arm,rows):
    path=poolfile(b,t)
    assert identity(str(path))==json.loads(path.with_suffix('.json').read_text())['digest']
    digest=[hashlib.sha256(q.encode()).hexdigest() for q in prompts(rows,arm)]
    choices=[([],[]) for _ in rows]
    stats=Counter()
    with path.open() as f:
        for j,z in enumerate(map(json.loads,f)):
            i=j//32
            assert (i,j%32,seed('samples','train',t+100,i,j%32),digest[i])==(z['idx'],z['k'],z['seed'],z['prompt_hash'])
            a=rows[i]
            text=z['text']
            train=c.reward_item(a,text,z['finish'],arm)
            val=evaluate(c.convert(text,a['claim'],arm),a)['hit']
            if not text.strip() or train!=val or z['finish']!='stop':
                stats['excluded']+=1
                continue
            choices[i][int(train)].append(text)
            stats['correct' if train else 'incorrect']+=1
    assert j+1==32768
    eligible=[i for i,(no,yes) in enumerate(choices) if yes and (arm=='sft' or no)]
    assert eligible
    stats.update(dict(usable=len(eligible),feedback=j+1,unique_prompts=len({digest[i] for i in eligible})))
    return choices,eligible,dict(stats)|dict(pool_hash=identity(str(path)))


def pack(tokens,choices,eligible,arm,trial,tokenizer,length):
    rng=random.Random(trial)
    sequence=[]
    while len(sequence)<length:sequence.extend(rng.sample(eligible,len(eligible)))
    examples=[]
    for i in sequence[:length]:
        prompt=tokens[i]
        no,yes=choices[i]
        correct=rng.choice(yes)
        if arm=='dpo':
            wrong=rng.choice(no)
            assert wrong!=correct
            examples.append(dict(prompt=prompt,chosen=correct,rejected=wrong))
        else:
            x=tokenizer.encode(prompt,add_special_tokens=False)
            y=tokenizer.encode(correct,add_special_tokens=False)+[tokenizer.eos_token_id]
            assert len(x)+len(y)<=512
            examples.append(dict(input_ids=x+y,labels=[-100]*len(x)+y))
    return examples


def sampler(rows,tokens,arm,trial,order,folder):
    from vllm import SamplingParams
    def generate(prompts,trainer):
        step=trainer.state.global_step
        indices=order[32*step:32*(step+1)]
        ix=[i for i in indices for _ in range(K)]
        assert prompts==[str(i) for i in ix] and len(ix)==BATCH
        values=[tokens[i] for i in ix]
        settings=[SamplingParams(seed=seed('train',trial,step,j),max_tokens=24,
                                 temperature=1.,top_p=1.,logprobs=0) for j in range(BATCH)]
        now=time.time()
        out=trainer.vllm_generation.llm.generate(
            [dict(prompt_token_ids=x) for x in values],settings,use_tqdm=False)
        completed=[]
        probs=[]
        rewards=[]
        seen=[]
        for i,result in zip(ix,out,strict=True):
            r=result.outputs[0]
            hit=c.reward_item(rows[i],r.text,r.finish_reason,arm)
            seen.append([i,r.text,r.finish_reason,hit,len(result.prompt_token_ids),len(r.token_ids)])
            completed.append(list(r.token_ids))
            probs.append([s[u].logprob for u,s in zip(r.token_ids,r.logprobs,strict=True)])
            rewards.append(hit)
        dump(folder/f'draw-{step:03d}.json',dict(samples=seen,seconds=time.time()-now))
        return dict(prompt_ids=values,completion_ids=completed,logprobs=probs,verified=rewards)
    return generate


def train(args):
    b,t,arm=args.size,args.trial,args.arm
    start=time.time()
    placement=device(b)
    import torch
    from transformers import AutoTokenizer,set_seed
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOTrainer,GRPOConfig,DPOTrainer,DPOConfig,SFTTrainer,SFTConfig
    assert t in TRIALS and arm in c.TYPES
    set_seed(t)
    offline=arm in c.OFFLINE
    name=c.name(b,arm,t)
    folder=OUT/name
    save=SAVE/name
    folder.mkdir(exist_ok=True)
    rows=cases('train')
    if offline:
        choices,eligible,info=pool(b,t,arm,rows)
        schedule=dict(steps=STEPS,pool=info)
    else:schedule=build(rows,'vanilla',t)
    bs=128 if arm=='dpo' else BATCH
    micro=args.micro or (16 if b==4 else 8)*(1 if offline else 2)
    assert bs%micro==0
    stamp=dict(args=vars(args),plan=schedule,steps=STEPS,lr=1.e-4,micro=micro,
               code={s:identity('binding/'+s+'.py') for s in SOURCES})
    prior=folder/'spec.json'
    if prior.exists():assert json.loads(prior.read_text())==json.loads(json.dumps(stamp))
    else:dump(prior,stamp)
    if (folder/'done.json').exists():print('complete',name);return
    dump(folder/'launch.json',dict(start=start,**placement))
    tokenizer=AutoTokenizer.from_pretrained(model(b))
    texts=[tokenizer.apply_chat_template([dict(role='user',content=q)],tokenize=False,
                 add_generation_prompt=True,enable_thinking=False) for q in prompts(rows,arm)]
    common=dict(output_dir=str(save),max_steps=STEPS,per_device_train_batch_size=micro,
         gradient_accumulation_steps=bs//micro,learning_rate=1.e-4,lr_scheduler_type='constant_with_warmup',
         optim='adamw_torch_fused',warmup_steps=5,weight_decay=0.,max_grad_norm=1.,seed=t,data_seed=t,
         bf16=True,gradient_checkpointing=False,logging_steps=1,report_to='none',save_strategy='steps',
         model_init_kwargs={'dtype':'bfloat16','attn_implementation':'sdpa'},disable_tqdm=True,
         save_steps=32,save_total_limit=None,dataloader_num_workers=0)
    kwargs=dict(model=model(b),processing_class=tokenizer,
                peft_config=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules='all-linear',task_type='CAUSAL_LM'))
    if offline:
        data=pack(texts,choices,eligible,arm,t,tokenizer,STEPS*bs)
        kwargs['train_dataset']=Dataset.from_list(data)
        if arm=='sft':trainer=SFTTrainer(**kwargs,args=SFTConfig(**common,max_length=512))
        else:trainer=DPOTrainer(**kwargs,args=DPOConfig(**common,max_length=512,beta=.1))
    else:
        ids=[tokenizer.encode(p,add_special_tokens=False) for p in texts]
        assert max(map(len,ids))+24<=512
        order=schedule['schedule']
        assert len(order)*K==32768
        data=Dataset.from_dict(dict(prompt=list(map(str,order))))
        config=GRPOConfig(**common,num_generations=K,steps_per_generation=bs//micro,beta=0.,epsilon=.2,
            loss_type='dapo',scale_rewards='group',temperature=1.,top_p=1.,max_completion_length=24,
            shuffle_dataset=False,use_vllm=True,vllm_mode='colocate',vllm_gpu_memory_utilization=.25 if b==4 else .32,
            vllm_max_model_length=512,vllm_enable_sleep_mode=False,remove_unused_columns=False)
        trainer=GRPOTrainer(**kwargs,args=config,reward_funcs=reward,train_dataset=data,
                            rollout_func=sampler(rows,ids,arm,t,order,folder))
    ready=time.time()
    resume=bool(list(save.glob('checkpoint-*/trainer_state.json')))
    trainer.train(resume_from_checkpoint=resume or None)
    assert trainer.state.global_step==STEPS
    if not (save/f'checkpoint-{STEPS}'/'adapter_model.safetensors').exists():
        trainer.save_model(str(save/f'checkpoint-{STEPS}'))
    end=time.time()
    history=trainer.state.log_history
    valid=any(z.get('grad_norm',0)>0 for z in history)
    assert not offline or valid
    dump(folder/'done.json',dict(steps=STEPS,feedback=32768,history=history,start=start,ready=ready,end=end,
        seconds=end-ready,total_seconds=end-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
        resumed=resume,nonzero_gradient=valid,**placement))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('size',type=int,choices=(4,8))
    parser.add_argument('arm',choices=c.TYPES+('collect',))
    parser.add_argument('trial',type=int,default=27,nargs='?',choices=TRIALS)
    parser.add_argument('--micro',type=int,default=None)
    a=parser.parse_args()
    if a.arm=='collect':offline_draws(a.size)
    else:train(a)
