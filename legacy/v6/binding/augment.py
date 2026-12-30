"""Additional experiments, keeping the original study driver unchanged.

This file supplies data and settings to unmodified TRL trainers. The direct
offline baselines require both graders to agree on positive demonstrations.
An optional initialization uses the *same survey* as the sampling method.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
import random
import time
from pathlib import Path
from .assessment import match_gpu, identity, adapter, weights
from .curriculum import K, plan, priors, quality
from .learn import SAVE, dump, render, reward, rollout
from .matched import balanced
from . import coupled
from .sample import OUT, model
from .task import cases, evaluate, user

OFFLINE = ('sft','dpo','support')
ONLINE = ('paired','shuffle','vanilla','hard','uncertain','uniform','exact','relative','jointnorm')+coupled.ARMS


def load_pool(rows,b,t,method):
    warm = method=='support'
    path=OUT/f'train-{b}-base-{t if warm else t+100}.jsonl'
    groups=[([],[]) for _ in rows]
    k=8 if warm else 32
    audit=Counter()
    sha=[hashlib.sha256(user(r).encode()).hexdigest() for r in rows]
    with open(path) as f:
        for j,d in enumerate(map(json.loads,f)):
            i=j//k
            assert (d['idx'],d['k'],d['prompt_hash'])==(i,j%k,sha[i])
            s=d['text']
            train_ok=bool(quality(rows[i],s,'base'))
            held_ok=bool(evaluate(s,rows[i])['hit'])
            if not s or train_ok!=held_ok or d['finish']!='stop':
                audit['excluded']+=1
                continue
            groups[i][int(train_ok)].append(s)
            audit['successful' if train_ok else 'failed']+=1
    assert j+1==len(rows)*k
    eligible=[i for i,(bad,good) in enumerate(groups) if good and (method!='dpo' or bad)]
    audit['prompts']=len(eligible)
    audit['corrections']=sum(not rows[i]['match'] for i in eligible)
    audit['responses']=k*len(rows)
    return groups,eligible,dict(audit)


def dataset(rows,pool,method,tok,t,n):
    groups,eligible,_=pool
    rng=random.Random(t)
    order=[]
    if method=='support':
        # Use equal numbers of successful confirmations and corrections.
        # Each is an actual output from the initial eight draws. No gold
        # answer or hand-rewritten text is substituted for a rollout.
        by=[[i for i in eligible if rows[i]['match']==a] for a in (True,False)]
        assert min(map(len,by))>0
        order=[rng.choice(by[i%2]) for i in range(n)]
    else:
        while len(order)<n:
            order.extend(rng.sample(eligible,len(eligible)))
    data=[]
    for i in order[:n]:
        bad,good=groups[i]
        p=render(tok,rows[i],'base')
        y=rng.choice(good)
        if method=='dpo':
            z=rng.choice(bad)
            assert y!=z
            data.append(dict(prompt=p,chosen=y,rejected=z))
        else:
            x=tok.encode(p,add_special_tokens=False)
            target=tok.encode(y,add_special_tokens=False)+[tok.eos_token_id]
            assert len(target)+len(x)<=512
            data.append(dict(input_ids=x+target,labels=[-100]*len(x)+target))
    assert len(data)==n
    return data


def experiment(a):
    started=time.time()
    size,t,arm=a.size,a.trial,a.arm
    bmode=a.mode
    offline=arm in OFFLINE
    warm=arm=='support'
    crossed=arm in ('relative','jointnorm')
    if crossed:
        from . import branch
        assert bmode=='base' and not a.support
    assert not (a.support and (offline or bmode!='base' or arm=='vanilla'))
    assert not offline or bmode=='base'
    parent=f'base-{size}-support-{t}' if a.support else None
    tag=('-anchor' if parent else '')+('-'+a.tag if a.tag else '')
    name=f'{bmode}-{size}-{arm}-{t}'+tag
    assert all(c.isalnum() or c=='-' for c in name)
    logs,save=OUT/name,SAVE/name
    logs.mkdir(exist_ok=True)
    rows=cases('train')
    if offline:
        pool=load_pool(rows,size,t,arm)
        m={'steps':16 if warm else 128,'pool':pool[2]}
    elif crossed:
        m=branch.order(rows,t)
    elif arm=='exact':
        m=balanced(rows,t,priors(rows,size,t,bmode))
    elif arm in coupled.ARMS:
        m=coupled.plan(rows,priors(rows,size,t,bmode),arm,t,bmode)
    else:
        m=plan(size,t,arm,bmode)
    steps=a.steps or m['steps']
    assert 0<steps<=m['steps']
    bs=128 if arm=='dpo' or warm else 256
    micro=a.micro or (16 if size==4 else 8)*(1 if offline else 2)
    assert bs%micro==0
    lr=a.lr or (2e-5 if warm else 1e-5 if parent else 1e-4)
    stamp={'args':vars(a),'steps':steps,'micro':micro,'lr':lr,'plan':m,
           'parent':weights(parent) if parent else None,
           'code':{s:identity('binding/'+s+'.py') for s in ['task','learn','augment','curriculum','sample','matched']}}
    spec=logs/'spec.json'
    if arm in coupled.ARMS: stamp['code']['coupled']=identity('binding/coupled.py')
    if crossed:
        for p in ['binding/branch.py','patientrsi/online.py','ocd_bench/metrics.py','ocd_bench/spec.py']:
            stamp['code'][p]=identity(p)
    if spec.exists():assert json.loads(spec.read_text())==json.loads(json.dumps(stamp)),name
    else:dump(spec,stamp)
    if (logs/'done.json').is_file():
        print('already finished',name)
        return
    # Some supplementary 8B contrasts are assigned to the other patient
    # H100. The primary size/device map is unchanged in both train and eval.
    other=bool(a.secondary)
    if other:
        assert size==8 and (arm in coupled.ARMS or crossed) and os.environ['CUDA_VISIBLE_DEVICES']=='6'
    uid=match_gpu(4 if other else size)
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    dump(logs/'launch.json',dict(pid=os.getpid(),gpu=gpu,start=started,uuid=uid))
    import torch
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer, DPOConfig, DPOTrainer
    from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
    from peft import LoraConfig, PeftModel
    from datasets import Dataset
    set_seed(t)
    base=model(size)
    tok=AutoTokenizer.from_pretrained(base)
    common=dict(output_dir=str(save),max_steps=steps,per_device_train_batch_size=micro,gradient_accumulation_steps=bs//micro,
        learning_rate=lr,lr_scheduler_type='constant_with_warmup',optim='adamw_torch_fused',warmup_steps=min(5,steps-1),
        weight_decay=0.,max_grad_norm=1.,seed=t,data_seed=t,bf16=True,gradient_checkpointing=a.gc,
        model_init_kwargs={'dtype':'bfloat16','attn_implementation':'sdpa'},logging_steps=1,report_to='none',
        save_strategy='steps',save_steps=min(steps,32),save_total_limit=None,dataloader_num_workers=0,disable_tqdm=True)
    peft=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules='all-linear',task_type='CAUSAL_LM')
    settings=dict(model=base,processing_class=tok,peft_config=peft)
    if parent:
        frozen=AutoModelForCausalLM.from_pretrained(base,**common.pop('model_init_kwargs'))
        settings['model']=PeftModel.from_pretrained(frozen,str(adapter(parent)),is_trainable=True)
        settings['peft_config']=None
    if offline:
        settings['train_dataset']=Dataset.from_list(dataset(rows,pool,arm,tok,t,steps*bs))
        if arm=='dpo':
            trainer=DPOTrainer(**settings,args=DPOConfig(**common,max_length=512,beta=.1))
        else:
            trainer=SFTTrainer(**settings,args=SFTConfig(**common,max_length=512))
        feedback=m['pool']['responses']
    else:
        order=m['schedule'][:steps*32]
        config=GRPOConfig(**common,steps_per_generation=bs//micro,num_generations=2*K if crossed else K,beta=0.,epsilon=.2,
            loss_type='dapo',scale_rewards='group',temperature=1.,top_p=1.,max_completion_length=24,
            shuffle_dataset=False,use_vllm=True,vllm_mode='colocate',vllm_gpu_memory_utilization=.25 if size==4 else .32,
            vllm_max_model_length=512,vllm_enable_sleep_mode=False,remove_unused_columns=False)
        src=[i//2 for i in order[::2]] if crossed else order
        sample=branch.callback(rows,order,t,logs,arm) if crossed else rollout(rows,order,bmode,t,logs)
        trainer=GRPOTrainer(**settings,args=config,reward_funcs=reward,train_dataset=Dataset.from_dict({'prompt':list(map(str,src))}),
            rollout_func=sample)
        feedback=steps*256+(0 if arm=='vanilla' or crossed else 8192)
    assert feedback<=32768
    ready=time.time()
    resume=bool(list(save.glob('checkpoint-*/trainer_state.json')))
    trainer.train(resume_from_checkpoint=resume or None)
    assert trainer.state.global_step==steps
    if not (save/f'checkpoint-{steps}'/'adapter_model.safetensors').exists():
        trainer.save_model(str(save/f'checkpoint-{steps}'))
    end=time.time()
    stats=trainer.state.log_history
    changed=any(v.get('grad_norm',0)>0 for v in stats)
    assert not offline or changed
    dump(logs/'done.json',dict(start=started,ready=ready,end=end,seconds=end-ready,total_seconds=end-started,
        steps=steps,peak_gib=torch.cuda.max_memory_allocated()/2**30,history=stats,gpu=gpu,resumed=resume,
        feedback=feedback,nonzero_gradient=changed,initialization=parent))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('size',type=int,choices=(4,8))
    p.add_argument('arm',choices=OFFLINE+ONLINE)
    p.add_argument('trial',type=int)
    p.add_argument('--mode',choices=('base','recall'),default='base')
    p.add_argument('--tag',default='')
    p.add_argument('--steps',type=int)
    p.add_argument('--micro',type=int)
    p.add_argument('--gc',action='store_true')
    p.add_argument('--lr',type=float)
    p.add_argument('--support',action='store_true')
    p.add_argument('--secondary',action='store_true')
    experiment(p.parse_args())
