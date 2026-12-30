"""One-device adaptation with official TRL. Custom code only samples and grades."""
import argparse,hashlib,json,os,random,sys,time,subprocess
from pathlib import Path
from .curriculum import K,plan,quality
from .task import cases,user
from .sample import ROOT,OUT,model,seed

SAVE=ROOT/"checkpoints"/"bind27"
def dump(f,v):
    tmp=f.with_suffix('.partial')
    tmp.write_text(json.dumps(v,sort_keys=True,indent=2)+'\n')
    tmp.replace(f)
def reward(completions,verified,**kwargs):
    return verified
def render(tokenizer,r,mode):
    return tokenizer.apply_chat_template([dict(role='user',content=user(r,mode))],add_generation_prompt=True,enable_thinking=False,tokenize=False)
def rollout(rows,order,mode,trial,logs):
    from vllm import SamplingParams
    def call(prompts,trainer):
        k=trainer.state.global_step
        batch=order[k*32:(k+1)*32]
        choices=[idx for idx in batch for _ in range(K)]
        assert prompts==[str(i) for i in choices], (prompts[:10],choices[:10])
        tok=trainer.processing_class
        inputs=[tok.encode(render(tok,rows[i],mode),add_special_tokens=False) for i in batch]
        ids=[x for x in inputs for _ in range(K)]
        starts=time.time()
        args=[SamplingParams(max_tokens=24,temperature=1.0,top_p=1.0,seed=seed('train',trial,k,i),logprobs=0) for i in range(len(ids))]
        outputs=trainer.vllm_generation.llm.generate([{'prompt_token_ids':x} for x in ids],args,use_tqdm=False)
        completions,probs,scores,records=[],[],[],[]
        for i,out in zip(choices,outputs,strict=True):
            s=out.outputs[0]
            score=quality(rows[i],s.text,mode) if s.finish_reason=='stop' else 0.
            scores.append(score)
            completions.append(list(s.token_ids))
            probs.append([d[t].logprob for t,d in zip(s.token_ids,s.logprobs,strict=True)])
            records.append([i,s.text,s.finish_reason,score,len(out.prompt_token_ids),len(s.token_ids)])
        dump(logs/f'draw-{k:03d}.json',dict(samples=records,seconds=time.time()-starts))
        return dict(prompt_ids=ids,completion_ids=completions,logprobs=probs,verified=scores)
    return call
def offline(rows,b,trial,method,tok,n):
    path=OUT/f'train-{b}-base-{trial+100}.jsonl'
    groups=[([],[]) for r in rows]
    with open(path) as f:
        for j,row in enumerate(map(json.loads,f)):
            idx=j//32
            assert row['idx']==idx and row['k']==j%32
            r=rows[idx]
            assert row['prompt_hash']==hashlib.sha256(user(r).encode()).hexdigest()
            ok=quality(r,row['text'],'base') if row['finish']=='stop' else 0
            groups[idx][int(ok)].append(row['text'])
        assert j+1==32768
    rng=random.Random(trial)
    usable=[i for i,(bad,good) in enumerate(groups) if good and (method=='sft' or bad)]
    if not usable: raise RuntimeError("No valid examples")
    data=[]
    while len(data)<n:
        for idx in rng.sample(usable,len(usable)):
            bad,good=groups[idx]
            p=render(tok,rows[idx],'base')
            y=rng.choice(good)
            if method=='sft':
                x=tok.encode(p,add_special_tokens=False)
                target=tok.encode(y,add_special_tokens=False)+[tok.eos_token_id]
                data.append(dict(input_ids=x+target,labels=[-100]*len(x)+target))
            else:
                data.append(dict(prompt=p,chosen=y,rejected=rng.choice(bad)))
            if len(data)==n: break
    print('Offline unique prompts',len(usable),'of',len(rows),'transitions',len(data))
    return data
def train(a):
    started=time.time()
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu in ('6','7')
    import torch
    expected=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip().lower()
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==expected.removeprefix('gpu-')
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer,set_seed
    from trl import GRPOTrainer,GRPOConfig,SFTTrainer,SFTConfig,DPOTrainer,DPOConfig
    set_seed(a.trial)
    b=a.b
    name=f'{a.mode}-{b}-{a.method}-{a.trial}'+('-'+a.tag if a.tag else '')
    assert all(c.isalnum() or c=='-' for c in name)
    logs=OUT/name
    save=SAVE/name
    logs.mkdir(exist_ok=True)
    if (logs/'done.json').exists():
        print('done',name)
        return
    rows=cases('train')
    offline_mode=a.method in ('sft','dpo')
    m=plan(b,a.trial,a.method,a.mode) if not offline_mode else dict(steps=128)
    steps=a.steps or m['steps']
    assert steps<=m['steps']
    bs=128 if a.method=='dpo' else 256
    micro=a.micro or (32 if b==4 else 16)
    assert bs%micro==0
    accum=bs//micro
    stamp={'args':vars(a),'steps':steps,'micro':micro,'plan':m,'code':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in map(Path,['binding/task.py','binding/learn.py','binding/curriculum.py','binding/sample.py'])}}
    spec=logs/'spec.json'
    if spec.exists():
        if json.loads(spec.read_text())!=json.loads(json.dumps(stamp)): raise RuntimeError('Attempt to mix specs')
    else: dump(spec,stamp)
    dump(logs/'launch.json',dict(pid=os.getpid(),gpu=gpu,start=started,uuid=expected))
    base=model(b)
    tok=AutoTokenizer.from_pretrained(base)
    common=dict(output_dir=str(save),max_steps=steps,per_device_train_batch_size=micro,gradient_accumulation_steps=accum,
        learning_rate=a.lr,lr_scheduler_type='constant_with_warmup',optim='adamw_torch_fused',warmup_steps=min(5,steps-1),
        weight_decay=0.0,max_grad_norm=1.,seed=a.trial,data_seed=a.trial,bf16=True,gradient_checkpointing=False,
        model_init_kwargs={'dtype':'bfloat16','attn_implementation':'sdpa'},logging_steps=1,report_to='none',
        save_strategy='steps',save_steps=32,save_total_limit=None,dataloader_num_workers=0,disable_tqdm=True)
    lora=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules='all-linear',task_type='CAUSAL_LM')
    settings=dict(model=base,processing_class=tok,peft_config=lora)
    if offline_mode:
        assert a.mode=='base'
        settings['train_dataset']=Dataset.from_list(offline(rows,b,a.trial,a.method,tok,steps*bs))
        if a.method=='sft':
            trainer=SFTTrainer(**settings,args=SFTConfig(**common,max_length=512))
        else: trainer=DPOTrainer(**settings,args=DPOConfig(**common,max_length=512,beta=.1))
    else:
        order=m['schedule'][:32*steps]
        grpo=GRPOConfig(**common,steps_per_generation=accum,num_generations=K,beta=0.,epsilon=.2,
            loss_type='dapo',scale_rewards='group',temperature=1.,top_p=1.,max_completion_length=24,
            shuffle_dataset=False,use_vllm=True,vllm_mode='colocate',vllm_gpu_memory_utilization=.25 if b==4 else .32,
            vllm_max_model_length=512,vllm_enable_sleep_mode=False,remove_unused_columns=False)
        trainer=GRPOTrainer(**settings,args=grpo,reward_funcs=reward,train_dataset=Dataset.from_dict({'prompt':list(map(str,order))}),
            rollout_func=rollout(rows,order,a.mode,a.trial,logs))
    ready=time.time()
    resume=bool(list(save.glob('checkpoint-*/trainer_state.json')))
    trainer.train(resume_from_checkpoint=resume or None)
    assert trainer.state.global_step==steps
    if not (save/f'checkpoint-{steps}'/'adapter_model.safetensors').exists():
        trainer.save_model(str(save/f'checkpoint-{steps}'))
    end=time.time()
    stats=trainer.state.log_history
    assert any(v.get('grad_norm',0)>0 for v in stats)
    dump(logs/'done.json',dict(start=started,ready=ready,end=end,seconds=end-ready,total_seconds=end-started,
        steps=steps,peak_gib=torch.cuda.max_memory_allocated()/2**30,history=stats,gpu=gpu,resumed=resume,
        feedback=32768 if offline_mode else steps*256+(0 if a.method=='vanilla' else 8192)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('b',type=int,choices=[4,8])
    p.add_argument('method')
    p.add_argument('trial',type=int)
    p.add_argument('--mode',default='base')
    p.add_argument('--steps',type=int)
    p.add_argument('--micro',type=int)
    p.add_argument('--lr',type=float,default=1.e-4)
    p.add_argument('--tag',default='')
    train(p.parse_args())
