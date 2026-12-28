"""Auditing and continuation callbacks for an unmodified upstream PPOTrainer.

The upstream experiment files live on this project's own data volume.
Their relative imports use the approved installed TRL. Nothing is installed,
shadowed or patched. The official trainer performs sampling, all losses,
minibatching, gradient updates, clipping, optimization and scheduling.
"""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
import weakref

import numpy as np
import torch
from torch import nn
from transformers import TrainerCallback

PIN={
    'ppo_trainer.py':'195fcbb368ee56b11ce762d70d6348f97b0403aaf7edd62b13890c0cc95a3c99',
    'ppo_config.py':'069d1a0f80e79cfe6281ccc5b94b92b3860fa39650e2f013106fe80f4741df6b',
    'LICENSE':'1bf614b1fdc40fbd344aa58d00d17d5fd0d252ea333a05be018a38959c8b2998'
}
MODULES=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']


def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def identify(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def once(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert identify(json.loads(path.read_text()))==identify(record),path
        return
    part=path.with_suffix('.partial')
    part.write_text(json.dumps(record,sort_keys=True,allow_nan=False,indent=2)+'\n')
    os.link(part,path)
    part.unlink()


def upstream(base):
    import trl
    import trl.experimental
    assert trl.__version__=='1.17.1'
    assert all(digest(base/name)==h for name,h in PIN.items())
    for p in ('ppo_config','ppo_trainer'):
        # Use a new name for the official source experiment. Do not modify
        # installed modules or replace trl's trainer/config classes.
        name='trl.experimental.paper_ppo.'+p
        if name in sys.modules:
            module=sys.modules[name]
            assert Path(module.__file__)==base/(p+'.py')
            continue
        spec=importlib.util.spec_from_file_location(name,base/(p+'.py'))
        module=importlib.util.module_from_spec(spec)
        sys.modules[name]=module
        spec.loader.exec_module(module)
    return module


def ordered(dataset,pad):
    def collate(indices):
        sequences=[torch.as_tensor(dataset[i],dtype=torch.long) for i in indices]
        return {'input_ids':nn.utils.rnn.pad_sequence(sequences,batch_first=True,padding_value=pad,padding_side='left')}
    return collate


def restricted(allowed):
    # A finite action space is part of the environment. Both the reference
    # and the actor see this same vocabulary restriction, at all forwards.
    def constrain(module,inputs,scores):
        ids=torch.as_tensor(allowed,device=scores.device)
        small=scores.index_select(-1,ids)
        return torch.full_like(scores,-1.e4).index_copy_(-1,ids,small)
    return constrain


class FrozenFeatures(nn.Module):
    """Read the same base transformer without policy LoRA or gradients."""
    def attach(self,actor):
        self.link=weakref.ref(actor)

    @torch.no_grad()
    def forward(self,input_ids,attention_mask,position_ids,**kwargs):
        actor=self.link()
        with actor.disable_adapter():
            features=actor.get_base_model().model(input_ids=input_ids,attention_mask=attention_mask,
                position_ids=position_ids,output_hidden_states=False,use_cache=False,return_dict=True).last_hidden_state
        return SimpleNamespace(last_hidden_state=features,hidden_states=(features,))


class Scalar(nn.Linear):
    def forward(self,features):
        return super().forward(features.to(dtype=self.weight.dtype))


class Value(nn.Module):
    base_model_prefix='backbone'
    def __init__(self,width):
        super().__init__()
        self.backbone=FrozenFeatures()
        self.score=Scalar(width,1,bias=False)
        nn.init.zeros_(self.score.weight)


class TerminalFeatures(nn.Module):
    """Translate the reward model request into a task-specific environment call."""
    def __init__(self,tokens,score,pad):
        super().__init__()
        self.index={tuple(t):i for i,t in enumerate(tokens)}
        self.judge=score
        self.pad=pad
        self.records=[]
        self.starts={len(t) for t in tokens}

    def forward(self,input_ids,attention_mask,**kwargs):
        values=[]
        # The original query tokens and the generated continuation form a
        # unique map to the task. No answer is supplied to the policy.
        for ids,keep in zip(input_ids.tolist(),attention_mask.tolist(),strict=True):
            n=sum(keep)
            full=tuple(o for o,a in zip(ids,keep) if a)
            assert len(full)==n
            choices=[(v,self.index[full[:v]]) for v in self.starts if v<=n and full[:v] in self.index]
            assert len(choices)==1, (len(choices),n)
            s,i=choices[0]
            ans=list(full[s:])
            score,detail=self.judge(i,ans)
            assert score in (0,1)
            values.append(float(score))
            self.records.append([i,detail,int(score),s,len(ans)])
        r=torch.tensor(values,device=input_ids.device,dtype=torch.float32)
        return SimpleNamespace(last_hidden_state=r[:,None,None].expand(-1,input_ids.shape[1],1))


class Reward(nn.Module):
    base_model_prefix='backbone'
    def __init__(self,tokens,judge,pad):
        super().__init__()
        self.backbone=TerminalFeatures(tokens,judge,pad)
        self.score=nn.Identity()


def rng():
    kind,bits,pos,flag,cache=np.random.get_state()
    return dict(torch=torch.random.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                python=random.getstate(),numpy=(kind,bits.tolist(),pos,flag,cache))


def restore_rng(record):
    torch.random.set_rng_state(record['torch'])
    if record['cuda'] is not None:torch.cuda.set_rng_state(record['cuda'])
    random.setstate(record['python'])
    kind,bits,pos,flag,cache=record['numpy']
    np.random.set_state((kind,np.asarray(bits,dtype=np.uint32),pos,flag,cache))


def hash_tensor(data):
    h=hashlib.sha256()
    for n,t in sorted(data.items()):
        h.update(n.encode())
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def snapshot(trainer):
    from peft import get_peft_model_state_dict
    data=get_peft_model_state_dict(trainer.policy_model,save_embedding_layers=False)
    return dict(policy=hash_tensor(data),value=hash_tensor(trainer.value_model.state_dict()))


class Trace(TrainerCallback):
    def __init__(self,root,path,indices,batch,steps,save_every,previous,stamp):
        self.logdir=root
        self.target=path
        self.order=indices
        self.batch=batch
        self.steps=steps
        self.stride=save_every
        self.previous=previous
        self.spec=stamp
        self.restored=0
        self.expected=[]

    def attach(self,trainer):
        self.trainer=trainer
        self.initial=snapshot(trainer)
        if self.previous:
            p=self.previous
            link=json.loads((p/'seal.json').read_text())
            assert link['spec']==self.spec
            assert all(digest(p/f)==v for f,v in link['files'].items())
            self.restored=link['step']
            assert 0<self.restored<self.steps

    def on_train_begin(self,args,state,control,**kw):
        self.t0=time.time()
        t=self.trainer
        if self.previous:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            p=self.previous
            a=torch.load(p/'continuation.pt',map_location='cpu',weights_only=True)
            z=load_file(str(p/'adapter_model.safetensors'))
            set_peft_model_state_dict(t.policy_model,z)
            t.value_model.load_state_dict(a['value'])
            t.optimizer.load_state_dict(a['optimizer'])
            t.lr_scheduler.load_state_dict(a['lr'])
            assert abs(t.optimizer.param_groups[0]['lr']-t.lr_scheduler.get_last_lr()[0])<1.e-15
            if a['snapshot']!=snapshot(t):raise ValueError('Policy or critic failed to restore')
            state.log_history=a['history']
            state.global_step=a['step']
            state.episode=state.global_step*self.batch
            assert state.global_step==self.restored and state.max_steps==self.steps
            # The upstream trainer computes its loop bound immediately
            # after this callback. All schedule lengths are already fixed.
            args.num_total_batches=self.steps-self.restored
            restore_rng(a['rng'])
            print('Restored policy, critic, optimizer, scheduler, episode counter and RNG',self.restored,flush=True)
        control.should_save=False
        return control

    def save(self,state):
        t=self.trainer
        p=self.target/f'checkpoint-{state.global_step}'
        assert not p.exists(),p
        work=self.target/f'staging-{state.global_step}-{os.getpid()}'
        work.mkdir(parents=True,exist_ok=False)
        record=rng()
        t.policy_model.save_pretrained(str(work),safe_serialization=True,save_embedding_layers=False)
        snap=snapshot(t)
        torch.save(dict(value=t.value_model.state_dict(),optimizer=t.optimizer.state_dict(),
            lr=t.lr_scheduler.state_dict(),rng=record,step=state.global_step,
            history=state.log_history,snapshot=snap),work/'continuation.pt')
        files={k:digest(work/k) for k in ('adapter_config.json','adapter_model.safetensors','continuation.pt')}
        once(work/'seal.json',dict(spec=self.spec,files=files,step=state.global_step,
                                  snapshot=snap,initial=self.initial))
        work.rename(p)
        restore_rng(record)

    def on_step_end(self,args,state,control,**kw):
        t=self.trainer
        records=t.reward_model.backbone.records
        k=state.global_step
        assert len(records)==self.batch and state.episode==k*self.batch
        assert [x[0] for x in records]==self.order[(k-1)*self.batch:k*self.batch]
        value=sum(x[2] for x in records)/self.batch
        metrics=state.log_history[-1]
        assert 'objective/scores' in metrics and abs(value-metrics['objective/scores'])<1.e-6
        assert all(not isinstance(x,float) or math.isfinite(x) for x in metrics.values())
        path=self.logdir/f'draw-{k-1:03d}.json'
        once(path,dict(samples=records))
        records.clear()
        if k%self.stride==0 or k==self.steps:self.save(state)
        print('step',k,'reward',value,'elapsed',round(time.time()-self.t0,3),flush=True)
        control.should_save=False
        return control

    def on_train_end(self,args,state,control,**kw):
        assert state.global_step==self.steps and state.episode==self.steps*self.batch
        current=snapshot(self.trainer)
        assert all(current[tag]!=self.initial[tag] for tag in ('policy','value')), 'No policy or value update'
        control.should_save=False
        return control


def execute(*,src,output,logs,options,indices,tokens,judge,model,tokenizer,previous=None,allowed=None):
    from peft import LoraConfig
    from torch.utils.data import DataLoader
    start=time.time()
    official=upstream(src)
    batch=options['batch']
    steps=options['steps']
    cpu=options.get('cpu',False)
    seed=options['trial']
    stride=options['stride']
    assert batch%options['micro']==0 and steps*batch==len(indices)
    assert len(tokens)==len({tuple(z) for z in tokens}) and all(tokenizer.pad_token_id not in u for u in tokens)
    spec=dict(parameters=options,upstream=PIN,code=digest(__file__),inputs=identify(tokens),
              schedule=indices,allowed=allowed)
    once(logs/'spec.json',spec)
    hook=Trace(logs,output,indices,batch,steps,stride,previous,identify(spec))
    if allowed:
        model.get_output_embeddings().register_forward_hook(restricted(allowed))
    actor=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules=MODULES,task_type='CAUSAL_LM')
    critic=Value(model.config.hidden_size)
    pad=tokenizer.pad_token_id
    reward=Reward(tokens,judge,pad)
    cc=ordered(tokens,pad)
    settings=official.PPOConfig(output_dir=str(output),total_episodes=batch*steps,
        per_device_train_batch_size=options['micro'],gradient_accumulation_steps=batch//options['micro'],
        local_rollout_forward_batch_size=options['forward'],num_sample_generations=0,
        num_mini_batches=1,num_ppo_epochs=1,temperature=1.,response_length=options['length'],
        stop_token='eos' if not allowed else None,kl_coef=.05,kl_estimator='k1',cliprange=.2,
        learning_rate=options['lr'],lr_scheduler_type='constant_with_warmup',warmup_steps=min(5,steps-1),
        optim='adamw_torch' if cpu else 'adamw_torch_fused',weight_decay=0.,max_grad_norm=1.,
        bf16=not cpu,use_cpu=cpu,gradient_checkpointing=False,logging_steps=1,seed=seed,data_seed=seed,
        save_strategy='no',disable_tqdm=True,report_to='none',dataloader_num_workers=0,
        remove_unused_columns=False,push_to_hub=False)
    t=official.PPOTrainer(args=settings,processing_class=tokenizer,model=model,ref_model=None,
        train_dataset=indices,data_collator=cc,eval_dataset=indices[:batch],value_model=critic,
        reward_model=reward,peft_config=actor,callbacks=[hook])
    assert t.accelerator.num_processes==1 and t.args.num_total_batches==steps
    critic.backbone.attach(t.policy_model)
    hook.attach(t)
    # A sampler, independent of the accelerator RNG, enforces the exact
    # same chronological prompts, repeats and batch boundaries as GRPO.
    t.dataloader=DataLoader(indices[hook.restored*batch:],batch_size=batch,collate_fn=cc,shuffle=False,
                            generator=torch.Generator().manual_seed(seed),drop_last=True)
    ready=time.time()
    t.train()
    end=time.time()
    dest=output/f'checkpoint-{steps}'
    mark=json.loads((dest/'seal.json').read_text())
    metric=dict(steps=steps,feedback=batch*steps,history=t.state.log_history,
                weights=[mark['files'][s] for s in ('adapter_model.safetensors','adapter_config.json')],
                adapter=str(dest),policy=snapshot(t),initial=hook.initial,restored=hook.restored,
                start=start,ready=ready,end=end,seconds=end-ready,total_seconds=end-start,
                peak_gib=0 if cpu else torch.cuda.max_memory_allocated()/2**30)
    once(logs/'done.json',metric)
    return metric


def miniature(src,folder,restore=False,language=False):
    from transformers import Qwen3ForCausalLM, Qwen3Config, set_seed
    from tokenizers import Tokenizer,models
    from transformers import PreTrainedTokenizerFast
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('This synthetic test is for CPU only')
    set_seed(27)
    options=dict(cpu=True,steps=3,trial=27,micro=2,forward=4,batch=8,lr=.002,stride=2,length=4 if language else 1)
    tk=Tokenizer(models.WordLevel(vocab={f'w{i}':i for i in range(64)},unk_token='w63'))
    tok=PreTrainedTokenizerFast(tokenizer_object=tk,pad_token='w0',eos_token='w1',unk_token='w63')
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
        pad_token_id=0,bos_token_id=2,eos_token_id=1,tie_word_embeddings=True))
    tokens=[[3,5,8+i]+[22]*(i%3) for i in range(8)]
    def score(i,ids):
        return int(bool(ids) and (ids[0]%2)==(i%2)),ids
    previous=folder/'full'/'checkpoint-2' if restore else None
    path=folder/('resume' if restore else 'full')
    x=execute(src=src,logs=path,output=path,options=options,indices=list(range(8))*3,tokens=tokens,
        judge=score,model=model,tokenizer=tok,previous=previous,allowed=None if language else [5,6,7,8])
    if restore:
        a=folder/'full'
        assert json.loads((a/'done.json').read_text())['policy']==x['policy']
        assert digest(a/'draw-002.json')==digest(path/'draw-002.json')
        print('Fresh process replay equals uninterrupted third step for both actor and value head.')
    print(x['policy'],x['seconds'])

