"""Two optimizer minibatches per batch of fresh TRL PPO responses."""
import json
import os
import time
from . import ppo_callbacks as support
from .ppo_callbacks import (MODULES, PIN, Reward, Trace, Value, digest, identify,
                             once, ordered, restricted, snapshot, torch, upstream)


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
    assert batch%(options['micro']*2)==0
    assert batch%options['micro']==0 and steps*batch==len(indices)
    assert len(tokens)==len({tuple(z) for z in tokens}) and all(tokenizer.pad_token_id not in u for u in tokens)
    spec=dict(parameters=options,upstream=PIN,code=digest(__file__),support=digest(support.__file__),inputs=identify(tokens),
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
        num_mini_batches=2,num_ppo_epochs=1,temperature=1.,response_length=options['length'],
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
    # TRL initializes its global rollout size from microbatch times
    # accumulation. Its inner PPO pass uses smaller minibatches. Give
    # Accelerate the length of a minibatch so each minibatch updates
    # the policy once. Retain TRL's global rollout size and time base.
    assert t.args.batch_size==batch and t.args.local_mini_batch_size==batch//2
    per_update=t.args.local_mini_batch_size//t.args.per_device_train_batch_size
    t.accelerator.gradient_accumulation_steps=per_update
    t.args.gradient_accumulation_steps=per_update
    assert t.accelerator.gradient_accumulation_steps==per_update
    critic.backbone.attach(t.policy_model)
    hook.attach(t)
    # A sampler, independent of the accelerator RNG, enforces the exact
    # same chronological prompts, repeats and batch boundaries as GRPO.
    t.dataloader=DataLoader(indices[hook.restored*batch:],batch_size=batch,collate_fn=cc,shuffle=False,
                            generator=torch.Generator().manual_seed(seed),drop_last=True)
    ready=time.time()
    t.train()
    end=time.time()
    updates={int(z['step']) for z in t.optimizer.state_dict()['state'].values() if 'step' in z}
    assert updates=={2*steps},updates
    dest=output/f'checkpoint-{steps}'
    mark=json.loads((dest/'seal.json').read_text())
    metric=dict(optimizer_updates=2*steps,steps=steps,feedback=batch*steps,history=t.state.log_history,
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

