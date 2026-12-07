"""Single-GPU bf16 LoRA with assistant-only supervision and a fixed epoch count."""
import argparse,json,math,random,shutil,time
from pathlib import Path
from common import seed_all,gpu_guard,load_model,load_rows,encode_sample,dump

def reject_completed_run(root):
    if (Path(root)/'training_summary.json').exists():
        raise RuntimeError('Completed output already exists; use a fresh directory to avoid stale result reuse')

def main():
    ap=argparse.ArgumentParser()
    for k in ['model','train','image-root','prompt','out']: ap.add_argument('--'+k,required=True)
    ap.add_argument('--seed',type=int,default=42); ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--grad-accum',type=int,default=16); ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--max-pixels',type=int,default=384*32*32); ap.add_argument('--attention',default='sdpa')
    ap.add_argument('--preflight',action='store_true')
    a=ap.parse_args(); seed_all(a.seed); gpu_guard()
    import torch
    from peft import LoraConfig,get_peft_model
    from transformers import get_cosine_schedule_with_warmup
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    if not a.preflight:
        reject_completed_run(root)
    if not a.preflight and ((root/'history.json').exists() or (root/'steps.jsonl').exists()):
        retry=root.parent/(root.name+'_interrupted_'+str(time.time_ns()))
        root.rename(retry); root.mkdir()
        print(f'preserved interrupted training at {retry}; restarting reproducibly',flush=True)
    prompt=Path(a.prompt).read_text(); train=load_rows(a.train)
    if not train or len(train) != len({r['sample_id'] for r in train}):
        raise ValueError('Training rows must be non-empty with unique sample IDs.')
    model,proc=load_model(a.model,a.attention,max_pixels=a.max_pixels)
    config=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',task_type='CAUSAL_LM',target_modules=r'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))')
    model=get_peft_model(model,config)
    model.enable_input_require_grads(); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    assert trainable and all('lora_' in n and 'language_model' in n for n,p in trainable)
    model.print_trainable_parameters()
    optim=torch.optim.AdamW([p for n,p in trainable],lr=a.lr,weight_decay=.01)
    updates_per_epoch=math.ceil(len(train)/a.grad_accum); total_steps=updates_per_epoch*a.epochs
    scheduler=get_cosine_schedule_with_warmup(optim,math.ceil(total_steps*.03),total_steps)
    if a.preflight:
        model.train(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        row=max(train,key=lambda r:len(json.dumps(r['target'],ensure_ascii=False)))
        audit=root.parent/'token_audit.json'
        if audit.exists():
            worst=json.loads(audit.read_text())['max_sequence']['sample_id']
            row=next(r for r in train if r['sample_id']==worst)
        batch=encode_sample(proc,row,a.image_root,prompt,True).to('cuda')
        loss=model(**batch,use_cache=False).loss
        if not torch.isfinite(loss): raise RuntimeError('non-finite preflight loss')
        loss.backward()
        grads=[p.grad for n,p in trainable if p.grad is not None]
        if not grads or not any(bool((g!=0).any()) for g in grads): raise RuntimeError('LoRA gradients missing')
        if not all(bool(torch.isfinite(g).all()) for g in grads): raise RuntimeError('non-finite gradients')
        optim.step(); torch.cuda.synchronize()
        stats=dict(sample_id=row['sample_id'],loss=float(loss.detach()),sequence_tokens=batch['input_ids'].shape[-1],supervised_tokens=int((batch['labels']!=-100).sum()),image_grid=batch['image_grid_thw'].tolist(),trainable_parameters=sum(p.numel() for n,p in trainable),seconds=time.perf_counter()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        dump(root/'preflight.json',stats); print(json.dumps(stats),flush=True); return
    history=[]; steps=[]; training_seconds=0.; training_peak=0.; reserved_peak=0.
    started=time.perf_counter(); global_step=0
    for epoch in range(1,a.epochs+1):
        if shutil.disk_usage(root).free<2*2**30: raise RuntimeError('less than 2 GiB disk free')
        gpu_guard(); model.train(); torch.cuda.reset_peak_memory_stats()
        ordered=train.copy(); random.Random(a.seed+epoch).shuffle(ordered)
        epoch_start=time.perf_counter(); sum_loss=0.; n_tokens=0
        for batch_start in range(0,len(ordered),a.grad_accum):
            gpu_guard(); tick=time.perf_counter(); group=ordered[batch_start:batch_start+a.grad_accum]
            optim.zero_grad(set_to_none=True); group_loss=0.
            for row in group:
                inputs=encode_sample(proc,row,a.image_root,prompt,True).to('cuda')
                out=model(**inputs,use_cache=False); loss=out.loss
                if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
                (loss/len(group)).backward()
                n=int((inputs['labels'][:,1:]!=-100).sum()); sum_loss+=float(loss.detach())*n; n_tokens+=n; group_loss+=float(loss.detach())/len(group)
                del inputs,out,loss
            grad_norm=torch.nn.utils.clip_grad_norm_([p for n,p in trainable],1.0)
            if not torch.isfinite(grad_norm): raise RuntimeError('non-finite gradient norm')
            optim.step(); scheduler.step(); torch.cuda.synchronize(); global_step+=1
            step=dict(epoch=epoch,step=global_step,loss=group_loss,lr=scheduler.get_last_lr()[0],seconds=time.perf_counter()-tick,grad_norm=float(grad_norm))
            steps.append(step)
            with (root/'steps.jsonl').open('a') as f: f.write(json.dumps(step)+'\n')
            print('train '+json.dumps(step),flush=True)
        epoch_seconds=time.perf_counter()-epoch_start; training_seconds+=epoch_seconds
        training_peak=max(training_peak,torch.cuda.max_memory_allocated()/2**30); reserved_peak=max(reserved_peak,torch.cuda.max_memory_reserved()/2**30)
        optim.zero_grad(set_to_none=True)
        checkpoint=root/f'epoch-{epoch}'; model.save_pretrained(checkpoint); proc.save_pretrained(checkpoint)
        entry=dict(epoch=epoch,train_loss=sum_loss/n_tokens,checkpoint=str(checkpoint.resolve()),training_seconds=epoch_seconds)
        history.append(entry); dump(root/'history.json',history)
        print('epoch_complete '+json.dumps(entry),flush=True)
    summary=dict(hyperparameters=vars(a),lora=dict(r=16,alpha=32,dropout=.05,target='language_model attention and MLP linear layers only'),trainable_parameters=sum(p.numel() for n,p in trainable),optimizer_steps=global_step,training_seconds=training_seconds,total_seconds=time.perf_counter()-started,mean_optimizer_step_seconds=sum(s['seconds'] for s in steps)/len(steps),peak_training_allocated_gib=training_peak,peak_training_reserved_gib=reserved_peak,fixed_epoch=a.epochs,checkpoint=history[-1]['checkpoint'],selection='fixed epoch set before training; no validation or test selection')
    dump(root/'training_summary.json',summary); print('TRAIN_COMPLETE '+json.dumps(summary),flush=True)
if __name__=='__main__': main()
