import hashlib,json,os,random,re,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from risk_schema import target_only, validate_prediction


class TransientGPUActivity(RuntimeError):
    pass


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path, rows):
    with Path(path).open('w', encoding='utf-8') as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + '\n')


def parse_prediction(text, *, allow_fences=True):
    s=text.strip() if allow_fences else text
    if allow_fences and s.startswith('```') and s.endswith('```'):
        s=re.sub(r'^```(?:json)?\s*','',s,flags=re.I)[:-3].strip()
    def pairs(items):
        out={}
        for k,v in items:
            if k in out: raise ValueError(f'duplicate JSON key: {k}')
            out[k]=v
        return out
    def bad_constant(x): raise ValueError(f'non-JSON constant: {x}')
    try: return json.loads(s,object_pairs_hook=pairs,parse_constant=bad_constant),None
    except (ValueError,TypeError,RecursionError) as e: return None,str(e)

def schema_errors(obj):
    try: return validate_prediction(obj)
    except (TypeError,ValueError,KeyError) as e: return [f'malformed field type: {e}']


def checked_attempt(text):
    obj, error = parse_prediction(text)
    errors = [] if error else schema_errors(obj)
    return dict(text=text, parsed=obj, parse_error=error, schema_errors=errors)


def accepted(attempt):
    return not (attempt["parse_error"] or attempt["schema_errors"] or attempt.get("generation_error"))

def load_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]

def gpu_guard():
    """Reject concurrent compute jobs on the one GPU selected by the launcher."""
    if os.environ.get("KW_GPU_GUARD") != "1":  # off by default: inside containers nvidia-smi lists host PIDs, so this process looks like another job
        return
    selector = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
    if not selector or ',' in selector:
        raise RuntimeError('Select exactly one CUDA GPU.')
    processes = subprocess.check_output([
        'nvidia-smi', '-i', selector, '--query-compute-apps=pid',
        '--format=csv,noheader,nounits',
    ], text=True)
    others = [int(line.strip()) for line in processes.splitlines()
              if line.strip().isdigit() and int(line.strip()) != os.getpid()]
    if others:
        raise TransientGPUActivity(f'GPU {selector} has other compute processes: {others}')


def seed_all(seed):
    gpu_guard()
    import numpy as np,torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

def load_model(model_path,attention='sdpa',adapter=None,max_pixels=384*32*32):
    gpu_guard()
    import torch
    from transformers import Qwen3VLForConditionalGeneration,AutoProcessor
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported(): raise RuntimeError('single bf16 CUDA GPU required')
    processor=AutoProcessor.from_pretrained(model_path,min_pixels=128*32*32,max_pixels=max_pixels)
    processor.image_processor.size={'shortest_edge':128*32*32,'longest_edge':max_pixels}
    model=Qwen3VLForConditionalGeneration.from_pretrained(model_path,dtype=torch.bfloat16,device_map={'':0},attn_implementation=attention)
    if adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,adapter)
    model.generation_config.do_sample=False
    model.generation_config.temperature=None; model.generation_config.top_p=None; model.generation_config.top_k=None
    model._run_identity={'model':str(Path(model_path).resolve()),'adapter':None}
    if adapter:
        model._run_identity['adapter']=hashlib.sha256((Path(adapter)/'adapter_model.safetensors').read_bytes()).hexdigest()
    return model,processor

def encode_sample(processor,row,image_root,prompt,training=False):
    from PIL import Image,ImageOps
    path=Path(image_root)/row['image']
    with Image.open(path) as im: image=ImageOps.exif_transpose(im).convert('RGB')
    messages=[{'role':'system','content':prompt},
              {'role':'user','content':[{'type':'image'},{'type':'text','text':'이 현장사진을 평가하고 지정된 JSON 하나만 출력한다.'}]}]
    prefix=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    batch=processor(text=[prefix],images=[image],return_tensors='pt')
    if training:
        answer=json.dumps(target_only(row['target']),ensure_ascii=False,separators=(',',':'))
        messages.append({'role':'assistant','content':answer})
        full=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=False)
        full_batch=processor(text=[full],images=[image],return_tensors='pt')
        n=batch['input_ids'].shape[-1]
        if not (full_batch['input_ids'][0,:n]==batch['input_ids'][0]).all(): raise RuntimeError('assistant mask prefix mismatch')
        labels=full_batch['input_ids'].clone(); labels[:,:n]=-100
        if not (labels!=-100).any(): raise RuntimeError('empty assistant labels')
        full_batch['labels']=labels; batch=full_batch
    grid=batch['image_grid_thw'][0]
    tokens=int(grid.prod())//processor.image_processor.merge_size**2
    max_tokens=processor.image_processor.size['longest_edge']//(processor.image_processor.patch_size*processor.image_processor.merge_size)**2
    if tokens>max_tokens: raise RuntimeError(f'image token cap exceeded: {tokens}>{max_tokens}')
    return batch

def read_progress(path,expected_ids):
    if not Path(path).exists(): return [],''
    lines=Path(path).read_text(encoding='utf-8').splitlines(keepends=True); records=[]; tail=''
    for i,line in enumerate(lines):
        try: record=json.loads(line)
        except (json.JSONDecodeError,UnicodeError):
            if i!=len(lines)-1: raise ValueError('corrupt non-final progress record')
            tail=line; break
        if i>=len(expected_ids) or record.get('sample_id')!=expected_ids[i]: raise ValueError('progress IDs do not match expected order')
        records.append(record)
    return records,tail

def infer_rows(model,processor,rows,image_root,prompt,out_path,max_new_tokens=600):
    import torch
    out_path=Path(out_path); out_path.parent.mkdir(parents=True,exist_ok=True)
    raw_path=out_path.with_suffix('.raw.jsonl'); meta_path=out_path.with_suffix('.meta.json'); manifest_path=out_path.with_suffix('.run.json')
    image_root = Path(image_root).resolve()
    image_versions = []
    for row in rows:
        stat = (image_root / row['image']).stat()
        image_versions.append((stat.st_size, stat.st_mtime_ns))
    configuration = dict(rows=rows, image_root=str(image_root), image_versions=image_versions,
                         prompt=prompt, model=model._run_identity,
                         max_pixels=processor.image_processor.size, max_new_tokens=max_new_tokens,
                         retry_token_limit=max_new_tokens + 256)
    signature = hashlib.sha256(
        json.dumps(configuration, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())['signature']!=signature: raise RuntimeError('run inputs changed; use a new output path')
    else:
        if out_path.exists() or raw_path.exists(): raise RuntimeError('existing predictions lack provenance')
        dump(manifest_path,{'signature':signature,'model':model._run_identity})
    records,tail=read_progress(raw_path,[r['sample_id'] for r in rows])
    if tail:
        raw_path.with_suffix('.interrupted_tail.txt').write_text(tail,encoding='utf-8')
        write_jsonl(raw_path,records)
    model.eval(); torch.cuda.reset_peak_memory_stats(); t0=time.perf_counter()
    with raw_path.open('a',encoding='utf-8') as raw:
        for i in range(len(records),len(rows)):
            row=rows[i]
            if i%10==0: gpu_guard()
            start=time.perf_counter()
            inputs=encode_sample(processor,row,image_root,prompt).to('cuda')
            attempts = []
            for limit in (max_new_tokens, max_new_tokens + 256):
                with torch.inference_mode():
                    ids=model.generate(**inputs,do_sample=False,max_new_tokens=limit,use_cache=True)
                new_ids=ids[0,inputs['input_ids'].shape[-1]:]
                text=processor.decode(new_ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                attempt = checked_attempt(text)
                attempts.append(attempt)
                if accepted(attempt):
                    break
            prediction=attempt["parsed"] if accepted(attempt) else {}
            rec=dict(sample_id=row['sample_id'],prediction=prediction,attempts=attempts,**attempt,new_tokens=len(new_ids),seconds=time.perf_counter()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            raw.write(json.dumps(rec,ensure_ascii=False)+'\n'); raw.flush(); os.fsync(raw.fileno()); records.append(rec)
            if (i+1)%5==0 or i==0: print(f'infer {i+1}/{len(rows)} elapsed={time.perf_counter()-t0:.1f}s',flush=True)
            del ids,new_ids,inputs
    pred_rows=[{'sample_id':r['sample_id'],'prediction':r['prediction']} for r in records]
    partial=out_path.with_suffix('.pending.jsonl'); write_jsonl(partial,pred_rows); partial.replace(out_path)
    parse_fail=sum(r['parse_error'] is not None for r in records); schema_fail=sum(bool(r['schema_errors']) for r in records)
    metadata=dict(n=len(rows),parse_failures=parse_fail,parse_failure_rate=parse_fail/len(rows),schema_failures=schema_fail,schema_failure_rate=schema_fail/len(rows),fenced_outputs=sum(r['text'].strip().startswith('```') for r in records),token_cap_hits=sum(r['new_tokens']>=max_new_tokens for r in records),max_new_tokens=max_new_tokens,do_sample=False,total_seconds=sum(r['seconds'] for r in records),mean_seconds=sum(r['seconds'] for r in records)/len(records),peak_allocated_gib=max(r['peak_allocated_gib'] for r in records),peak_reserved_gib=max(r['peak_reserved_gib'] for r in records))
    dump(meta_path,metadata)
    print(json.dumps(metadata,ensure_ascii=False),flush=True)
    return metadata
