import argparse
from pathlib import Path
from common import seed_all,load_model,load_rows,infer_rows
def main():
    ap=argparse.ArgumentParser()
    for name in ['model','input','image-root','prompt','out']: ap.add_argument('--'+name,required=True)
    ap.add_argument('--adapter'); ap.add_argument('--attention',default='sdpa'); ap.add_argument('--max-pixels',type=int,default=384*32*32)
    ap.add_argument('--max-new-tokens',type=int,default=900); ap.add_argument('--seed',type=int,default=42)
    a=ap.parse_args(); seed_all(a.seed)
    rows=load_rows(a.input)
    if not rows or len(rows) != len({r['sample_id'] for r in rows}):
        raise ValueError('Inference rows must be non-empty with unique sample IDs.')
    model,proc=load_model(a.model,a.attention,a.adapter,a.max_pixels)
    infer_rows(model,proc,rows,a.image_root,Path(a.prompt).read_text(),a.out,a.max_new_tokens)
if __name__=='__main__': main()
