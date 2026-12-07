"""Experimental new-text continuation with the existing prefix DiT, no training.

First run --plan-only locally; actual inference requires the UBELIX CUDA env.
Original val_dit_iam.py and training code are unchanged.
"""
import argparse
import hashlib
import html
import json
import random
import tempfile
from pathlib import Path

import h5py
import numpy as np
import yaml
from PIL import Image,ImageDraw

from check.dit_new_text import plan_case


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def render(seq):
    xy=seq[:,:2];span=np.maximum(np.ptp(xy,axis=0),1e-6)
    scale=min(100/span[1],3000/span[0]);size=tuple(np.ceil(span*scale+20).astype(int))
    image=Image.new('RGB',(size[0]*3,size[1]*3),'white');draw=ImageDraw.Draw(image)
    points=np.column_stack(((xy[:,0]-xy[:,0].min())*scale+10,(xy[:,1].max()-xy[:,1])*scale+10))*3
    for i,(x,y) in enumerate(points):
        if i+1<len(points) and seq[i,2]==1:draw.line([tuple(points[i]),tuple(points[i+1])],fill='black',width=6)
        else:draw.ellipse((x-3,y-3,x+3,y+3),fill='black')
    return image.resize(size,Image.Resampling.LANCZOS)


def save_sequence(output,stem,seq):
    # Same path-preserving export used for plotting review, with no jump filter.
    from check.dit_new_text import trajectory_strokes as strokes
    from check.export_vae_a4 import svg_document
    xy=seq[:,:2];span=np.maximum(np.ptp(xy,axis=0),1e-6);scale=min(250/span[0],140/span[1])
    placed=[np.column_stack(((s[:,0]-xy[:,0].min())*scale+20,(xy[:,1].max()-s[:,1])*scale+30)) for s in strokes(seq)]
    np.save(output/(stem+'.npy'),seq)
    (output/(stem+'.svg')).write_text(svg_document(297,210,[(stem,placed)],.3))
    render(seq).save(output/(stem+'.png'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/dit_iam_prefix_scaled_0125.yaml'))
    p.add_argument('--checkpoint',type=Path,default=Path('outputs/iam_dit_prefix_scaled_0125/run_tmdkmzqf/ckpt/dit_epoch_1000.pt'))
    p.add_argument('--reference-keys',nargs='+',default=['d04-257z-06.xml','b04-275z-05.xml','h09-370z-02.xml'])
    p.add_argument('--text',nargs='+',default=['Hello world.','The weather is nice today.'],help='One or more quoted continuation strings')
    p.add_argument('--length-scale',type=float,default=1.)
    p.add_argument('--max-points',type=int,default=4096)
    p.add_argument('--output-base',type=Path,default=Path('outputs/iam_dit_new_text'))
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--ocr-eval',action='store_true',help='Evaluate only the generated continuation image against its requested text')
    a=p.parse_args();config=yaml.safe_load(a.config.read_text())
    vocabulary=list(json.loads(Path(config['text_file']).read_text()))
    if config.get('reference_mode')!='prefix' or config.get('append_val_sentinel',True):raise ValueError('Requires IAM prefix config without extra sentinel')
    multiplier=float(config['coordinate_multiplier']);cases=[]
    with h5py.File(config['val_file']) as hf:
        if not np.isclose(float(hf.attrs.get('coordinate_multiplier',1)),multiplier):raise ValueError('Data scale mismatch')
        for key in a.reference_keys:
            group=hf[key];reference=group['line_text'][()].decode('utf-8')
            from check.dit_new_text import choose_prefix
            control=reference[choose_prefix(reference):].strip()
            for kind,target in [('original_text_control',control)]+[('new_text',t) for t in a.text]:
                meta,prefix=plan_case(group,key,target,vocabulary,a.length_scale,a.max_points)
                meta['case_type']=kind;meta['seed']=config.get('seed',42)
                cases.append((meta,prefix))
    a.output_base.mkdir(parents=True,exist_ok=True);output=Path(tempfile.mkdtemp(prefix='run_',dir=a.output_base))
    manifest={'experiment':'Prefix concatenation with new text; not independent-reference training',
              'plan_only':a.plan_only,'config':config,'checkpoint':str(a.checkpoint),
              'sampling_timesteps':20,'cfg_scale':1.,'latent':'sampled z, matching original validation',
              'gmm_sampling':'Original sample_from_params greedy=True: categorical mixture choice with component mean XY; not pi argmax',
              'limitations':['Prefix-only GroupNorm encoding differs from original full-line encoding; original-text control is required.',
                             'Output length is a heuristic; target may be stretched or compressed.',
                             'Suffix cut is the retained latent block boundary, not a guarantee of semantic character alignment.',
                             'No new-text GT trajectory exists; no DTW or GT word-boundary style scores are reported.'],
              'cases':[x[0] for x in cases]}
    (output/'plan.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('Output:',output,flush=True)
    for meta,_ in cases:print(meta['reference_key'],repr(meta['prefix_text']),'+',repr(meta['target_text']),'=>',meta['estimated_total_points'],'points',flush=True)
    if a.plan_only:return
    import torch
    from model.vae import VAE
    from model.dit import DiT
    from model.diffusion import Diffusion
    from model.gmm import get_mixture_coef,sample_from_params
    from utils.utils import ModelConfig
    if not torch.cuda.is_available():raise RuntimeError('Run inference as a CUDA job on UBELIX')
    if not a.checkpoint.is_file() or not Path(config['vae_model_path']).is_file():raise FileNotFoundError('Missing DiT or VAE checkpoint')
    device=torch.device('cuda')
    config['num_text_embedding']=len(vocabulary)+1
    vae_ckpt=torch.load(config['vae_model_path'],map_location='cpu',weights_only=False)
    if not np.isclose(vae_ckpt.get('config',{}).get('coordinate_multiplier',1),multiplier):raise ValueError('VAE scale mismatch')
    vae=VAE(ModelConfig(config)).to(device)
    strip=lambda state:{(k[7:] if k.startswith('module.') else k):v for k,v in state.items()}
    vae.load_state_dict(strip(vae_ckpt['model_state_dict']),strict=True);del vae_ckpt
    dit_ckpt=torch.load(str(a.checkpoint),map_location='cpu',weights_only=False)
    trained=dit_ckpt.get('config',{})
    if not trained:
        run_config=a.checkpoint.resolve().parent.parent/'config.yaml'
        if not run_config.is_file():raise ValueError('Legacy checkpoint needs its original run config.yaml to verify the VAE and vocabulary')
        trained=yaml.safe_load(run_config.read_text())
    if trained:
        for field in ['coordinate_multiplier','reference_mode','text_file','vae_model_path','dim','depth','heads','latent_dim']:
            if trained.get(field)!=config.get(field):raise ValueError('DiT/config mismatch: '+field)
    vae_digest=sha(config['vae_model_path'])
    # Periodic legacy checkpoints contain no config; record exact identities.
    manifest['vae_sha256']=vae_digest;manifest['dit_sha256']=sha(a.checkpoint)
    dit=DiT(ModelConfig(config)).to(device);dit.load_state_dict(strip(dit_ckpt['model_state_dict']),strict=True);del dit_ckpt
    vae.eval().requires_grad_(False);dit.eval().requires_grad_(False)
    diffusion=Diffusion(noise_steps=1000,schedule_type='cosine',device=device)
    index={c:i for i,c in enumerate(vocabulary)};sections=[]
    with torch.inference_mode():
        for i,(meta,prefix) in enumerate(cases):
            seed=meta['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            keep=meta['retained_prefix_latent_blocks'];total=meta['estimated_total_points']//8
            padded=np.tile(np.array([0,0,0,0,1],np.float32),(keep*8,1));padded[:len(prefix)]=prefix
            data=torch.from_numpy(padded.T[None]).to(device)
            z,_,_=vae.encode(data)
            if z.shape[-1]!=keep:raise ValueError('Unexpected encoder compression')
            cond=torch.zeros((1,total,z.shape[1]),device=device);cond[:,:keep]=z.permute(0,2,1)
            text=torch.tensor([[index[c] for c in meta['conditioning_text']]],device=device)
            noise_mask=torch.ones((1,total),device=device);noise_mask[:,:keep]=0
            pad_mask=torch.ones_like(noise_mask)
            predicted=diffusion.ddim_sample(dit,1,cond,text,noise_mask,pad_mask,sampling_timesteps=20,eta=0.,cfg_scale=1.)
            mixed=torch.where(noise_mask.bool().unsqueeze(-1),predicted,cond)
            if not torch.equal(mixed[:,:keep],cond[:,:keep]):raise AssertionError('Prefix latent changed')
            decoded=vae.decode(mixed.permute(0,2,1))
            params=get_mixture_coef(decoded,num_mixture=20)[:7]
            full=sample_from_params([p[0].cpu() for p in params],temp=.1,max_seq_len=total*8,greedy=True)
            if full.shape!=(total*8,5) or not np.isfinite(full).all():raise ValueError('Invalid decoded output')
            full[:,:2]/=multiplier
            reference=prefix.copy();reference[:,:2]/=multiplier
            continuation=full[keep*8:].copy()
            stem=f'{i:03d}'
            for tag,array in [('reference_prefix',reference),('full',full),('continuation',continuation)]:save_sequence(output,stem+'_'+tag,array)
            meta.update(index=i,full_npy=stem+'_full.npy',continuation_npy=stem+'_continuation.npy',reference_prefix_npy=stem+'_reference_prefix.npy')
            sections.append(f'<article><h2>{i}: {html.escape(meta["reference_key"])} / {meta["case_type"]}</h2><p>Prefix: {html.escape(meta["prefix_text"])} | Target: {html.escape(meta["target_text"])}</p><h3>Provided prefix</h3><img src="{stem}_reference_prefix.png"><h3>Decoded whole line</h3><img src="{stem}_full.png"><h3>Generated continuation only (latent boundary cut)</h3><img src="{stem}_continuation.png"></article>')
            print(i+1,'/',len(cases),'done',flush=True)
    ocr_summary=''
    if a.ocr_eval:
        del vae,dit,diffusion
        torch.cuda.empty_cache()
        from check.pretrained_metrics import TrOCR
        from check.text_metrics import text_score,aggregate_text,TEXT_PROTOCOL
        evaluation_config=yaml.safe_load(Path('configs/pretrained_iam_eval.yaml').read_text())
        ocr=TrOCR(evaluation_config,device)
        for meta,_ in cases:
            with Image.open(output/f'{meta["index"]:03d}_continuation.png') as im:
                prediction=ocr.recognize([im.convert('RGB')])[0]
            meta['ocr']=text_score(meta['target_text'],prediction)
        manifest['ocr_summary']={kind:aggregate_text([meta['ocr'] for meta,_ in cases if meta['case_type']==kind]) for kind in ['original_text_control','new_text']}
        manifest['ocr_text_protocol']=TEXT_PROTOCOL
        ocr_summary='<h2>Continuation OCR</h2><pre>'+html.escape(json.dumps(manifest['ocr_summary'],indent=2))+'</pre>'
        print(json.dumps(manifest['ocr_summary'],indent=2),flush=True)
    (output/'report.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font-family:system-ui;margin:24px}img{display:block;max-width:100%}article{padding:20px 0;border-bottom:1px solid #ccc}</style><h1>Experimental new-text continuation</h1><p>Only prefix trajectory is supplied; original suffix control and new text share that prefix. Duration is estimated. No target GT/DTW exists for new text.</p>'+ocr_summary+''.join(sections))
    print('Results:',output,flush=True)


if __name__=='__main__':main()
