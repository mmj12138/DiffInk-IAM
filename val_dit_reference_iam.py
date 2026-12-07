"""Generate entire target latent from an independent reference; decode target only.

Default validation uses held-out target text/length for controlled comparison.
--text instead generates new text; its duration is estimated from full reference.
"""
import argparse
import html
import json
import math
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

from dataset.iam_reference_dataset import IAMReferenceDataset
from generate_dit_iam_text import save_sequence
from model.dit_reference import ReferenceDiT
from model.gmm import get_mixture_coef,sample_from_params
from model.vae import VAE
from trainer.dit_reference_trainer import TRAINING_IMPL,encode_batch,sample_target
from train_dit_reference_iam import file_hash,strip
from utils.utils import ModelConfig,set_seed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--max-samples',default='9',help='Count or all')
    p.add_argument('--reference-key',help='Full validation reference key, required with --text')
    p.add_argument('--text',help='New target text; excludes reference transcription')
    p.add_argument('--length-scale',type=float,default=1.)
    p.add_argument('--reference-ablation',action='store_true',help='Also sample without reference, using identical DDIM noise')
    a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('Run inference in a CUDA job')
    ckpt=torch.load(str(a.checkpoint),map_location='cpu',weights_only=False)
    if ckpt.get('training_impl')!=TRAINING_IMPL:raise ValueError('Requires independent-reference checkpoint')
    config=ckpt['config'];signature=ckpt['input_signature']
    for field in ['vae_model_path','text_file','val_file']:
        if file_hash(config[field])!=signature[field]:raise ValueError('Checkpoint input mismatch: '+field)
    device=torch.device('cuda');set_seed(config['seed'])
    vae=VAE(ModelConfig(config)).to(device);vae_ckpt=torch.load(config['vae_model_path'],map_location='cpu',weights_only=False);vae.load_state_dict(strip(vae_ckpt['model_state_dict']),strict=True);del vae_ckpt
    model=ReferenceDiT(ModelConfig(config)).to(device);model.load_state_dict(ckpt['model_state_dict'],strict=True);del ckpt
    model.eval().requires_grad_(False);vae.eval().requires_grad_(False)
    dataset=IAMReferenceDataset(config['val_file'],config['text_file'],config['seed'],False)
    multiplier=config['coordinate_multiplier'];cases=[]
    if a.text is not None:
        if not a.reference_key or not a.text.strip() or a.text!=a.text.strip() or '\n' in a.text:raise ValueError('Supply reference-key and nonempty trimmed single-line text')
        if set(a.text)-set(dataset.vocabulary):raise ValueError('New text contains untrained characters')
        if not math.isfinite(a.length_scale) or a.length_scale<=0:raise ValueError('Invalid length scale')
        i=next(i for i,r in enumerate(dataset.records) if r['key']==a.reference_key)
        with h5py.File(config['val_file']) as hf:
            ref=hf[a.reference_key]['point_seq'][:].astype(np.float32)
        row=dataset.records[i]
        n=max(8,round(len(ref)/max(sum(not c.isspace() for c in row['text']),1)*sum(not c.isspace() for c in a.text)*a.length_scale))
        if n>4096:raise ValueError('Estimated output exceeds 4096 points')
        dummy=np.zeros((n,5),np.float32);dummy[:,4]=1
        item={'row':{'key':'new_text','writer_id':row['writer_id'],'text':a.text,'points':n},'reference_row':row,'reference':ref,'target':dummy,'text_ids':np.array([dataset.char_to_id[c] for c in a.text]),'char_points_idx':[]}
        cases=[dataset.collate([item])]
    else:
        count=len(dataset) if a.max_samples=='all' else int(a.max_samples)
        if count<1:raise ValueError('max-samples must be positive')
        cases=(dataset.collate([dataset[i]]) for i in range(min(count,len(dataset))))
    base=Path(config['output_base'])/'validation';base.mkdir(parents=True,exist_ok=True);output=Path(tempfile.mkdtemp(prefix='run_',dir=base));print('Output:',output,flush=True)
    sources=[];sections=[]
    with torch.inference_mode():
        for i,batch in enumerate(cases):
            row=batch['rows'][0];refrow=batch['reference_rows'][0]
            set_seed(config['seed']+i)
            reference,rm=encode_batch(vae,batch['reference'],batch['reference_mask'],device)
            mask=batch['target_mask'].to(device).reshape(1,-1,8).any(-1)
            text=batch['text'].to(device)
            if text.shape[1]>mask.shape[1]:raise ValueError('Target length would truncate text')
            modes=['paired','no_reference'] if a.reference_ablation else ['paired']
            n=row['points'];seed=config['seed']+1000+i
            stem=f'{i:03d}'
            for mode in modes:
                set_seed(seed)
                if mode=='paired':pred=sample_target(model,reference,rm,text,mask,device)
                else:
                    class NoReference(torch.nn.Module):
                        def forward(self,**kwargs):kwargs['drop_cond']=True;return model(**kwargs)
                    pred=sample_target(NoReference(),reference,rm,text,mask,device)
                decoded=vae.decode(pred.permute(0,2,1))
                params=get_mixture_coef(decoded,20)[:7]
                seq=sample_from_params([p[0].cpu() for p in params],max_seq_len=mask.shape[1]*8,greedy=True)[:n]
                seq[:,:2]/=multiplier
                save_sequence(output,stem+'_'+mode,seq)
                if mode=='paired':paired_sequence=seq.copy()
            ref=batch['reference'][0,:refrow['points']].numpy().copy();ref[:,:2]/=multiplier;save_sequence(output,stem+'_reference',ref)
            if a.text is None:
                gt=batch['target'][0,:n].numpy().copy();gt[:,:2]/=multiplier;save_sequence(output,stem+'_gt',gt)
                from val_vae_iam import dtw_distance
                geometry=dtw_distance(gt,paired_sequence)
                sources.append({'whole_line_dtw':geometry,'index':i,'key':row['key'],'writer_id':row['writer_id'],'text':row['text'],'points':n,'char_points_idx':batch['char_points_idx'][0],'gt_npy':stem+'_gt.npy','recon_npy':stem+'_paired.npy','recon_svg':stem+'_paired.svg','reference_key':refrow['key'],'reference_text':refrow['text']})
            title=f'{row["writer_id"]}: reference {refrow["key"]} -> {row["text"]}'
            sections.append('<article><h2>'+html.escape(title)+'</h2><h3>Full reference (different text)</h3><img src="'+stem+'_reference.png">'+('' if a.text else '<h3>GT target</h3><img src="'+stem+'_gt.png">')+'<h3>Generated target only</h3><img src="'+stem+'_paired.png">'+('' if not a.reference_ablation else '<h3>No reference, same noise</h3><img src="'+stem+'_no_reference.png">')+'</article>')
            print(i+1,row['key'],'reference',refrow['key'],flush=True)
    manifest={'generation':'DiT independent full reference; only target latent decoded','reference_mode':'independent','prefix_ratio':0.,'vae_checkpoint':config['vae_model_path'],'dit_checkpoint':str(a.checkpoint),'coordinate_multiplier':multiplier,'geometry_units':'Original normalized coordinates','target_length_policy':'Prefix-free held-out GT target length for benchmark' if a.text is None else 'Estimated from full reference points per non-whitespace character','new_text':a.text,'reference_key':a.reference_key,'sampling_timesteps':20,'cfg_scale':1.,'gmm_sampling':'Original categorical component with greedy component means','samples':sources,'gallery_note':'External style evaluation must disclose/exclude the conditioning reference from gallery; no new style benchmark claimed here.'}
    if sources:
        manifest['summary']={'samples':len(sources),'dtw_mean_normalized':float(np.mean([r['whole_line_dtw']['normalized'] for r in sources]))}
        print(json.dumps(manifest['summary']),flush=True)
    (output/'report.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    if a.text is None:(output/'source_samples.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font-family:system-ui;margin:24px}img{display:block;max-width:100%}article{border-bottom:1px solid #ccc;padding:20px}</style><h1>Independent full-reference DiT</h1>'+''.join(sections))
    dataset.close();print('Results:',output,flush=True)


if __name__=='__main__':main()
