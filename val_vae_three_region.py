"""Independent reconstruction/export entry for three-region VAE checkpoints."""
import argparse
import html
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np
import torch

from model.vae_three_region import ThreeRegionVAE
from check.iam_prefix import prefix_info,trajectory_svg
from val_vae_iam import dtw_distance,coordinate_errors
from train_vae_iam import frozen_encoder_signature


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--sample-keys',nargs='+')
    parser.add_argument('--max-samples',type=int)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--pretrained-reference',type=Path)
    args=parser.parse_args()
    if args.max_samples is not None and args.max_samples<1:parser.error('--max-samples must be positive')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('Submit a CUDA job')
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if ckpt.get('training_impl')!=ThreeRegionVAE.implementation:raise ValueError('Not a three-region checkpoint')
    config=ckpt['config'];model=ThreeRegionVAE(config)
    model.load_state_dict(ckpt['model_state_dict'],strict=True)
    if frozen_encoder_signature(model.base)!=ckpt['frozen_encoder_sha256']:raise ValueError('Encoder signature mismatch')
    model.to(device).eval();data_file=args.input or Path(config['val_file'])
    base=Path(config['val_output_base']);base.mkdir(parents=True,exist_ok=True)
    output=Path(tempfile.mkdtemp(prefix='run_',dir=str(base)));rows=[];sources=[]
    page=['<!doctype html><meta charset="utf-8"><title>Three-region VAE</title><style>body{font-family:system-ui;margin:24px}img{width:100%;max-width:1400px}article{border-bottom:1px solid #aaa;padding:20px 0}</style><h1>Three-region VAE reconstruction</h1><p>Full-line mu reconstruction. Gate selects left/middle/right, then highest conditional GMM weight. No GT routing during inference.</p>']
    with h5py.File(data_file) as hf,torch.inference_mode():
        multiplier=float(hf.attrs.get('coordinate_multiplier',1))
        if not np.isclose(multiplier,config['coordinate_multiplier']):raise ValueError('Data coordinate scale mismatch')
        keys=sorted((k for k in hf if len(hf[k]['line_text'].asstr()[()])>=2),key=lambda k:len(hf[k]['point_seq']),reverse=True)
        if args.sample_keys:
            if not set(args.sample_keys)<=set(keys):raise ValueError('Missing requested keys')
            keys=list(dict.fromkeys(args.sample_keys))
        if args.max_samples:keys=keys[:args.max_samples]
        if not keys:raise ValueError('No eligible samples')
        for index,key in enumerate(keys):
            group=hf[key];seq=np.asarray(group['point_seq'],dtype=np.float32);n=len(seq)
            text=group['line_text'].asstr()[()];writer=group['writer_id'].asstr()[()];ends=group['char_points_idx'][:]
            info=prefix_info(seq,ends,text);padded=((n+7)//8)*8
            data=np.tile(np.array([0,0,0,0,1],np.float32),(padded,1));data[:n]=seq
            predicted=model(torch.from_numpy(data).T[None].to(device));curve,route=model.decode_points(predicted)
            curve=curve[0,:n].cpu().numpy();route=route[0,:n].cpu().numpy();gt=seq.copy()
            curve[:,:2]/=multiplier;gt[:,:2]/=multiplier
            if not np.isfinite(curve).all():raise FloatingPointError(key+': non-finite prediction')
            dtw=dtw_distance(gt,curve)
            for name,points in [('gt',gt),('mu_argmax',curve)]:
                np.save(output/f'{index:03d}_{name}.npy',points)
                bounds=(np.minimum(gt[:,:2].min(0),curve[:,:2].min(0)),np.maximum(gt[:,:2].max(0),curve[:,:2].max(0)))
                svg=trajectory_svg(points,info['prefix_end_exclusive'],info['effective_prefix_end_exclusive'],bounds=bounds)
                (output/f'{index:03d}_{name}.svg').write_text(svg)
            np.save(output/f'{index:03d}_route.npy',route)
            row={**info,'index':index,'key':key,'writer_id':writer,'char_points_idx':ends.tolist(),
                 'metrics':{'mu_argmax':{'dtw':dtw}},'coordinate_errors':coordinate_errors(gt,curve,ends),
                 'route_point_counts_left_middle_right':np.bincount(route,minlength=3).tolist()}
            rows.append(row)
            sources.append({'index':index,'key':key,'writer_id':writer,'text':text,'points':n,
                            'char_points_idx':ends.tolist(),'gt_npy':f'{index:03d}_gt.npy',
                            'recon_npy':f'{index:03d}_mu_argmax.npy','recon_svg':f'{index:03d}_mu_argmax.svg',
                            'whole_line_dtw':dtw})
            page.append('<article><h2>'+html.escape(key)+f' DTW={dtw["normalized"]:.4f}</h2><p>'+html.escape(text)+'</p><h3>GT</h3><img src="'+f'{index:03d}_gt.svg"><h3>Three-region reconstruction</h3><img src="{index:03d}_mu_argmax.svg"></article>')
            print(f'{index+1}/{len(keys)} {key} DTW={dtw["normalized"]:.5f}',flush=True)
    summary={'samples':len(rows),'dtw_mean_normalized':float(np.mean([r['metrics']['mu_argmax']['dtw']['normalized'] for r in rows]))}
    metadata={'checkpoint':str(args.checkpoint),'input':str(data_file),'decode':'posterior mean mu; highest gate probability then highest conditional component weight',
              'region_centers_original':config['region_centers_original'],'geometry_units':'Original normalized XY; fixed input multiplier inverted',
              'frozen_encoder_sha256':ckpt['frozen_encoder_sha256'],'dtw':'Exact Euclidean total cost / matched path length, same implementation as baseline'}
    (output/'report.json').write_text(json.dumps({'summary':summary,'evaluation':metadata,'samples':rows},ensure_ascii=False,indent=2))
    (output/'source_samples.json').write_text(json.dumps({'generation':'VAE three-region GMM mu reconstruction','prefix_ratio':.3,
        'geometry_units':metadata['geometry_units'],'vae_checkpoint':str(args.checkpoint),'samples':sources},ensure_ascii=False,indent=2))
    (output/'index.html').write_text('\n'.join(page));print(json.dumps(summary,indent=2),flush=True);print('Results: '+str(output),flush=True)
    if args.pretrained_reference:
        del model,ckpt
        if device.type=='cuda':torch.cuda.empty_cache()
        from check.pretrained_metrics import main as evaluate
        evaluate(['--input',str(output),'--reference-input',str(args.pretrained_reference),'--device',args.device])


if __name__=='__main__':main()
