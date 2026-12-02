"""Independent training loop for the three-region GMM experiment."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
import yaml

from model.vae_three_region import ThreeRegionVAE
from train_vae_iam import load_data, frozen_encoder_signature
from utils.utils import set_seed


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def epoch(model,loader,device,optimizer=None,scheduler=None):
    model.train(optimizer is not None)
    model.base.encoder.eval()
    model.base.conv_mu.eval()
    model.base.conv_logvar.eval()
    totals={};samples=0
    routes=torch.zeros(3,dtype=torch.long)
    with torch.set_grad_enabled(optimizer is not None):
        for step,(data,mask,*_) in enumerate(loader,1):
            data=data.to(device).transpose(1,2);mask=mask.to(device)
            output=model(data);metrics=model.loss(output,data,mask)
            if not all(torch.isfinite(v) for v in metrics.values()):
                raise FloatingPointError('Non-finite three-region loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True);metrics['total'].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
                optimizer.step();scheduler.step()
                if step==1 or step%20==0:
                    print(f'  step {step}/{len(loader)} loss={metrics["total"].item():.5f} xy={metrics["xy_mean"].item():.5f}',flush=True)
            route=output['gate_logits'].argmax(1)
            routes+=torch.bincount(route[mask].detach().cpu(),minlength=3)
            n=data.size(0);samples+=n
            for key,value in metrics.items():totals[key]=totals.get(key,0.)+float(value.detach())*n
    if not samples:raise ValueError('Empty dataset')
    return {**{k:v/samples for k,v in totals.items()},'samples':samples,
            'route_point_counts_left_middle_right':routes.tolist()}


def save(path,payload):
    temporary=path.with_suffix('.tmp');torch.save(payload,temporary);temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/vae_iam_three_region.yaml'))
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--check-data',action='store_true')
    args=parser.parse_args();config=yaml.safe_load(args.config.read_text())
    train,val,config=load_data(config)
    if args.check_data:
        print('train',len(train.dataset),'val',len(val.dataset),'centers_original',config['region_centers_original'])
        train.dataset.hf.close();val.dataset.hf.close();return
    if not torch.cuda.is_available():raise RuntimeError('Submit a CUDA GPU job')
    torch.cuda.set_device(0);device=torch.device('cuda:0');set_seed(config['seed'])
    signature={field:file_hash(config[field]) for field in
               ('train_file','val_file','text_file','writer_file','initialize_from')}
    model=ThreeRegionVAE(config).to(device)
    baseline=torch.load(config['initialize_from'],map_location='cpu',weights_only=False)
    model.initialize_baseline(baseline);del baseline
    frozen=frozen_encoder_signature(model.base)
    backbone=[p for n,p in model.named_parameters() if n.startswith('base.') and p.requires_grad]
    heads=[p for n,p in model.named_parameters() if not n.startswith('base.') and p.requires_grad]
    optimizer=torch.optim.AdamW([{'params':backbone,'lr':config['backbone_lr']},
                                 {'params':heads,'lr':config['head_lr']}],
                                betas=(.9,.99),weight_decay=config['weight_decay'])
    steps=len(train)*config['num_epochs'];warmup=max(1,int(steps*.05))
    def schedule(step):
        if step<warmup:return step/warmup
        progress=(step-warmup)/max(1,steps-warmup)
        return .1+.9*.5*(1+math.cos(math.pi*min(progress,1)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    start=0;best=float('inf');stale=0
    if args.resume:
        ckpt=torch.load(args.resume,map_location='cpu',weights_only=False)
        if ckpt.get('training_impl')!=model.implementation or ckpt['config']!=config or ckpt['input_signature']!=signature:
            raise ValueError('Resume experiment/config/data mismatch')
        model.load_state_dict(ckpt['model_state_dict'],strict=True)
        if frozen_encoder_signature(model.base)!=frozen:raise ValueError('Frozen encoder mismatch')
        optimizer.load_state_dict(ckpt['optimizer_state_dict']);scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start=ckpt['epoch'];best=ckpt['best_score'];stale=ckpt['stale_epochs']
        torch.set_rng_state(ckpt['torch_rng']);torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
        np.random.set_state(ckpt['numpy_rng']);random.setstate(ckpt['python_rng'])
        output=args.resume.resolve().parent.parent
    else:
        base=Path(config['output_base']);base.mkdir(parents=True,exist_ok=True)
        output=Path(tempfile.mkdtemp(prefix='run_',dir=str(base)))
    (output/'ckpt').mkdir(exist_ok=True);(output/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    print('Output: '+str(output),flush=True)
    try:
        for i in range(start,config['num_epochs']):
            print(f'Epoch {i+1}/{config["num_epochs"]}',flush=True)
            training=epoch(model,train,device,optimizer,scheduler);validation=epoch(model,val,device)
            if frozen_encoder_signature(model.base)!=frozen:raise RuntimeError('Encoder unexpectedly changed')
            improved=validation['xy_mean']<best;best=min(best,validation['xy_mean']);stale=0 if improved else stale+1
            record={'epoch':i+1,'train':training,'val':validation,'lr':[g['lr'] for g in optimizer.param_groups]}
            print(json.dumps(record),flush=True)
            with (output/'history.jsonl').open('a') as handle:handle.write(json.dumps(record)+'\n')
            payload={'training_impl':model.implementation,'config':config,'input_signature':signature,
                     'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),
                     'scheduler_state_dict':scheduler.state_dict(),'epoch':i+1,'best_score':best,
                     'stale_epochs':stale,'frozen_encoder_sha256':frozen,'torch_rng':torch.get_rng_state(),
                     'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()}
            save(output/'ckpt/latest.pt',payload)
            if improved:save(output/'ckpt/best.pt',payload)
            if stale>=config['patience']:print('Early stopping',flush=True);break
    finally:
        train.dataset.hf.close();val.dataset.hf.close()
