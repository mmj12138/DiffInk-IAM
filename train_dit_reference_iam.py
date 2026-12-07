"""Isolated IAM independent-reference DiT training; original prefix code unchanged."""
import argparse
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler

from dataset.iam_reference_dataset import IAMReferenceDataset
from model.dit_reference import ReferenceDiT
from model.vae import VAE
from trainer.dit_reference_trainer import TRAINING_IMPL,train_one_epoch,validate
from utils.optim import dit_build_optimizer_and_scheduler
from utils.utils import ModelConfig,set_seed


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def strip(state):return {(k[7:] if k.startswith('module.') else k):v for k,v in state.items()}


def capture_rng():
    return {'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'numpy':np.random.get_state(),'python':random.getstate()}


def restore_rng(state):
    torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda']);np.random.set_state(state['numpy']);random.setstate(state['python'])


def save(path,model,optimizer,scheduler,completed,best,config,signature,rngs):
    payload={'training_impl':TRAINING_IMPL,'completed_epochs':completed,'best_paired_mse':best,'config':config,'input_signature':signature,'rng_states':rngs,'world_size':len(rngs),'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),'scheduler_state_dict':scheduler.state_dict()}
    tmp=path.with_suffix('.tmp.pt');torch.save(payload,tmp);tmp.replace(path)


def train(config_path,resume=None,epochs_this_run=None):
    dist.init_process_group(backend='nccl')
    rank=dist.get_rank();world=dist.get_world_size();local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local);device=torch.device(f'cuda:{local}')
    config=yaml.safe_load(Path(config_path).read_text())
    if config['reference_mode']!='independent':raise ValueError('Requires independent-reference config')
    if config.get('append_val_sentinel',False) or config.get('augment',False):raise ValueError('This baseline uses no extra sentinel or augmentation')
    set_seed(config['seed'])
    training=IAMReferenceDataset(config['train_file'],config['text_file'],config['seed'],True)
    validation=IAMReferenceDataset(config['val_file'],config['text_file'],config['seed'],False)
    train_writers={r['writer_id'] for r in training.records};val_writers={r['writer_id'] for r in validation.records}
    if train_writers&val_writers:raise ValueError('Train/val writer overlap')
    split=json.loads(Path(config['writer_file']).read_text())
    if not train_writers<=set(split['train']) or not val_writers<=set(split['val']):raise ValueError('Unexpected writers')
    for ds in [training,validation]:
        if not np.isclose(ds.coordinate_multiplier,config['coordinate_multiplier']):raise ValueError('Data scale mismatch')
    config['num_text_embedding']=len(training.vocabulary)+1;config['num_writer']=len(split['train'])
    sampler=DistributedSampler(training,seed=config['seed'])
    loader=DataLoader(training,batch_size=config['train_batch_size'],sampler=sampler,num_workers=config.get('num_workers',0),collate_fn=training.collate)
    val_loader=DataLoader(validation,batch_size=config['val_batch_size'],shuffle=False,num_workers=0,collate_fn=validation.collate)
    vae_ckpt=torch.load(config['vae_model_path'],map_location='cpu',weights_only=False)
    if not np.isclose(vae_ckpt['config'].get('coordinate_multiplier',1.),config['coordinate_multiplier']):raise ValueError('VAE scale mismatch')
    vae=VAE(ModelConfig(config)).to(device);vae.load_state_dict(strip(vae_ckpt['model_state_dict']),strict=True);vae.eval().requires_grad_(False);del vae_ckpt
    model=ReferenceDiT(ModelConfig(config)).to(device)
    initialization=config.get('initialize_from')
    if initialization and not resume:
        source=torch.load(initialization,map_location='cpu',weights_only=False)
        missing,extra=model.load_state_dict(strip(source['model_state_dict']),strict=False)
        allowed=lambda k:k.startswith('reference_')
        if extra or any(not allowed(k) for k in missing):raise ValueError('Incompatible backbone initializer')
        del source
    signature={field:file_hash(config[field]) for field in ['train_file','val_file','text_file','writer_file','vae_model_path']}
    if initialization:signature['initialize_from']=file_hash(initialization)
    config['warmup_steps']=max(1,int(len(loader)*config['num_epochs']*config['warmup_fraction']))
    optimizer,scheduler=dit_build_optimizer_and_scheduler(model,config,len(loader))
    start=0;best=float('inf');checkpoint=None
    if resume:
        checkpoint=torch.load(str(resume),map_location='cpu',weights_only=False)
        if checkpoint.get('training_impl')!=TRAINING_IMPL or checkpoint['config']!=config or checkpoint['input_signature']!=signature or checkpoint['world_size']!=world:raise ValueError('Resume implementation/data/VAE/config/world-size mismatch')
        model.load_state_dict(checkpoint['model_state_dict'],strict=True);optimizer.load_state_dict(checkpoint['optimizer_state_dict']);scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start=checkpoint['completed_epochs'];best=checkpoint['best_paired_mse']
    model=DDP(model,device_ids=[local])
    directory=[None]
    if rank==0:
        if resume:directory[0]=str(Path(resume).resolve().parent.parent)
        else:
            base=Path(config['output_base']);base.mkdir(parents=True,exist_ok=True);directory[0]=tempfile.mkdtemp(prefix='run_',dir=base)
    dist.broadcast_object_list(directory,src=0);output=Path(directory[0])
    if rank==0:
        (output/'ckpt').mkdir(exist_ok=True);(output/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
        pairs=[{'target_key':r['key'],'reference_key':validation.records[validation.reference_index(i)]['key'],'writer_id':r['writer_id']} for i,r in enumerate(validation.records)]
        (output/'validation_pairs.json').write_text(json.dumps(pairs,indent=2))
        print('Output:',output,flush=True);print(f'Train={len(training)} Val={len(validation)} steps={len(loader)} initialization={initialization or "scratch"}',flush=True)
    if checkpoint:restore_rng(checkpoint['rng_states'][rank])
    del checkpoint
    end=config['num_epochs'] if epochs_this_run is None else min(config['num_epochs'],start+epochs_this_run)
    for epoch in range(start,end):
        sampler.set_epoch(epoch);training.set_epoch(epoch)
        if rank==0:print(f'Epoch {epoch+1}/{config["num_epochs"]}',flush=True)
        metrics=train_one_epoch(model,vae,loader,optimizer,scheduler,device,epoch)
        values=torch.tensor([metrics['mse']],device=device);dist.all_reduce(values);metrics['mse']=float(values[0]/world)
        dist.barrier();validation_metrics=None;improved=False
        if rank==0:
            if epoch==0 or (epoch+1)%config['val_every']==0 or epoch+1==config['num_epochs']:
                state=capture_rng();set_seed(config['seed']+10000)
                validation_metrics=validate(model.module,vae,val_loader,device)
                restore_rng(state);score=validation_metrics['paired_mse'];improved=score<best
                if improved:best=score
        dist.barrier()
        rngs=[None]*world;dist.all_gather_object(rngs,capture_rng())
        if rank==0:
            record={'epoch':epoch+1,'train':metrics,'val':validation_metrics,'reference_gate':float(model.module.reference_gate.detach()),'lr':optimizer.param_groups[0]['lr']}
            with (output/'history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
            save(output/'ckpt/latest.pt',model.module,optimizer,scheduler,epoch+1,best,config,signature,rngs)
            if improved:save(output/'ckpt/best.pt',model.module,optimizer,scheduler,epoch+1,best,config,signature,rngs)
            if (epoch+1)%config['save_every']==0:save(output/'ckpt'/f'dit_epoch_{epoch+1}.pt',model.module,optimizer,scheduler,epoch+1,best,config,signature,rngs)
        dist.barrier()
    training.close();validation.close();dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='configs/dit_iam_reference.yaml');p.add_argument('--resume',type=Path);p.add_argument('--epochs-this-run',type=int)
    a=p.parse_args()
    if a.epochs_this_run is not None and a.epochs_this_run<1:p.error('epochs-this-run must be positive')
    train(a.config,a.resume,a.epochs_this_run)
