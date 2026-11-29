"""IAM prefix DiT entry using the original trainer, with a frozen VAE and resume support."""
import argparse
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.distributed as dist
import wandb
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from dataset import build_datasets_and_loaders_ddp
from model.dit import DiT
from model.vae import VAE
from trainer.dit_trainer import train_dit_one_epoch, val_dit_one_batch
from utils.optim import dit_build_optimizer_and_scheduler
from utils.utils import ModelConfig, load_config_from_yaml, save_checkpoint, set_seed


def strip_module_prefix(state_dict):
    return {(key[7:] if key.startswith('module.') else key):value for key,value in state_dict.items()}


def input_signature(config):
    digest=hashlib.sha256()
    for field in ('train_file','val_file','text_file','writer_file','vae_model_path'):
        digest.update(field.encode())
        with Path(config[field]).open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def check_iam_data(config):
    writers=json.loads(Path(config['writer_file']).read_text())
    if set(writers['train'])&set(writers['val']):raise ValueError('Train/val writers overlap')
    multiplier=float(config.get('coordinate_multiplier',1.0))
    for split in ('train','val'):
        with h5py.File(config[f'{split}_file']) as hf:
            if not np.isclose(float(hf.attrs.get('coordinate_multiplier',1.0)),multiplier):
                raise ValueError(f'{split}: data/config coordinate multiplier mismatch')
            actual={g['writer_id'].asstr(encoding='utf-8')[()] for g in hf.values()}
            if not actual<=set(writers[split]):raise ValueError(f'{split}: unexpected writer IDs')


def capture_rng():
    return {'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),
            'numpy':np.random.get_state(),'python':random.getstate()}


def restore_rng(state):
    torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda'])
    np.random.set_state(state['numpy']);random.setstate(state['python'])


def save_latest(path,model,optimizer,scheduler,epoch,config,signature,rng_states):
    payload={'epoch':epoch,'completed_epochs':epoch+1,'training_impl':'dit_trainer_prefix_v1',
             'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),
             'scheduler_state_dict':scheduler.state_dict(),'config':config,
             'input_signature':signature,'rng_states':rng_states,'world_size':len(rng_states)}
    temporary=path.with_suffix('.tmp.pt');torch.save(payload,temporary);temporary.replace(path)


def train_dit_iam(config_path='./configs/dit_config.yaml',resume=None,epochs_this_run=None):
    dist.init_process_group(backend='nccl')
    local_rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local_rank)
    device=torch.device(f'cuda:{local_rank}');rank=dist.get_rank();world_size=dist.get_world_size()
    config_dict=load_config_from_yaml(config_path)
    if config_dict.get('reference_mode','prefix')!='prefix':
        raise ValueError('This trainer implements prefix continuation, not independent-reference training')
    iam=config_dict.get('dataset_kind')=='iam'
    if iam:check_iam_data(config_dict)
    train_loader,val_loader,config_dict=build_datasets_and_loaders_ddp(
        config_dict,ddp=True,augment=config_dict.get('augment',True),
        append_val_sentinel=config_dict.get('append_val_sentinel',True))
    if not len(train_loader) or not len(val_loader):raise ValueError('Empty train/val loader')
    set_seed(config_dict.get('seed',42));config=ModelConfig(config_dict)
    vae_path=Path(config_dict['vae_model_path'])
    if not vae_path.is_file():raise FileNotFoundError(f'Missing frozen VAE: {vae_path}')
    vae=VAE(config).to(device)
    vae_checkpoint=torch.load(str(vae_path),map_location='cpu',weights_only=False)
    if iam and not np.isclose(float(vae_checkpoint.get('config',{}).get('coordinate_multiplier',1.0)),
                             float(config_dict.get('coordinate_multiplier',1.0))):
        raise ValueError('Frozen VAE/data coordinate multiplier mismatch')
    vae.load_state_dict(strip_module_prefix(vae_checkpoint['model_state_dict']),strict=True)
    vae.requires_grad_(False);vae.eval();del vae_checkpoint
    dit=DiT(config).to(device)
    if 'warmup_fraction' in config_dict:
        config_dict['warmup_steps']=max(1,int(len(train_loader)*config_dict['num_epochs']*config_dict['warmup_fraction']))
    optimizer,scheduler=dit_build_optimizer_and_scheduler(dit,config_dict,len(train_loader))
    signature=[input_signature(config_dict) if rank==0 else None]
    dist.broadcast_object_list(signature,src=0);signature=signature[0]
    resume=resume or config_dict.get('dit_resume_ckpt');checkpoint=None;start_epoch=0
    if resume:
        checkpoint=torch.load(str(resume),map_location='cpu',weights_only=False)
        if checkpoint.get('training_impl') and checkpoint['training_impl']!='dit_trainer_prefix_v1':
            raise ValueError('Different training implementation')
        if 'input_signature' in checkpoint and (checkpoint['input_signature']!=signature or checkpoint['config']!=config_dict):
            raise ValueError('Resume data/VAE/config mismatch')
        if 'world_size' in checkpoint and checkpoint['world_size']!=world_size:
            raise ValueError('Resume with the same world size to preserve RNG streams and schedule')
        dit.load_state_dict(strip_module_prefix(checkpoint['model_state_dict']),strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict']);scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch=checkpoint.get('completed_epochs',checkpoint.get('epoch',-1)+1)
    dit=DDP(dit,device_ids=[local_rank])
    output=[None]
    if rank==0:
        if resume:output[0]=str(Path(resume).resolve().parent.parent)
        else:
            base=Path(config_dict.get('output_base','outputs'));base.mkdir(parents=True,exist_ok=True)
            output[0]=tempfile.mkdtemp(prefix='run_',dir=base)
    dist.broadcast_object_list(output,src=0);output=Path(output[0])
    if rank==0:
        (output/'ckpt').mkdir(exist_ok=True)
        (output/'config.yaml').write_text(yaml.safe_dump(config_dict,sort_keys=False))
        os.environ.setdefault('WANDB_MODE','offline')
        wandb.init(project='train_dit_new',name=output.name,config=config_dict)
        print(f'Output: {output}',flush=True)
        print(f'Train={len(train_loader.dataset)} Val={len(val_loader.dataset)} Steps/epoch={len(train_loader)}; frozen VAE={vae_path}',flush=True)
    if checkpoint and 'rng_states' in checkpoint:restore_rng(checkpoint['rng_states'][rank])
    del checkpoint
    num_epochs=config_dict.get('num_epochs',100)
    end_epoch=min(num_epochs,start_epoch+epochs_this_run) if epochs_this_run is not None else num_epochs
    for epoch in range(start_epoch,end_epoch):
        train_loader.sampler.set_epoch(epoch)
        if rank==0:print(f'Epoch {epoch+1}/{num_epochs}',flush=True)
        metrics=train_dit_one_epoch(dit,vae,train_loader,optimizer,scheduler,epoch,num_epochs,device,True)
        dist.barrier()
        if rank==0:
            state=capture_rng()
            if epoch==0 or (epoch+1)%config_dict.get('val_every',50)==0 or epoch+1==num_epochs:
                val_dit_one_batch(dit.module,vae,val_loader,device,str(output/f'preview_epoch_{epoch+1:03d}'))
            restore_rng(state)
        dist.barrier()
        rng_states=[None]*world_size
        dist.all_gather_object(rng_states,capture_rng())
        if rank==0:
            record={'epoch':epoch+1,'train':metrics,'lr':optimizer.param_groups[0]['lr']}
            with (output/'history.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
            save_latest(output/'ckpt/latest.pt',dit.module,optimizer,scheduler,epoch,config_dict,signature,rng_states)
            if (epoch+1)%config_dict.get('save_every',100)==0 or epoch+1==num_epochs:
                save_checkpoint(dit.module,optimizer,scheduler,epoch,'dit',str(output/'ckpt'))
        dist.barrier()
    train_loader.dataset.hf.close();val_loader.dataset.hf.close()
    if rank==0:wandb.finish()
    dist.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='./configs/dit_config.yaml')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--epochs-this-run',type=int,help='Limit this submission without changing the training schedule')
    args=parser.parse_args()
    if args.epochs_this_run is not None and args.epochs_this_run<1:parser.error('--epochs-this-run must be positive')
    train_dit_iam(args.config,args.resume,args.epochs_this_run)
