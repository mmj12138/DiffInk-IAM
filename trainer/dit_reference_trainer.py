"""Full-target x0 MSE using an independent complete same-writer reference.

Reuse original diffusion, schedule, gradient clipping and conditional dropout.
No auxiliary OCR/style gradients; the frozen VAE is used only for latent encoding.
"""
import random

import torch
import torch.nn.functional as F

from model.diffusion import Diffusion
from utils.mask import downsample_mask

TRAINING_IMPL='dit_independent_reference_v1'


@torch.no_grad()
def encode_batch(vae,sequence,mask,device):
    # Preserve original padded-batch VAE z encoding and 8x downsampling policy.
    sequence=sequence.to(device);mask=mask.to(device)
    z=vae.encode(sequence.permute(0,2,1))[0].permute(0,2,1)
    valid=downsample_mask(mask,8).bool()
    if z.shape[:2]!=valid.shape:raise ValueError('VAE/mask length mismatch')
    return z,valid


def noisy_target(diffusion,target,t):
    # Original cosine forward process, explicitly B,T,C (no channel-count heuristic).
    alpha=diffusion.alpha_hat[t][:,None,None]
    return alpha.sqrt()*target+(1-alpha).sqrt()*torch.randn_like(target)


def train_one_epoch(model,vae,loader,optimizer,scheduler,device,epoch):
    model.train();vae.eval();diffusion=Diffusion(noise_steps=1000,schedule_type='cosine',device=device)
    total=0.;batches=0
    for i,batch in enumerate(loader):
        target,mask=encode_batch(vae,batch['target'],batch['target_mask'],device)
        reference,refmask=encode_batch(vae,batch['reference'],batch['reference_mask'],device)
        text=batch['text'].to(device)
        t=diffusion.sample_timesteps(len(target),finetune=False).to(device)
        x=noisy_target(diffusion,target,t)
        drop_cond=random.random()<.2;drop_text=random.random()<.1
        if drop_text:drop_cond=True
        prediction=model(x=x,noise=x,text=text,time=t,reference=reference,reference_mask=refmask,mask=mask,drop_text=drop_text,drop_cond=drop_cond)
        loss=F.mse_loss(prediction,target,reduction='none')[mask].mean()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite full-target MSE')
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step();scheduler.step();total+=loss.item();batches+=1
        if i==0 or (i+1)%20==0:print(f'Epoch {epoch+1} step {i+1}/{len(loader)} mse={loss.item():.6f} lr={optimizer.param_groups[0]["lr"]:.8g}',flush=True)
    return {'mse':total/max(batches,1),'batches':batches,'loss_scope':'All valid target latent positions; no reference positions'}


@torch.no_grad()
def validate(model,vae,loader,device):
    model.eval();vae.eval();diffusion=Diffusion(noise_steps=1000,schedule_type='cosine',device=device)
    totals={k:0. for k in ['paired_mse','no_reference_mse','wrong_writer_mse']};count=0
    # Fork in caller preserves train RNG; fixed stochastic latents/noise across epochs.
    for batch_index,batch in enumerate(loader):
        target,mask=encode_batch(vae,batch['target'],batch['target_mask'],device)
        reference,refmask=encode_batch(vae,batch['reference'],batch['reference_mask'],device)
        # Use an actual different writer, never a same-writer cyclic fallback.
        wrong=batch.get('wrong_reference');wrong_mask=batch.get('wrong_reference_mask')
        wrong_z,wrong_valid=(encode_batch(vae,wrong,wrong_mask,device) if wrong is not None else (None,None))
        t=diffusion.sample_timesteps(len(target),finetune=False).to(device);x=noisy_target(diffusion,target,t)
        common=dict(x=x,noise=x,text=batch['text'].to(device),time=t,mask=mask)
        for name,ref,rm,drop in [('paired_mse',reference,refmask,False),('no_reference_mse',reference,refmask,True),('wrong_writer_mse',wrong_z,wrong_valid,False)]:
            if ref is None:continue
            prediction=model(**common,reference=ref,reference_mask=rm,drop_cond=drop)
            totals[name]+=float(F.mse_loss(prediction,target,reduction='none')[mask].sum())
        count+=int(mask.sum())*target.shape[-1]
        if batch_index==0 or (batch_index+1)%50==0:
            print(f'Validation {batch_index+1}/{len(loader)} paired_mse={totals["paired_mse"]/max(count,1):.6f}',flush=True)
    return {**{k:v/max(count,1) for k,v in totals.items()},'latent_elements':count,'scope':'Fixed-noise x0 MSE; reference ablation diagnostic, not writer accuracy or generated OCR'}


@torch.no_grad()
def sample_target(model,reference,refmask,text,target_mask,device,steps=20,cfg_scale=1.):
    """Adapt original DDIM via a bound independent reference; generate every target slot."""
    model.eval()
    class BoundReference(torch.nn.Module):
        def __init__(self):super().__init__()
        def forward(self,**kwargs):return model(**kwargs,reference=reference,reference_mask=refmask)
    diffusion=Diffusion(noise_steps=1000,schedule_type='cosine',device=device)
    empty=torch.zeros((len(reference),target_mask.shape[1],reference.shape[-1]),device=device)
    return diffusion.ddim_sample(BoundReference(),len(reference),empty,text,torch.ones_like(target_mask,dtype=torch.float32),target_mask,sampling_timesteps=steps,eta=0.,cfg_scale=cfg_scale)
