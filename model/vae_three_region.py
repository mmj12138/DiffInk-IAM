"""Standalone left/center/right local-coordinate GMM decoder experiment."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from model.vae import VAE
from utils.utils import ModelConfig


class ThreeRegionVAE(nn.Module):
    implementation = 'three_region_local_gmm_v1'

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.base = VAE(ModelConfig(config))
        self.mixtures = config.get('region_mixtures',20)
        centers = torch.tensor(config['region_centers_original'],dtype=torch.float32)
        if centers.shape != (3,) or not torch.isfinite(centers).all() or not torch.all(centers[1:]>centers[:-1]):
            raise ValueError('Expected three strictly increasing region centers')
        self.register_buffer('centers',centers*config['coordinate_multiplier'])
        hidden = config['trans_hidden_dim']
        self.gate = nn.Linear(hidden,3)
        self.experts = nn.ModuleList(nn.Linear(hidden,6*self.mixtures) for _ in range(3))
        self.pen_head = nn.Linear(hidden,3)
        for head in self.experts:
            nn.init.normal_(head.weight,std=.01)
            nn.init.zeros_(head.bias)
        self.base.requires_grad_(False)
        self.base.decoder.requires_grad_(True)
        self.base.transformer_decoder.requires_grad_(True)
        # Old global GMM is not used. Only its pen head is copied at initialization.
        self.base.transformer_decoder.fc.requires_grad_(False)

    def initialize_baseline(self, checkpoint):
        if not math.isclose(checkpoint.get('config',{}).get('coordinate_multiplier',1),
                            self.config['coordinate_multiplier']):
            raise ValueError('Baseline coordinate scale mismatch')
        weights = {(k[7:] if k.startswith('module.') else k):v
                   for k,v in checkpoint['model_state_dict'].items()}
        self.base.load_state_dict(weights,strict=True)
        with torch.no_grad():
            self.pen_head.weight.copy_(self.base.transformer_decoder.fc.weight[:3])
            self.pen_head.bias.copy_(self.base.transformer_decoder.fc.bias[:3])

    def forward(self, x):
        # Exactly the baseline posterior mean; no encoder training or z sampling.
        with torch.no_grad():
            mu = self.base.conv_mu(self.base.encoder(x))
        features = self.base.decoder(mu).transpose(1,2)
        decoder = self.base.transformer_decoder
        features = decoder.transformer(decoder.input_proj(features))
        raw = torch.stack([head(features).transpose(1,2) for head in self.experts],1)
        logits,mx,my,sx,sy,rho = raw.split(self.mixtures,dim=2)
        return {'gate_logits':self.gate(features).transpose(1,2),
                'mixture_logits':logits,'mx_local':mx,'my':my,
                'sx':F.softplus(sx)+1e-3,'sy':F.softplus(sy)+1e-3,
                'rho':torch.tanh(rho).clamp(-.9999,.9999),
                'pen_logits':self.pen_head(features).transpose(1,2)}

    def component_means(self, output):
        return output['mx_local']+self.centers[None,:,None,None],output['my']

    def expert_means(self, output):
        mx,my = self.component_means(output)
        indices = output['mixture_logits'].argmax(2,keepdim=True)
        return torch.cat((mx.gather(2,indices),my.gather(2,indices)),2)  # B,E,XY,T

    def decode_points(self, output):
        # Hierarchical MAP: highest gate probability, then highest conditional pi.
        # Compare probabilities, never Gaussian density peak heights.
        means = self.expert_means(output)
        route = output['gate_logits'].argmax(1)
        xy = means.gather(1,route[:,None,None,:].expand(-1,1,2,-1)).squeeze(1)
        pen = F.one_hot(output['pen_logits'].argmax(1),3).transpose(1,2)
        return torch.cat((xy,pen),1).transpose(1,2),route

    def loss(self, output, target, mask):
        valid = mask.to(target.dtype)
        count = valid.sum().clamp_min(1)
        x,y = target[:,0:1],target[:,1:2]
        sigma = self.config['region_supervision_sigma_original']*self.config['coordinate_multiplier']
        if sigma<=0:raise ValueError('Region supervision sigma must be positive')
        soft_regions = (-(x-self.centers[None,:,None]).square()/(2*sigma*sigma)).softmax(1)
        local_x = x[:,None]-self.centers[None,:,None,None]
        dx=(local_x-output['mx_local'])/output['sx']
        dy=(y[:,None]-output['my'])/output['sy']
        corr=output['rho'];one_minus=(1-corr.square()).clamp_min(1e-8)
        logpdf=-(dx.square()+dy.square()-2*corr*dx*dy)/(2*one_minus)
        logpdf=logpdf-math.log(2*math.pi)-output['sx'].log()-output['sy'].log()-.5*one_minus.log()
        expert_logprob=torch.logsumexp(output['mixture_logits'].log_softmax(2)+logpdf,2)
        nll=(-(soft_regions*expert_logprob).sum(1)*valid).sum()/count
        routing=(-(soft_regions*output['gate_logits'].log_softmax(1)).sum(1)*valid).sum()/count
        pen=(F.cross_entropy(output['pen_logits'],target[:,2:].argmax(1),reduction='none')*valid).sum()/count
        means=self.expert_means(output)
        errors=F.smooth_l1_loss(means,target[:,:2][:,None].expand_as(means),
                               reduction='none',beta=self.config['xy_beta']).mean(2)
        local_xy=((errors*soft_regions).sum(1)*valid).sum()/count
        points,route=self.decode_points(output)
        hard_errors=F.smooth_l1_loss(points[:,:,:2].transpose(1,2),target[:,:2],
                                    reduction='none',beta=self.config['xy_beta']).mean(1)
        xy_mean=(hard_errors*valid).sum()/count
        # Supervise displacement, not zero curvature: retain legitimate turns,
        # and never connect across GT pen-up/character boundaries.
        connected=mask[:,1:]&mask[:,:-1]&(target[:,2,:-1]>.5)
        delta_error=F.smooth_l1_loss(points[:,1:,:2]-points[:,:-1,:2],
                                   (target[:,:2,1:]-target[:,:2,:-1]).transpose(1,2),
                                   reduction='none',beta=self.config['xy_beta']).mean(2)
        continuity=(delta_error*connected).sum()/connected.sum().clamp_min(1)
        switches=((route[:,1:]!=route[:,:-1])&connected).sum()/connected.sum().clamp_min(1)
        gate_accuracy=((route==soft_regions.argmax(1))*valid).sum()/count
        total=(self.config['gmm_weight']*nll+self.config['gate_weight']*routing+
               self.config['pen_weight']*pen+self.config['xy_weight']*local_xy+
               self.config['continuity_weight']*continuity)
        return {'total':total,'gmm':nll,'gate':routing,'pen':pen,'local_xy':local_xy,
                'xy_mean':xy_mean,'continuity':continuity,'gate_region_accuracy':gate_accuracy,
                'connected_route_switch_fraction':switches}
