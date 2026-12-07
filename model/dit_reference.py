"""Independent complete reference condition, leaving the original prefix DiT intact.

Same backbone/parameter names. One extra gated cross-attention before DiT blocks.
Reference has a separate sequence length/mask and never occupies target positions.
"""
import copy

import torch
from torch import nn

from model.dit import DiT,TextEmbedding
from model.modules import ConvNeXtV2Block


class ReferenceTextEmbedding(TextEmbedding):
    """Same text embedding as baseline, without hardcoded CUDA allocation in init."""
    def __init__(self,config):
        super().__init__(config.num_text_embedding,config.text_dim,config.text_mask_padding,conv_layers=0)
        if config.conv_layers>0:
            self.extra_modeling=True;self.precompute_max_pos=2000
            # Same default frequency formula as baseline, then moved by model.to(device).
            freq=1./(10000.**(torch.arange(0,config.text_dim,2)[:config.text_dim//2].float()/config.text_dim))
            angles=torch.outer(torch.arange(self.precompute_max_pos),freq).float()
            self.register_buffer('freqs_cis',torch.cat((torch.cos(angles),torch.sin(angles)),dim=-1),persistent=False)
            self.text_blocks=nn.Sequential(*[ConvNeXtV2Block(config.text_dim,config.text_dim*2) for _ in range(config.conv_layers)])


class ReferenceDiT(DiT):
    def __init__(self,config):
        temporary=copy.copy(config);temporary.conv_layers=0
        super().__init__(temporary)
        self.text_embed=ReferenceTextEmbedding(config)
        self.reference_proj=nn.Linear(config.latent_dim,config.dim)
        self.reference_norm=nn.LayerNorm(config.dim)
        self.reference_query_norm=nn.LayerNorm(config.dim)
        self.reference_attention=nn.MultiheadAttention(config.dim,config.heads,dropout=0.,batch_first=True)
        self.reference_gate=nn.Parameter(torch.zeros(()))

    def forward(self,x,noise,text,time,reference,reference_mask,mask=None,drop_text=False,drop_cond=False):
        batch,seq_len=x.shape[:2]
        if text.shape[1]>seq_len:raise ValueError('Target latent would truncate text tokens')
        if mask is None:mask=torch.ones(x.shape[:2],device=x.device,dtype=torch.bool)
        if reference_mask.shape!=reference.shape[:2] or not reference_mask.bool().any(1).all():raise ValueError('Invalid reference mask')
        if time.ndim==0:time=time.repeat(batch)
        t=self.time_embed(time)
        text_embed=self.text_embed(text,seq_len,drop_text=drop_text)
        # All target positions are noised. Reference conditioning is a separate branch.
        x=self.input_embed(x,noise,text_embed,drop_cond=False)
        ref=self.reference_norm(self.reference_proj(reference))
        context,_=self.reference_attention(self.reference_query_norm(x),ref,ref,key_padding_mask=~reference_mask.bool(),need_weights=False)
        # Keep branch in graph even when dropped, for ordinary DDP unused-param behavior.
        x=x+(0. if drop_cond else 1.)*torch.tanh(self.reference_gate)*context
        rope=self.rotary_embed.forward_from_seq_len(seq_len)
        residual=x if self.long_skip_connection is not None else None
        for block in self.transformer_blocks:x=block(x,t,mask=mask.bool(),rope=rope)
        if residual is not None:x=self.long_skip_connection(torch.cat((x,residual),dim=-1))
        return self.proj_out(self.norm_out(x,t))
