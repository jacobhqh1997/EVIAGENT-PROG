"""Encode observations and missingness in typed tokens."""
import torch
from torch import nn
from .interface import PHASE, PHASES


class TypedPriorEncoder(nn.Module):
    """Phase: 0 unknown, 1 preop, 2 operative day, 3 postop.

    Specimen IDs represent types rather than patient identifiers. Numeric inputs
    use canonical units and predefined physical scales supplied by the caller.
    """
    def __init__(self, field_count, value_count, specimen_count, text_dim=1024, hidden_dim=128, mode='combined', method_count=6):
        super().__init__()
        if mode not in ('structured','semantic','combined'):raise ValueError('Unknown prior encoding mode')
        self.mode=mode
        self.field=nn.Embedding(field_count,hidden_dim)
        self.value=nn.Embedding(value_count,hidden_dim)
        self.state=nn.Embedding(7,hidden_dim)
        self.phase=nn.Embedding(4,hidden_dim)
        self.specimen=nn.Embedding(specimen_count,hidden_dim)
        self.source=nn.Embedding(8,hidden_dim)
        self.method=nn.Embedding(method_count,hidden_dim)
        self.numeric=nn.Linear(1,hidden_dim)
        self.text=nn.Sequential(nn.LayerNorm(text_dim),nn.Linear(text_dim,hidden_dim))
        self.combine=nn.Sequential(nn.Linear(2*hidden_dim,hidden_dim),nn.GELU(),nn.LayerNorm(hidden_dim))
        self.score=nn.Linear(hidden_dim,1)
        if mode=='structured':self.text.requires_grad_(False)
        if mode=='semantic':self.value.requires_grad_(False)

    def forward(self,batch,stage='postpath'):
        if stage not in PHASES:raise ValueError('Unknown prior stage')
        mask=batch['mask'].bool() & (batch['phase']>0)
        mask = mask & (batch['phase'] <= PHASE[PHASES[stage][-1]])
        structured=(self.field(batch['field'])+self.state(batch['state'])
                    +self.phase(batch['phase'])+self.specimen(batch['specimen']))
        if self.mode!='semantic':structured=structured+self.value(batch['value'])
        if 'source' in batch:structured=structured+self.source(batch['source'])
        if 'method' in batch:structured=structured+self.method(batch['method'])
        numeric=batch['numeric'].masked_fill(~batch['numeric_observed'][...,None],0.)
        structured=structured+self.numeric(numeric)*batch['numeric_observed'][...,None]
        text=batch['text'].masked_fill(~batch['text_observed'][...,None],0.)
        semantic=self.text(text)*batch['text_observed'][...,None] if self.mode!='structured' else torch.zeros_like(structured)
        tokens=self.combine(torch.cat([structured,semantic],dim=-1)).masked_fill(~mask[...,None],0.)
        weights=self.score(tokens).squeeze(-1).masked_fill(~mask,-1e4).softmax(-1)*mask
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)
        return {'tokens':tokens,'mask':mask,'pooled':(tokens*weights[...,None]).sum(1),
                'available':mask.any(1),'weights':weights}
