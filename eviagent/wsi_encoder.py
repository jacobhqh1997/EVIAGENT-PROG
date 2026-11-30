"""Encode spatially grouped whole-slide image patches."""
import torch
from torch import nn
from torch.nn import functional as F


class SpatialWSIEncoder(nn.Module):
    def __init__(self,dim,region_batch_size=16):
        super().__init__()
        self.region_batch_size=region_batch_size
        self.patch=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,dim),nn.GELU())
        self.local=nn.Conv2d(dim+9,dim,3,padding=1)
        self.wide=nn.Conv2d(dim,dim,3,padding=2,dilation=2)
        self.position=nn.Linear(2,dim)
        self.norm=nn.LayerNorm(dim)
        self.regional=nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,4,dim*2,dropout=0.1,batch_first=True,norm_first=True),1,enable_nested_tensor=False)
    def forward(self,data,patch_weights=None):
        features=self.patch(data['features'].float())
        if patch_weights is not None:
            if patch_weights.shape != (len(features),) or not torch.isfinite(patch_weights).all() or (patch_weights <= 0).any():
                raise ValueError('Spatial weights must be finite, positive, and aligned to every UNI patch')
            features=features*patch_weights[:,None]
        size=data['window'];r=len(data['region_xy']);d=features.shape[-1]
        local=data['local_xy'];row=data['region_ids'];x,y=local.T
        values=torch.cat((features,data['tissue_probs'].to(features.dtype),features.new_ones(len(features),1)),dim=1)
        pooled=[]
        for start in range(0,r,self.region_batch_size):
            selected=(row>=start)&(row<start+self.region_batch_size)
            coordinates=torch.stack((row[selected]-start,y[selected],x[selected]),1)
            count=min(self.region_batch_size,r-start)
            def encode_region(v,coordinates=coordinates,count=count):
                grid=v.new_zeros(count,size,size,d+9)
                grid[coordinates[:,0],coordinates[:,1],coordinates[:,2]]=v
                mask=grid[...,-1:].permute(0,3,1,2)
                h=F.gelu(self.local(grid.permute(0,3,1,2)))*mask
                h=F.gelu(self.wide(h))*mask
                return h.sum((2,3))/mask.sum((2,3)).clamp_min(1)
            if self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                pooled.append(checkpoint(encode_region,values[selected],use_reentrant=False))
            else:
                pooled.append(encode_region(values[selected]))
        pooled=torch.cat(pooled,0)
        height,width=data['grid_shape']
        pos=data['region_xy']*size/features.new_tensor([max(width,1),max(height,1)])
        return self.regional(self.norm(pooled+self.position(pos))[None])
