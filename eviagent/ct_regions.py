"""Pool three aligned CT regions over a spatial encoder feature grid."""
import torch
from torch import nn
from torch.nn import functional as F


def three_region_tokens(pack):
    """Read the tumor, peritumoral rim, and background tokens in that order.
    """
    tokens, mask = pack['tokens'], pack['mask'].bool()
    if tokens.ndim != 3 or mask.shape != tokens.shape[:2]:
        raise ValueError('CT tokens and mask must be [B,N,C] and [B,N]')
    types = pack.get('token_types')
    if types is None:
        if not mask.any():
            return dict(tokens=tokens.new_zeros(tokens.shape[0], 3, tokens.shape[-1]),
                        mask=mask.new_zeros(tokens.shape[0], 3),
                        token_types=torch.tensor([1, 2, 3], device=tokens.device)[None].expand(tokens.shape[0], -1))
        if tokens.shape[1] != 3:
            raise ValueError('CT inputs need three region slots')
        types = torch.tensor([1, 2, 3], device=tokens.device)[None].expand(tokens.shape[0], -1)
    if types.shape != mask.shape:
        raise ValueError('CT region types must match the token mask')
    indices = []
    for region in (1, 2, 3):
        matches = types == region
        if not (matches.sum(1) == 1).all():
            raise ValueError('CT cache requires one slot each for tumor, peritumor, and background')
        indices.append(matches.long().argmax(1))
    index = torch.stack(indices, 1)
    return dict(tokens=tokens.gather(1, index[..., None].expand(-1, -1, tokens.shape[-1])),
                mask=mask.gather(1, index), token_types=types.gather(1, index))


class CTMaskPooling(nn.Module):
    """Pool three variable-volume regions into [B,3,C], without global blocks."""
    def forward(self,features,tumor=None,peritumor=None,valid=None):
        if features.ndim!=5:
            raise ValueError('Expected CT-FM spatial features [B,C,D,H,W]')
        n,c=features.shape[:2]
        if tumor is None:
            raise ValueError('Three-region CT pooling requires a tumor mask and aligned context masks')
        for region in (tumor,peritumor,valid):
            if region is None or region.ndim!=5 or region.shape[:2]!=(n,1) or region.shape!=tumor.shape:
                raise ValueError('Tumor, peritumor, and valid masks must be aligned [B,1,D,H,W]')
            if not torch.isfinite(region).all() or (region<0).any() or (region>1).any():
                raise ValueError('Region masks must be finite fractions in [0,1]')
        tokens=features.new_zeros(n,3,c);masks=torch.zeros(n,3,dtype=torch.bool,device=features.device)
        remaining=(valid-tumor-peritumor).clamp_min(0)
        for i,region in enumerate((tumor,peritumor,remaining)):
            # Average each feature channel by the fractional occupancy of the region.
            occupancy=F.adaptive_avg_pool3d(region.to(features),features.shape[2:])
            mass=occupancy.sum((2,3,4))
            tokens[:,i]=(features*occupancy).sum((2,3,4))/mass.clamp_min(1e-8)
            masks[:,i]=mass[:,0]>0
        types=torch.tensor([1,2,3],device=features.device)[None].expand(n,-1)
        return {'tokens':tokens,'mask':masks,'token_types':types}
