"""Calibrate, interact, and fuse four observed inputs with evidence guidance."""
import torch
from torch import nn
from .interface import MODALITIES, PAIRS, STAGE_INDEX, WSI_STAGES
from .prior_encoder import TypedPriorEncoder


def pool(x, mask):
    return (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


class ContractFusion(nn.Module):
    def __init__(self, schema, ct_dim=512, wsi_dim=64, hidden_dim=64, intervals=4, use_ct_region_types=False, dropout=0.25):
        super().__init__()
        d = hidden_dim
        self.drop = nn.Dropout(dropout)
        self.project = nn.ModuleDict({m: nn.Sequential(nn.LayerNorm(n), nn.Linear(n, d), nn.Dropout(dropout))
            for m, n in [('ct', ct_dim), ('wsi', wsi_dim), ('text', schema['text_dim'])]})
        self.tab = TypedPriorEncoder(len(schema['fields']), len(schema['values']), len(schema['specimens']),
                                     schema['text_dim'], d, mode='structured', method_count=len(schema['methods']))
        self.prior = nn.ModuleDict({k: nn.Sequential(nn.LayerNorm(schema['text_dim']), nn.Linear(schema['text_dim'], d), nn.Dropout(dropout))
                                   for k in ('intra', 'inter', 'gen')})
        self.intra = nn.ModuleDict({m: nn.MultiheadAttention(d, 4, dropout=dropout, batch_first=True) for m in MODALITIES})
        self.intra_gate = nn.Parameter(torch.full((4,), .01))
        self.inter = nn.ModuleDict({'__'.join(p): nn.MultiheadAttention(d, 4, dropout=dropout, batch_first=True) for p in PAIRS})
        self.inter_gate = nn.Parameter(torch.full((len(PAIRS),), .01))
        self.relation_gate = nn.Parameter(torch.full((len(PAIRS),), .01))
        # Quality input: source presence, stage eligibility, active input, Intra availability.
        self.weight = nn.Sequential(nn.Linear(2*d+4, d), nn.GELU(), nn.Linear(d, 1))
        self.fusion_gate = nn.Parameter(torch.zeros(()))
        self.fuse = nn.Sequential(nn.Linear(4*d, d), nn.GELU(), nn.LayerNorm(d), nn.Dropout(dropout))
        self.stage = nn.Embedding(3, d)
        self.head = nn.Linear(d, intervals)
        # IDs 1/2/3 are tumor/rim/background; ID 0 is reserved for old checkpoints.
        self.ct_region_type=nn.Embedding(4,d) if use_ct_region_types else None
        if self.ct_region_type is not None:nn.init.zeros_(self.ct_region_type.weight)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        key = prefix + 'stage.weight'
        old = state_dict.get(key)
        if old is not None and old.shape == self.stage.weight[:2].shape:
            state_dict[key] = torch.cat((old, old[:1]), dim=0)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def calibrate_modality(self, modality, tokens, mask, prior, batch):
        calibrated=[]
        i=MODALITIES.index(modality)
        for b in range(len(tokens)):
            current=tokens[b:b+1]; pm=prior['mask'][b]
            if mask[b].any() and pm.any():
                context=self.prior['intra'](prior['tokens'][b:b+1,pm])
                update=self.intra[modality](current,context,context,need_weights=False)[0]
                current=current+self.intra_gate[i].tanh()*update
            calibrated.append(current)
        return torch.cat(calibrated,0).masked_fill(~mask[...,None],0), None

    def forward(self, batch, stage):
        if stage not in STAGE_INDEX:
            raise ValueError('Unknown stage')
        # A batch groups patients with the same stage; per-patient masks can differ.
        n = batch['active'].shape[0]; d = self.head.in_features
        z, masks, calibration_details = {}, {}, {}
        for i, m in enumerate(MODALITIES):
            data = batch['inputs'][m]
            if m == 'tab':
                encoded = self.tab(data, stage)
                x, mask = encoded['tokens'], encoded['mask']
            else:
                mask = data['mask'].bool()
                # Clear masked contents before any projection, including NaN padding.
                x = self.project[m](data['tokens'].masked_fill(~mask[..., None], 0))
                if m=='ct' and self.ct_region_type is not None and 'token_types' in data:
                    x=x+self.ct_region_type(data['token_types'])
            active = batch['active'][:, i].bool()
            if stage not in WSI_STAGES and m == 'wsi':
                active = torch.zeros_like(active)
            masks[m] = mask & active[:, None]
            z[m] = x.masked_fill(~masks[m][..., None], 0)
            p = batch['priors']['intra'][m]
            z[m], details = self.calibrate_modality(m, z[m], masks[m], p, batch)
            if details is not None:calibration_details[m]=details
        # All pair updates read the same calibrated outputs, then accumulate.
        delta = {m: torch.zeros_like(z[m]) for m in MODALITIES}
        for i, (a, b) in enumerate(PAIRS):
            if not getattr(self, 'use_rfi', True):
                break  # no_rfi removes feature interaction, not only relation text.
            relation = batch['priors']['inter']['__'.join((a, b))]
            attn = self.inter['__'.join((a, b))]
            for k in range(n):
                if not (masks[a][k].any() and masks[b][k].any()):
                    continue
                xa, xb = z[a][k:k+1], z[b][k:k+1]
                rm = relation['mask'][k]
                if rm.any():
                    context = self.prior['inter'](relation['tokens'][k:k+1, rm]).mean(1, keepdim=True)
                    xa = xa + self.relation_gate[i].tanh()*context
                    xb = xb + self.relation_gate[i].tanh()*context
                ab = attn(xa, xb, xb, key_padding_mask=~masks[b][k:k+1], need_weights=False)[0]
                ba = attn(xb, xa, xa, key_padding_mask=~masks[a][k:k+1], need_weights=False)[0]
                delta[a][k:k+1] = delta[a][k:k+1] + self.inter_gate[i].tanh()*ab
                delta[b][k:k+1] = delta[b][k:k+1] + self.inter_gate[i].tanh()*ba
        h = torch.stack([pool(z[m]+delta[m], masks[m]) for m in MODALITIES], 1)
        active = torch.stack([masks[m].any(1) for m in MODALITIES], 1)
        if not active.any(1).all():
            raise ValueError('Patient has no active observed inputs')
        gen = batch['priors']['gen']
        gx = self.prior['gen'](gen['tokens'].masked_fill(~gen['mask'][..., None], 0))
        g = pool(gx, gen['mask'])
        q = batch['quality'].clone(); q[:, :, 2] = active
        base = h.flatten(1)
        if getattr(self, 'use_pmf', True):
            scores = self.weight(torch.cat([h, g[:, None].expand(-1, 4, -1), q], -1)).squeeze(-1)
            alpha = scores.masked_fill(~active, -torch.inf).softmax(1)
            weighted = (h*alpha[..., None]).flatten(1)
            fused = self.fuse(base+self.fusion_gate.sigmoid()*(weighted-base))
        else:
            # Direct concatenation keeps the same feature dimensions and head.
            alpha = active.to(h.dtype) / active.sum(1, keepdim=True)
            fused = self.fuse(base)
        logits = self.head(fused+self.stage.weight[STAGE_INDEX[stage]])
        return {'logits': {'pfs': logits}, 'representation': fused, 'branch_weights': alpha,
                'branch_present': active, 'calibration_details':calibration_details}
