"""Read CT regions and WSI patches with typed evidence queries."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .prior_query_compiler import CONCEPTS, STATES, PHASES, VALUES


class TypedPriorQueries(nn.Module):
    def __init__(self, text_dim, dim):
        super().__init__()
        self.semantic = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, dim))
        self.slots = nn.ModuleDict({name: nn.Embedding(len(vocab), dim) for name, vocab in
            [('concept', CONCEPTS), ('state', STATES), ('phase', PHASES), ('value', VALUES)]})
        self.norm = nn.LayerNorm(dim)

    def forward(self, semantic, slots):
        query = self.semantic(semantic)
        for name, embedding in self.slots.items():
            query = query + embedding(slots[name])
        return self.norm(query)


def anatomy_scores(probs, xy, shape):
    h, w = shape
    x, y = xy.long().T
    grid = probs.new_zeros(1, 2, h, w)
    grid[0, 0, y, x] = probs[:, 0]
    grid[0, 1, y, x] = probs[:, 4]
    nearby = F.avg_pool2d(grid, 5, stride=1, padding=2)
    boundary = probs[:, 0] * nearby[0, 1, y, x] + probs[:, 4] * nearby[0, 0, y, x]
    return torch.stack([probs[:, 0], boundary])


class SpatialPriorReadout(nn.Module):
    def __init__(self, text_dim, dim):
        super().__init__()
        self.queries = TypedPriorQueries(text_dim, dim)
        self.patch = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, dim))
        self.semantic_gain = nn.Parameter(torch.tensor(.01))
        self.spatial_gain = nn.Parameter(torch.tensor(.15))

    def forward(self, data, queries):
        features = data['features'].float()
        n = len(features)
        enabled = queries['mask'][0]
        if not enabled.any():
            return dict(weights=features.new_ones(n), attention=features.new_zeros(0, n))
        q = self.queries(queries['tokens'][0, enabled], {k: v[0, enabled] for k, v in queries['slots'].items()})
        logits = q @ self.patch(features).T / math.sqrt(q.shape[-1])
        xy = data['region_xy'][data['region_ids']].long() * data['window'] + data['local_xy']
        coarse = anatomy_scores(data['tissue_probs'].float(), xy, data['grid_shape'])
        concepts = queries['slots']['concept'][0, enabled]
        bias = coarse.index_select(0, concepts).clamp_min(1e-4).log()
        attention = (bias + self.semantic_gain * logits).softmax(-1)
        relative = n * attention.mean(0)
        weights = 1 + self.spatial_gain.tanh() * (relative - 1).tanh()
        return dict(weights=weights, attention=attention)


class CTRegionReadout(nn.Module):
    def __init__(self, text_dim, dim):
        super().__init__()
        self.queries = TypedPriorQueries(text_dim, dim)
        self.keys = nn.Linear(dim, dim)
        self.gain = nn.Parameter(torch.tensor(.15))

    def forward(self, tokens, mask, queries):
        if not queries['mask'].any():
            return tokens, dict(weights=mask.to(tokens.dtype), attention=tokens.new_zeros(1, 0, tokens.shape[1]))
        q = self.queries(queries['tokens'], queries['slots'])
        logits = q @ self.keys(tokens).transpose(1, 2) / math.sqrt(q.shape[-1])
        attention = logits.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
        attention = attention.masked_fill(~queries['mask'][..., None], 0)
        mean = attention.sum(1) / queries['mask'].sum(1, keepdim=True).clamp_min(1)
        relative = mask.sum(1, keepdim=True) * mean
        weights = (1 + self.gain.tanh() * (relative - 1).tanh()).masked_fill(~mask, 0)
        return tokens * weights[..., None], dict(weights=weights, attention=attention)
