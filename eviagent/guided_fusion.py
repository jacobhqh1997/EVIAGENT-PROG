"""Apply spatial context, cross-modal interaction, and multimodal fusion."""
import torch
from .interface import WSI_STAGES
from .contract_fusion import ContractFusion
from .wsi_encoder import SpatialWSIEncoder
from .spatial_prior import SpatialPriorReadout, CTRegionReadout
from .ablation import GuidedAblation, apply_ablation
from .ct_regions import three_region_tokens


class GuidedContractFusion(ContractFusion):
    uses_raw_wsi = True

    def __init__(self, schema, hidden_dim=64, intervals=4, ct_dim=512, ablation=None, dropout=0.25):
        super().__init__(schema, ct_dim=ct_dim, wsi_dim=hidden_dim, hidden_dim=hidden_dim,
                         intervals=intervals, use_ct_region_types=True, dropout=dropout)
        self.spatial = SpatialWSIEncoder(hidden_dim)
        self.wsi_reader = SpatialPriorReadout(schema['text_dim'], hidden_dim)
        self.ct_reader = CTRegionReadout(schema['text_dim'], hidden_dim)
        # One context-prior encoder, with modality/concept slots; image keys
        # remain specific to their CT or UNI feature spaces.
        self.ct_reader.queries = self.wsi_reader.queries
        self.survival_model = 'discrete_nll_4' if intervals == 4 else 'piecewise_exponential'
        self.ablation = ablation or GuidedAblation()
        self.use_rfi = self.ablation.use_rfi
        self.use_pmf = self.ablation.use_pmf

    def forward(self, batch, stage):
        batch = {**batch, 'inputs': {**batch['inputs'],
                 'ct': three_region_tokens(batch['inputs']['ct'])}}
        # Training and prediction use identical switches; saved source tensors
        # are untouched, so different experiments share the same input cache.
        batch = apply_ablation(batch, self.ablation)
        if batch['active'].shape[0] != 1:
            raise ValueError('Variable-size image inputs use one patient per call and gradient accumulation')
        if 'prior_queries' not in batch:
            raise ValueError('Guided forward requires automatically compiled prior queries')
        queries={}
        for modality,compiled in batch['prior_queries'].items():
            source=batch['priors']['intra'][modality]
            indices=compiled['prior_indices'][0]
            queries[modality]={**compiled,'tokens':source['tokens'].index_select(1,indices),
                'mask':compiled['mask'] & source['mask'].index_select(1,indices)}
        batch={**batch,'prior_queries':queries}
        reads = {}
        inputs = dict(batch['inputs'])
        if stage in WSI_STAGES and batch['active'][0, 1]:
            data = batch.get('raw_wsi')
            if data is None:
                raise ValueError('Active guided WSI needs all UNI patches, tissue probabilities, and coordinates')
            reads['wsi'] = (self.wsi_reader(data, batch['prior_queries']['wsi'])
                            if self.ablation.use_cmc else
                            dict(weights=data['features'].new_ones(len(data['features']))))
            tokens = self.spatial(data, patch_weights=reads['wsi']['weights'])
            inputs['wsi'] = dict(tokens=tokens, mask=torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device))
        result = super().forward(dict(batch, inputs=inputs), stage)
        # No graph-connected attention tensors are stored on the module between calls.
        result['guidance'] = {**reads, **result.pop('calibration_details', {})}
        return result

    def calibrate_modality(self, modality, tokens, mask, prior, batch):
        if not self.ablation.use_cmc:
            return tokens, None
        if modality == 'wsi':
            return tokens, None  # Spatial CMC already ran; do not inject it twice.
        if modality == 'ct':
            if mask.any():
                return self.ct_reader(tokens, mask, batch['prior_queries']['ct'])
            return tokens, None
        return super().calibrate_modality(modality, tokens, mask, prior, batch)
