"""Feature and guidance switches for matched architectural comparisons."""
from dataclasses import dataclass

import torch

from .interface import LANDMARKS, MODALITIES


@dataclass(frozen=True)
class GuidedAblation:
    stages: tuple = LANDMARKS
    modalities: tuple = MODALITIES
    use_priors: bool = True
    use_cmc: bool = True
    use_rfi: bool = True
    use_pmf: bool = True
    use_tissue_probs: bool = True


def apply_ablation(batch, settings):
    """Copy only edited containers. Never alter the stored patient tensors.

    no_priors removes the three guidance sources but keeps observed Text/Tab.
    no_p8 removes probabilities from both spatial encoding and query bias;
    every UNI patch and its spatial coordinates remain present.
    """
    inputs = {name: dict(data) for name, data in batch['inputs'].items()}
    active = batch['active'].clone()
    quality = batch['quality'].clone()
    for index, name in enumerate(MODALITIES):
        if name not in settings.modalities:
            active[:, index] = False
            quality[:, index] = 0
            inputs[name]['mask'] = torch.zeros_like(inputs[name]['mask'], dtype=torch.bool)

    priors = batch['priors']
    if not settings.use_priors:
        def hide(data):
            return {**data, 'mask': torch.zeros_like(data['mask'], dtype=torch.bool)}
        priors = {
            'intra': {name: hide(data) for name, data in priors['intra'].items()},
            'inter': {name: hide(data) for name, data in priors['inter'].items()},
            'gen': hide(priors['gen']),
        }
        quality[:, :, 3] = 0  # prior availability is not an observed clinical variable.

    result = {**batch, 'inputs': inputs, 'active': active, 'quality': quality, 'priors': priors}
    if not settings.use_tissue_probs and batch.get('raw_wsi') is not None:
        data = batch['raw_wsi']
        result['raw_wsi'] = {**data, 'tissue_probs': data['tissue_probs'].new_zeros(data['tissue_probs'].shape)}
    return result
