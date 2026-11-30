"""Four-interval survival likelihood, training-only bins, and prediction summaries."""
import math
import numpy as np
import torch

MODEL = 'discrete_nll_4'
N_INTERVALS = 4
ALPHA = 0.15
EPS = 1e-7


class NegativeLogLikelihoodSurvivalLoss:
    """Use c=1 for right censoring and c=0 for an event."""
    def __call__(self, hazards, S, Y, c, alpha=ALPHA, eps=EPS):
        batch_size = len(Y)
        Y = Y.view(batch_size, 1)
        c = c.view(batch_size, 1).float()
        S_padded = torch.cat([torch.ones_like(c), S], 1)
        uncensored_loss = -(1 - c) * (
            torch.log(torch.gather(S_padded, 1, Y).clamp(min=eps))
            + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps)))
        censored_loss = -c * torch.log(torch.gather(S_padded, 1, Y + 1).clamp(min=eps))
        neg_l = censored_loss + uncensored_loss
        return ((1 - alpha) * neg_l + alpha * uncensored_loss).mean()


def fit_training_bins(records):
    """Match pd.qcut(training event times, q=4); deduplicate patient stages.

    The last bin is open-ended. Only three finite internal cutpoints are stored.
    These training-cohort cutpoints are shared by all stages and modalities.
    """
    labels = {}
    for row in records:
        if row.get('split') != 'train' or not row['pfs']['observed']:
            continue
        label = row['pfs']
        key = (row.get('center', ''), row.get('patient_group', row['case_id']))
        value = (float(label['time']), int(label['event']))
        if not math.isfinite(value[0]) or value[0] < 0 or value[1] not in (0, 1):
            raise ValueError('Training PFS needs finite nonnegative months and event=0/1')
        if key in labels and labels[key] != value:
            raise ValueError('Patient stages have different PFS labels')
        labels[key] = value
    events = [t for t, e in labels.values() if e == 1]
    if len(events) < N_INTERVALS:
        raise ValueError('Four-interval NLL requires at least four training events to fit quartile bins')
    edges = np.quantile(events, [0., .25, .5, .75, 1.])
    if not np.all(np.diff(edges) > 0):
        raise ValueError('Training-event quartiles have duplicate edges, as in pd.qcut(duplicates="raise")')
    return dict(survival_model=MODEL, n_intervals=N_INTERVALS, alpha=ALPHA,
                interval_starts=[0., *edges[1:-1].tolist()],
                bin_fit=dict(patients=len(labels), events=len(events), split='train',
                             policy='training_event_quartiles; unique patients; shared across stages'))


def prepare_manifest(manifest):
    config = fit_training_bins(manifest['records'])
    return {**manifest, **config}


def outputs(logits):
    if logits.ndim != 2 or logits.shape[1] != N_INTERVALS:
        raise ValueError('Original discrete NLL expects four logits per patient')
    hazards = logits.float().sigmoid()
    return hazards, torch.cumprod(1 - hazards, dim=1)


def bin_index(time, starts):
    starts = torch.as_tensor(starts, device=time.device, dtype=time.dtype)
    if starts.numel() != N_INTERVALS or starts[0] != 0 or not (starts[1:] > starts[:-1]).all():
        raise ValueError('Four interval starts must increase from zero')
    return torch.bucketize(time.contiguous(), starts[1:], right=True)


def nll(logits, time, event, starts, alpha=ALPHA):
    """Convert event=1 into the original loss's c=0, with no monthly-rate head."""
    time = torch.as_tensor(time, device=logits.device, dtype=torch.float32).reshape(-1)
    event = torch.as_tensor(event, device=logits.device).reshape(-1)
    if len(time) != len(logits) or len(event) != len(logits):
        raise ValueError('PFS arrays must match the batch size')
    if not torch.isfinite(time).all() or (time < 0).any() or not ((event == 0) | (event == 1)).all():
        raise ValueError('PFS needs finite nonnegative months and event=0/1')
    hazards, survival = outputs(logits)
    return NegativeLogLikelihoodSurvivalLoss()(hazards, survival, bin_index(time, starts), 1 - event, alpha=alpha)


def risk(logits):
    """Rank risk by the negative sum of the four survival probabilities."""
    return -outputs(logits)[1].sum(1)


def survival_at_times(logits, starts, times):
    """Right-continuous step curve at the three finite interval boundaries.

    NLL learns interval probabilities, not a monthly hazard. Keep the last
    finite survival beyond the last finite boundary; export all four interval
    probabilities separately. No interpolation or exponential tail is added.
    """
    _, survival = outputs(logits)
    times = torch.as_tensor(times, device=logits.device, dtype=torch.float32)
    if times.ndim != 1 or not torch.isfinite(times).all() or (times < 0).any():
        raise ValueError('Report times must be finite nonnegative months')
    completed = bin_index(times, starts)
    padded = torch.cat([torch.ones_like(survival[:, :1]), survival], 1)
    return padded.index_select(1, completed)
