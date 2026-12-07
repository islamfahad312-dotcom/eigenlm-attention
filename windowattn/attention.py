"""Causal sliding-window attention with a per-head temperature and ALiBi distance bias.

Four implementations of the same function. For query position i and key position j, with i - W < j <= i:

    score(i, j) = q_i . x_j / tau_h  -  slope_h * (i - j)

q and x have shape (B, H, L, D): batch, heads, length, head dimension. x is used as both key and value.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    HAS_FLEX = True
except ImportError:
    HAS_FLEX = False


def alibi_slopes(heads):
    return torch.tensor([2 ** (-8 * (i + 1) / heads) for i in range(heads)])


def full_masked(q, x, window, tau, slopes):
    """Reference: the whole L x L score matrix, then a mask. O(L^2) time and memory."""
    H, L = q.shape[1], q.shape[2]
    dist = torch.arange(L, device=q.device).view(-1, 1) - torch.arange(L, device=q.device).view(1, -1)
    scores = q @ x.transpose(-2, -1) / tau.view(1, H, 1, 1)
    scores = scores - dist.clamp_min(0) * slopes.view(1, H, 1, 1)
    scores = scores.masked_fill((dist < 0) | (dist >= window), float("-inf"))
    return F.softmax(scores, dim=-1) @ x


def unfold_window(q, x, window, tau, slopes):
    """Left-pad the keys and take overlapping windows with unfold (a view). O(L * W) scores."""
    H, L = q.shape[1], q.shape[2]
    W = min(window, L)
    keys = F.pad(x, (0, 0, W - 1, 0)).unfold(2, W, 1).transpose(-2, -1)      # (B, H, L, W, D)
    return _window_attend(q, keys, W, tau, slopes)


def gather_window(q, x, window, tau, slopes):
    """Index the W previous keys of every position. O(L * W) scores, copies the keys."""
    L = q.shape[2]
    W = min(window, L)
    idx = torch.arange(L, device=q.device).view(-1, 1) - torch.arange(W - 1, -1, -1, device=q.device).view(1, -1)
    return _window_attend(q, x[:, :, idx.clamp_min(0), :], W, tau, slopes)


def _window_attend(q, keys, W, tau, slopes):
    H, L = q.shape[1], q.shape[2]
    dist = torch.arange(W - 1, -1, -1, device=q.device)
    invalid = dist.view(1, W) > torch.arange(L, device=q.device).view(L, 1)        # before the first token
    scores = (q.unsqueeze(-2) @ keys.transpose(-2, -1)).squeeze(-2) / tau.view(1, H, 1, 1)
    scores = scores - dist * slopes.view(1, H, 1, 1)
    weights = F.softmax(scores.masked_fill(invalid, float("-inf")), dim=-1)
    return (weights.unsqueeze(-2) @ keys).squeeze(-2)


def flex_window(q, x, window, tau, slopes):
    """PyTorch FlexAttention with a block mask, so blocks outside the window are skipped.

    For training, build the block mask once per (window, length) and compile flex_attention."""
    if not HAS_FLEX:
        raise RuntimeError("FlexAttention needs PyTorch 2.5 or newer")
    L = q.shape[2]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & ((q_idx - kv_idx) < window)

    def score_mod(score, b, h, q_idx, kv_idx):
        return score / tau[h] - (q_idx - kv_idx) * slopes[h]

    mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=L, KV_LEN=L, device=q.device)
    return flex_attention(q, x, x, score_mod=score_mod, block_mask=mask, scale=1.0)


IMPLEMENTATIONS = {"full": full_masked, "unfold": unfold_window, "gather": gather_window, "flex": flex_window}


class WindowAttention(nn.Module):
    """Attention layer with one learned query map and one learned temperature per head."""

    def __init__(self, heads, head_dim, window, impl="unfold"):
        super().__init__()
        self.window, self.impl = window, impl
        self.query_map = nn.Parameter(torch.eye(head_dim).repeat(heads, 1, 1))
        self.log_tau = nn.Parameter(torch.linspace(-0.5, 2.0, heads))
        self.register_buffer("slopes", alibi_slopes(heads))

    def forward(self, x):
        tau = self.log_tau.exp().clamp_min(0.5)
        return IMPLEMENTATIONS[self.impl](x @ self.query_map, x, self.window, tau, self.slopes)
