import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windowattn import WindowAttention, alibi_slopes, flex_window, full_masked, gather_window, unfold_window  # noqa: E402


def inputs(L=40, H=4, D=16, dtype=torch.float64):
    torch.manual_seed(0)
    return (torch.randn(2, H, L, D, dtype=dtype), torch.randn(2, H, L, D, dtype=dtype),
            torch.linspace(0.5, 3, H, dtype=dtype), alibi_slopes(H).to(dtype))


@pytest.mark.parametrize("fn", [unfold_window, gather_window])
@pytest.mark.parametrize("window", [1, 7, 40, 100])
def test_matches_full_attention(fn, window):
    q, x, tau, s = inputs()
    torch.testing.assert_close(fn(q, x, window, tau, s), full_masked(q, x, window, tau, s))


def test_flex_matches_full_attention():
    q, x, tau, s = inputs(dtype=torch.float32)
    try:
        out = flex_window(q, x, 7, tau, s)
    except RuntimeError as e:
        pytest.skip(f"FlexAttention not available here: {e}")
    torch.testing.assert_close(out, full_masked(q, x, 7, tau, s), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("fn", [full_masked, unfold_window, gather_window])
def test_causal_and_local(fn):
    q, x, tau, s = inputs()
    base = fn(q, x, 7, tau, s)
    x2 = x.clone()
    x2[:, :, 20] += 5.0
    changed = (fn(q, x2, 7, tau, s) - base).abs().amax((0, 1, 3)) > 1e-12
    assert changed.nonzero().flatten().tolist() == list(range(20, 27))      # only positions 20 ... 26 see token 20


@pytest.mark.parametrize("impl", ["full", "unfold", "gather"])
def test_gradients_match(impl):
    _, x, _, _ = inputs()
    grads = []
    for name in ("full", impl):
        layer = WindowAttention(4, 16, 7, name).double()
        layer(x).pow(2).sum().backward()
        grads.append((layer.query_map.grad, layer.log_tau.grad))
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b)
