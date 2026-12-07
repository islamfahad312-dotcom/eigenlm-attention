# eigenlm-attention

Causal sliding-window attention for a small PyTorch language model. Four implementations of the same function, tests that
they agree, a speed benchmark, and the results of a training run.

This is the public part of **EigenLM**, a small language model research project. The memory parts of the
model are research in progress and are not included.

## Implementations

Each head has a learned temperature, and an ALiBi bias lowers the score of distant tokens.

| Name | Method | Cost for length L, window W |
|---|---|---|
| `full` | L × L score matrix with a mask; the reference | O(L²) |
| `unfold` | Overlapping key windows as a view | O(L·W) |
| `gather` | Indexes the W previous keys of each position | O(L·W) |
| `flex` | PyTorch FlexAttention with a block mask | skips blocks outside the window |

```python
import torch
from windowattn import WindowAttention

layer = WindowAttention(heads=4, head_dim=32, window=64, impl="unfold")
y = layer(torch.randn(2, 4, 512, 32))        # (batch, heads, length, head_dim)
```

## Results

### Speed

Median forward time in milliseconds on a 2-core CPU, window 64, 4 heads, head dimension 32, batch 1.

| Length | `full` | `unfold` | `gather` |
|---|---|---|---|
| 256 | **0.98** | 2.16 | 2.30 |
| 512 | 4.08 | **3.61** | 3.77 |
| 1024 | 13.25 | **6.09** | 8.25 |
| 2048 | 159.46 | 16.60 | **9.71** |
| 4096 | 652.40 | 86.92 | **62.55** |

For short sequences the full matrix is faster. At length 4096 the windowed versions are 7 to 10 times faster. These are CPU
numbers. Run `python benchmarks/benchmark.py` to measure your own machine or GPU.

### Language model training

EigenLM v15, 14.0 million parameters, trained on OpenWebText with a 30,000-token BPE vocabulary, sequence length 275 and
windows of 64, 128, 200 and 256 tokens in its four layers. This run used the `full` form of the attention.

![Training curve](results/training_curve.png)

| Batch | Validation loss | Perplexity |
|---|---|---|
| 20,000 | 4.527 | 92.4 |
| 30,000 | 4.437 | 84.6 |
| 40,000 | 4.410 | 82.3 |

This was a pilot of 40,000 batches out of 481,827 in a full epoch. Validation text comes from a separate block at the end
of the data, with a gap so that no window overlaps the training text. The model includes the private parts, so this
repository alone does not reproduce the run. The logged losses are in `results/training_log.csv`.

## Tests

```bash
pip install -r requirements.txt
python -m pytest
```

The tests check that `unfold`, `gather` and `flex` give the same output as `full`, that a token only affects positions
inside its window, and that the gradients of `unfold` and `gather` match `full`.

## License

MIT
