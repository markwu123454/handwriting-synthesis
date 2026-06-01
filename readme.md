![](img/banner.svg)
# Handwriting Synthesis
Implementation of the handwriting synthesis experiments in the paper <a href="https://arxiv.org/abs/1308.0850">Generating Sequences with Recurrent Neural Networks</a> by Alex Graves.  The implementation closely follows the original paper, with a few slight deviations, and the generated samples are of similar quality to those presented in the paper.

> **Now runs on PyTorch.** This project was originally written in TensorFlow 1.x.
> It has been migrated to PyTorch — see [PyTorch migration](#pytorch-migration)
> below. The original TF1 source is kept for reference (`rnn.py`, `rnn_cell.py`,
> `rnn_ops.py`, `tf_base_model.py`, `tf_utils.py`).

Web demo is available <a href="https://seanvasquez.com/handwriting-generation/">here</a>.

## Usage
```python
lines = [
    "Now this is a story all about how",
    "My life got flipped turned upside down",
    "And I'd like to take a minute, just sit right there",
    "I'll tell you how I became the prince of a town called Bel-Air",
]
biases = [.75 for i in lines]
styles = [9 for i in lines]
stroke_colors = ['red', 'green', 'black', 'blue']
stroke_widths = [1, 2, 1, 2]

hand = Hand()
hand.write(
    filename='img/usage_demo.svg',
    lines=lines,
    biases=biases,
    styles=styles,
    stroke_colors=stroke_colors,
    stroke_widths=stroke_widths
)
```
![](img/usage_demo.svg)

Currently, the `Hand` class must be imported from `demo.py`.  If someone would like to package this project to make it more usable, please [contribute](#contribute).

A pretrained model is included, but if you'd like to train your own, read <a href='https://github.com/sjvasquez/handwriting-synthesis/tree/master/data/raw'>these instructions</a>.

## PyTorch migration

The model was ported from TensorFlow 1.x to PyTorch. The pretrained weights are
reused: `convert_weights.py` reads the original TF checkpoint and writes
`checkpoints/model-17900.pt` (already committed, so **TensorFlow is not required
to run the model**).

| Concern | TF1 (original) | PyTorch (current) |
| --- | --- | --- |
| Attention cell | `rnn_cell.py` | `torch_rnn_cell.py` |
| Model / loss / sampling | `rnn.py`, `rnn_ops.py`, `tf_base_model.py` | `torch_rnn.py`, `torch_train.py` |
| User-facing API | `demo.py` (`Hand`) | `demo.py` (`Hand`) — unchanged interface |

Key conversion detail: TF's `LSTMCell` uses gate order `[i, j, f, o]` and adds
`forget_bias=1.0` to the forget gate, while `torch.nn.LSTMCell` uses `[i, f, g, o]`
with no implicit forget bias. `convert_weights.py` reorders the gate blocks and
folds the `+1` into `bias_ih`.

### Verifying the migration

`verify_migration.py` builds an **independent NumPy reference** of the original
forward pass (reading the raw checkpoint in TF's native gate order, sharing no
code with the PyTorch model) and compares it against the port:

```
python convert_weights.py     # one-time: TF checkpoint -> model-17900.pt  (needs tensorflow)
python verify_migration.py    # compares NumPy reference vs PyTorch
```

Results — the two implementations agree to float32 precision:

* **Teacher-forced GMM parameters** (deterministic): max abs diff ≈ `2e-5`
* **Autoregressive sampling** with shared injected randomness: identical stroke
  count (615/615) and max abs diff ≈ `4e-5`

The side-by-side render (`verification.png`) is pixel-identical between the
original-weights reference and the PyTorch port.

## Demonstrations
Below are a few hundred samples from the model, including some samples demonstrating the effect of priming and biasing the model.  Loosely speaking, biasing controls the neatness of the samples and priming controls the style of the samples. The code for these demonstrations can be found in `demo.py`.

### Demo #1:
The following samples were generated with a fixed style and fixed bias.

**Smash Mouth – All Star (<a href="https://www.azlyrics.com/lyrics/smashmouth/allstar.html">lyrics</a>)**
![](img/all_star.svg)

### Demo #2
The following samples were generated with varying style and fixed bias.  Each verse is generated in a different style.

**Vanessa Carlton – A Thousand Miles (<a href="https://www.azlyrics.com/lyrics/vanessacarlton/athousandmiles.html">lyrics</a>)**
![](img/downtown.svg)

### Demo #3
The following samples were generated with a fixed style and varying bias.  Each verse has a lower bias than the previous, with the last verse being unbiased.

**Leonard Cohen – Hallelujah (<a href="https://www.youtube.com/watch?v=dQw4w9WgXcQ">lyrics</a>)**
![](img/give_up.svg)

## Contribute
This project was intended to serve as a reference implementation for a research paper, but since the results are of decent quality, it may be worthwile to make the project more broadly usable.  I plan to continue focusing on the machine learning side of things.  That said, I'd welcome contributors who can:

  - Package this, and otherwise make it look more like a usable software project and less like research code.
  - Add support for more sophisticated drawing, animations, or anything else in this direction.  Currently, the project only creates some simple svg files.
