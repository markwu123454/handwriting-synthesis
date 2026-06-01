![](img/banner.svg)
# Handwriting Synthesis

A PyTorch implementation of the handwriting-synthesis experiments in
[Generating Sequences with Recurrent Neural Networks](https://arxiv.org/abs/1308.0850)
by Alex Graves. A three-layer LSTM with a Gaussian-window attention mechanism
and a mixture-density output learns to write arbitrary text in cursive, with
control over neatness (*bias*) and style (*priming*).

> Originally written in TensorFlow 1.x; ported to PyTorch and packaged as an
> installable module. The pretrained weights ship with the package, so neither
> training nor TensorFlow is required to generate samples.

## Installation

```bash
pip install -e .
# optional extras:
#   pip install -e ".[viz]"     # matplotlib renderer (drawing.draw)
#   pip install -e ".[train]"   # pandas + scikit-learn, for training
```

Requires Python ≥ 3.8 and PyTorch ≥ 1.10. A pretrained model is bundled at
`handwriting_synthesis/weights/model-17900.pt`.

## Usage

### Python

```python
from handwriting_synthesis import Hand

hand = Hand()

lines = [
    "Handwriting synthesis in PyTorch",
    "powered by a recurrent neural network",
]
hand.write(
    filename='output.svg',
    lines=lines,
    biases=[0.75, 0.75],            # higher bias -> neater
    styles=[9, 9],                  # optional: prime with a writer style (0-12)
    stroke_colors=['black', 'blue'],
    stroke_widths=[1, 2],
)
```

Each line must be at most 75 characters and use the supported character set
(defined in `handwriting_synthesis/drawing.py`).

### Command line

```bash
handwriting-synthesis "hello world" -o hello.svg --style 9 --bias 0.75
handwriting-synthesis "hello world" --strokes hello.csv      # raw (x, y, pen)
```

Runnable scripts are in [`examples/`](examples) (`usage.py`, `demos.py`).

### Raw strokes

Besides SVG, you can get the raw generated strokes:

```python
from handwriting_synthesis import Hand, save_strokes

hand = Hand()
strokes = hand.strokes(["hello world"], biases=[0.75], styles=[9])
# strokes is a list (one [N, 3] float array per line); each row is (x, y, pen)
save_strokes("hello.csv", strokes)        # or .npz / .npy / .json
```

Each point is `(x, y, pen)`. **`pen` is a binary end-of-stroke / pen-lift flag**
(`1` at the last point of a stroke, `0` otherwise) — **not pen pressure**. The
model is trained on the IAM online handwriting dataset, which records the pen
trajectory and pen lifts but no pressure, so there is no pressure channel to
emit. Use `as_offsets=True` for `(dx, dy, pen)` offsets, or `denoise=True` /
`align=True` to apply the same smoothing / slant correction used for the SVG.

## How it works

- **bias** controls neatness: higher values sample closer to the distribution
  mode, giving tidier handwriting; `0` is unbiased (messier, more varied).
- **priming / style** conditions generation on one of 13 reference writers
  (`styles[i]` in `0..12`), transferring that writer's style. Omit `styles` to
  let the model write in an arbitrary style.

## Demonstrations
Below are samples demonstrating the effect of priming and biasing the model.
Loosely speaking, biasing controls neatness and priming controls style. The code
is in [`examples/demos.py`](examples/demos.py).

### Demo #1
Fixed style, fixed bias.

**Smash Mouth – All Star (<a href="https://www.azlyrics.com/lyrics/smashmouth/allstar.html">lyrics</a>)**
![](img/all_star.svg)

### Demo #2
Varying style, fixed bias — each verse in a different style.

**Vanessa Carlton – A Thousand Miles (<a href="https://www.azlyrics.com/lyrics/vanessacarlton/athousandmiles.html">lyrics</a>)**
![](img/downtown.svg)

### Demo #3
Fixed style, varying bias — each verse has a lower bias than the previous, the last unbiased.

**Leonard Cohen – Hallelujah (<a href="https://www.youtube.com/watch?v=dQw4w9WgXcQ">lyrics</a>)**
![](img/give_up.svg)

## Training
The pretrained weights are included, so training is optional. To train from
scratch you need the IAM online handwriting dataset (see
[`data/raw/readme.md`](data/raw/readme.md)), then:

```bash
python -m handwriting_synthesis.prepare_data   # build data/processed/*.npy
python -m handwriting_synthesis.train          # RMSProp + mixture-density NLL
```

## Project layout

```
handwriting_synthesis/
    cell.py          # LSTM + Gaussian-window attention cell
    model.py         # model, mixture-density loss, autoregressive sampler
    hand.py          # Hand: text -> SVG (high-level API)
    drawing.py       # stroke <-> coordinate utilities, character set
    train.py         # training loop
    prepare_data.py  # IAM dataset preprocessing
    data.py          # batching helper
    cli.py           # `handwriting-synthesis` console entry point
    weights/         # pretrained model-17900.pt
    styles/          # reference writer styles for priming
examples/            # runnable usage examples
```

## Provenance
This is a fork ported from the original TensorFlow 1.x implementation. The
pretrained TF checkpoint was converted to PyTorch — handling the LSTM gate-order
(`[i, j, f, o]` → `[i, f, g, o]`) and `forget_bias=1.0` differences — and the
port was verified against an independent NumPy reference rebuilt from the
original weights: teacher-forced outputs and seeded autoregressive sampling
matched to float32 precision (≈1e-5). The migration and verification tooling
live in the git history.
