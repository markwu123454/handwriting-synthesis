"""Verify the PyTorch port reproduces the original TF1 model.

Strategy
--------
The original model cannot be executed here (TF 1.6 + ``tf.contrib`` do not run on
modern Python), but its *trained weights* live in ``checkpoints/model-17900``.
So we build an **independent NumPy reference** of the forward pass that reads the
raw checkpoint tensors in TensorFlow's native gate order (``[i, j, f, o]`` with
``forget_bias=1.0``) and re-expresses the exact math from ``rnn.py`` /
``rnn_cell.py``.  This reference shares no code with the PyTorch model and does
not use the conversion in ``convert_weights.py`` – if the two agree, both the
architecture port and the weight conversion are correct.

Two checks are run:

  A. Teacher-forced GMM parameters on random inputs (fully deterministic).
  B. Autoregressive sampling on a real phrase, with identical injected
     randomness fed to both implementations (proves the sampler ports too), and
     a side-by-side image is rendered.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch

import drawing
from torch_rnn import HandwritingRNN, InjectedRNG

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

LSTM_SIZE = 400
NUM_ATTN = 10
NUM_OUTPUT = 20
WINDOW = len(drawing.alphabet)


# --------------------------------------------------------------------------- #
# Independent NumPy reference (TF native weight layout)
# --------------------------------------------------------------------------- #
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.logaddexp(0.0, x)


class NumpyReference:
    """Forward pass + sampler re-implemented from the original TF graph math."""

    def __init__(self, ckpt='checkpoints/model-17900'):
        import tensorflow as tf
        reader = tf.train.load_checkpoint(ckpt)
        g = lambda n: reader.get_tensor(n).astype(np.float32)
        p = 'rnn/LSTMAttentionCell'
        self.k1, self.b1 = g(f'{p}/lstm_cell/kernel'), g(f'{p}/lstm_cell/bias')
        self.k2, self.b2 = g(f'{p}/lstm_cell_1/kernel'), g(f'{p}/lstm_cell_1/bias')
        self.k3, self.b3 = g(f'{p}/lstm_cell_2/kernel'), g(f'{p}/lstm_cell_2/bias')
        self.aw, self.ab = g(f'{p}/attention/weights'), g(f'{p}/attention/biases')
        self.gw, self.gb = g('rnn/gmm/weights'), g('rnn/gmm/biases')
        self.window, self.num_attn, self.num_output = WINDOW, NUM_ATTN, NUM_OUTPUT

    @staticmethod
    def lstm(x, h, c, kernel, bias, forget_bias=1.0):
        z = np.concatenate([x, h], axis=1) @ kernel + bias
        i, j, f, o = np.split(z, 4, axis=1)
        c_new = sigmoid(f + forget_bias) * c + sigmoid(i) * np.tanh(j)
        h_new = sigmoid(o) * np.tanh(c_new)
        return h_new, c_new

    def step(self, x, st, av, c_len):
        B = x.shape[0]
        h1, c1, h2, c2, h3, c3, kappa, w, _ = st

        h1, c1 = self.lstm(np.concatenate([w, x], axis=1), h1, c1, self.k1, self.b1)
        s1 = h1

        attn = softplus(np.concatenate([w, x, s1], axis=1) @ self.aw + self.ab)
        alpha, beta, kap = np.split(attn, 3, axis=1)
        kappa = kappa + kap / 25.0
        beta = np.maximum(beta, 0.01)

        U = av.shape[1]
        u = np.arange(U, dtype=np.float32).reshape(1, 1, U)
        phi = (alpha[:, :, None] * np.exp(-np.square(kappa[:, :, None] - u) / beta[:, :, None])).sum(axis=1)
        mask = (np.arange(U)[None, :] < c_len[:, None]).astype(np.float32)
        w = (phi[:, :, None] * av * mask[:, :, None]).sum(axis=1)

        h2, c2 = self.lstm(np.concatenate([x, s1, w], axis=1), h2, c2, self.k2, self.b2)
        s2 = h2
        h3, c3 = self.lstm(np.concatenate([x, s2, w], axis=1), h3, c3, self.k3, self.b3)

        return h3, (h1, c1, h2, c2, h3, c3, kappa, w, phi)

    def zero_state(self, B, U):
        z = lambda *s: np.zeros(s, np.float32)
        return [z(B, LSTM_SIZE) for _ in range(6)] + \
               [z(B, self.num_attn), z(B, self.window), z(B, U)]

    def forward_sequence(self, x, c, c_len):
        B, T, _ = x.shape
        av = np.eye(self.window, dtype=np.float32)[c]
        st = self.zero_state(B, c.shape[1])
        outs = []
        for t in range(T):
            o, st = self.step(x[:, t, :], st, av, c_len)
            outs.append(o)
        outs = np.stack(outs, axis=1)
        return outs @ self.gw + self.gb  # gmm params [B, T, 6K+1]

    def parse_parameters(self, params, bias, eps=1e-8, sigma_eps=1e-4):
        K = self.num_output
        pis = params[:, 0 * K:1 * K]
        sigmas = params[:, 1 * K:3 * K]
        rhos = params[:, 3 * K:4 * K]
        mus = params[:, 4 * K:6 * K]
        es = params[:, 6 * K:6 * K + 1]
        b = bias[:, None]
        pis = pis * (1 + b)
        sigmas = sigmas - b
        pis = np.exp(pis - pis.max(axis=1, keepdims=True))
        pis = pis / pis.sum(axis=1, keepdims=True)
        pis = np.where(pis < 0.01, 0.0, pis)
        sigmas = np.maximum(np.exp(sigmas), sigma_eps)
        rhos = np.clip(np.tanh(rhos), eps - 1.0, 1.0 - eps)
        es = np.clip(sigmoid(es), eps, 1.0 - eps)
        es = np.where(es < 0.01, 0.0, es)
        return pis, mus, sigmas, rhos, es

    def sample_output(self, h3, bias, rnd):
        params = h3 @ self.gw + self.gb
        pis, mus, sigmas, rhos, es = self.parse_parameters(params, bias)
        K = self.num_output
        mu1, mu2 = mus[:, :K], mus[:, K:]
        s1, s2 = sigmas[:, :K], sigmas[:, K:]
        es = es[:, 0]
        p = pis / np.clip(pis.sum(axis=1, keepdims=True), 1e-8, None)
        k = (np.cumsum(p, axis=1) < rnd['u_cat'][:, None]).sum(axis=1).clip(max=K - 1)
        bidx = np.arange(pis.shape[0])
        mu1k, mu2k, s1k, s2k, rhok = mu1[bidx, k], mu2[bidx, k], s1[bidx, k], s2[bidx, k], rhos[bidx, k]
        z1, z2 = rnd['z1'], rnd['z2']
        x = mu1k + s1k * z1
        y = mu2k + s2k * (rhok * z1 + np.sqrt(np.clip(1 - rhok ** 2, 0, None)) * z2)
        e = (rnd['u_e'] < es).astype(np.float32)
        return np.stack([x, y, e], axis=1), es

    def sample(self, chars, chars_len, num_samples, max_tsteps, bias, rng):
        av = np.eye(self.window, dtype=np.float32)[chars]
        st = self.zero_state(num_samples, chars.shape[1])
        inp = np.tile(np.array([[0., 0., 1.]], np.float32), (num_samples, 1))
        finished = np.zeros(num_samples, bool)
        coords = []
        for t in range(max_tsteps):
            h3, st = self.step(inp, st, av, chars_len)
            rnd = rng.draw()
            point, es = self.sample_output(h3, bias, rnd)
            eos_term = (rnd['u_e_term'] < es)
            phi = st[8]
            char_idx = np.argmax(phi, axis=1)
            term = ((char_idx >= chars_len - 1) & eos_term) | (char_idx >= chars_len)
            finished = finished | term
            point = np.where(finished[:, None], 0.0, point)
            coords.append(point)
            inp = point
            if finished.all():
                break
        return np.stack(coords, axis=1)


# --------------------------------------------------------------------------- #
# Shared randomness + rendering helpers
# --------------------------------------------------------------------------- #
def make_rng_arrays(steps, batch, seed=1234):
    r = np.random.default_rng(seed)
    return {
        'u_cat': r.random((steps, batch), dtype=np.float32),
        'z1': r.standard_normal((steps, batch), dtype=np.float32),
        'z2': r.standard_normal((steps, batch), dtype=np.float32),
        'u_e': r.random((steps, batch), dtype=np.float32),
        'u_e_term': r.random((steps, batch), dtype=np.float32),
    }


def plot_offsets(ax, offsets, title):
    coords = np.cumsum(offsets[:, :2], axis=0)
    eos_idx = list(np.where(offsets[:, 2] == 1)[0])
    start = 0
    for end in eos_idx + [len(coords)]:
        seg = coords[start:end + 1]
        if len(seg) > 1:
            ax.plot(seg[:, 0], -seg[:, 1], 'k', linewidth=1.5)
        start = end + 1
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title)


def strip_zeros(sample):
    return sample[~np.all(sample == 0.0, axis=1)]


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_teacher_forced(ref, model):
    print('\n[A] Teacher-forced GMM parameters on random inputs')
    rng = np.random.default_rng(0)
    B, T, U = 4, 60, 15
    x = rng.standard_normal((B, T, 3)).astype(np.float32)
    c = rng.integers(0, WINDOW, size=(B, U)).astype(np.int64)
    c_len = np.array([15, 12, 9, 6], dtype=np.int64)

    ref_params = ref.forward_sequence(x, c, c_len)
    with torch.no_grad():
        torch_params, _ = model.forward_sequence(
            torch.from_numpy(x), torch.from_numpy(c), torch.from_numpy(c_len))
    torch_params = torch_params.numpy()

    abs_diff = np.abs(ref_params - torch_params)
    denom = np.abs(ref_params).mean()
    print(f'    output tensor shape : {ref_params.shape}')
    print(f'    max abs diff        : {abs_diff.max():.3e}')
    print(f'    mean abs diff       : {abs_diff.mean():.3e}')
    print(f'    mean |reference|    : {denom:.3e}  (relative {abs_diff.mean() / denom:.3e})')
    ok = abs_diff.max() < 1e-2 and abs_diff.mean() < 1e-4
    print(f'    => {"PASS" if ok else "FAIL"}')
    return ok


def test_sampling(ref, model):
    print('\n[B] Deterministic sampling with shared randomness')
    text = 'handwriting synthesis'
    encoded = drawing.encode_ascii(text)
    U = len(encoded)
    chars = np.zeros((1, U), np.int64)
    chars[0, :U] = encoded
    chars_len = np.array([U], dtype=np.int64)
    max_tsteps = 40 * len(text)
    bias = np.array([1.0], dtype=np.float32)

    arrays = make_rng_arrays(max_tsteps, 1)
    ref_strokes = ref.sample(chars, chars_len, 1, max_tsteps, bias, InjectedRNG(arrays))[0]

    torch_arrays = {k: torch.from_numpy(v) for k, v in arrays.items()}
    with torch.no_grad():
        torch_strokes = model.sample(
            torch.from_numpy(chars), torch.from_numpy(chars_len),
            num_samples=1, max_tsteps=max_tsteps, bias=torch.from_numpy(bias),
            rng=InjectedRNG(torch_arrays))[0].numpy()

    n = min(len(ref_strokes), len(torch_strokes))
    abs_diff = np.abs(ref_strokes[:n] - torch_strokes[:n])
    print(f'    steps generated     : reference={len(ref_strokes)}  torch={len(torch_strokes)}')
    print(f'    max abs diff (x,y,e): {abs_diff.max():.3e}')
    print(f'    mean abs diff       : {abs_diff.mean():.3e}')
    ok = (len(ref_strokes) == len(torch_strokes)) and abs_diff.max() < 1e-2

    ref_s, torch_s = strip_zeros(ref_strokes), strip_zeros(torch_strokes)
    fig, axes = plt.subplots(2, 1, figsize=(12, 4))
    plot_offsets(axes[0], ref_s, f'NumPy reference (original TF1 weights)  -  "{text}"')
    plot_offsets(axes[1], torch_s, f'PyTorch port  -  "{text}"')
    plt.tight_layout()
    fig.savefig('verification.png', dpi=110)
    plt.close(fig)
    print('    rendered side-by-side comparison -> verification.png')
    print(f'    => {"PASS" if ok else "FAIL"}')
    return ok


if __name__ == '__main__':
    print('building NumPy reference from TF checkpoint (independent of the conversion)...')
    ref = NumpyReference()
    model = HandwritingRNN()
    model.load_state_dict(torch.load('checkpoints/model-17900.pt', map_location='cpu'))
    model.eval()

    a = test_teacher_forced(ref, model)
    b = test_sampling(ref, model)
    print('\n' + ('=' * 60))
    print(f'RESULT: teacher-forced {"PASS" if a else "FAIL"} | sampling {"PASS" if b else "FAIL"}')
    print('=' * 60)
    raise SystemExit(0 if (a and b) else 1)
