"""PyTorch port of the TF1 handwriting-synthesis model (``rnn.py``).

Provides:
  * :class:`HandwritingRNN` – the ``LSTMAttentionCell`` wrapped with a
    teacher-forced forward pass, the mixture-density negative-log-likelihood
    loss, and an autoregressive sampler (with optional priming).
  * a small :class:`InjectedRNG` helper used by the verification harness to feed
    identical randomness into two implementations.

Only ``torch``/``numpy``/``drawing`` are required at inference time – the
TensorFlow checkpoint is converted once, offline, by ``convert_weights.py``.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import drawing
from torch_rnn_cell import LSTMAttentionCell, LSTMAttentionState


class InjectedRNG:
    """Deterministic randomness source for cross-implementation verification.

    ``arrays`` maps a name to a tensor of shape ``[num_draws, batch]``.  Each
    :meth:`draw` returns one row from every array and advances a shared cursor,
    so two implementations that issue draws in the same order observe identical
    samples.
    """

    def __init__(self, arrays):
        self.arrays = arrays
        self.i = 0

    def draw(self):
        row = {k: v[self.i] for k, v in self.arrays.items()}
        self.i += 1
        return row


def _select_state(mask, new_state, old_state):
    """Per-sequence choose ``new_state`` where ``mask`` is True else ``old_state``."""
    m = mask.unsqueeze(1)
    return LSTMAttentionState(*[torch.where(m, n, o) for n, o in zip(new_state, old_state)])


class HandwritingRNN(nn.Module):

    def __init__(self, lstm_size=400, output_mixture_components=20,
                 attention_mixture_components=10, alphabet_size=len(drawing.alphabet)):
        super().__init__()
        self.cell = LSTMAttentionCell(
            lstm_size=lstm_size,
            num_attn_mixture_components=attention_mixture_components,
            num_output_mixture_components=output_mixture_components,
            window_size=alphabet_size,
        )

    @property
    def device(self):
        return next(self.parameters()).device

    # ------------------------------------------------------------------ #
    # Teacher-forced forward pass + loss (training / numerical checks)
    # ------------------------------------------------------------------ #
    def forward_sequence(self, x, c, c_len):
        """Run the cell over a whole input sequence with teacher forcing.

        Returns ``(gmm_params [B,T,6K+1], s3_outputs [B,T,lstm_size])``.
        """
        B, T, _ = x.shape
        av = F.one_hot(c.long(), num_classes=self.cell.window_size).to(x.dtype)
        c_len = c_len.long()
        state = self.cell.zero_state(B, c.shape[1], x.device)
        outs = []
        for t in range(T):
            out, state = self.cell(x[:, t, :], state, av, c_len)
            outs.append(out)
        outs = torch.stack(outs, dim=1)
        params = self.cell.gmm(outs)
        return params, outs

    def nll(self, y, lengths, params, eps=1e-8):
        """Mixture-density negative log-likelihood (port of ``rnn.NLL``)."""
        K = self.cell.num_output
        pis, mus, sigmas, rhos, es = self.cell.parse_parameters(
            params.reshape(-1, params.shape[-1])
        )
        shp = params.shape[:2]
        pis = pis.reshape(*shp, K)
        mus = mus.reshape(*shp, 2 * K)
        sigmas = sigmas.reshape(*shp, 2 * K)
        rhos = rhos.reshape(*shp, K)
        es = es.reshape(*shp, 1)

        sigma_1, sigma_2 = sigmas[..., :K], sigmas[..., K:]
        mu_1, mu_2 = mus[..., :K], mus[..., K:]
        y_1, y_2, y_3 = y[..., 0:1], y[..., 1:2], y[..., 2:3]

        norm = 1.0 / (2 * np.pi * sigma_1 * sigma_2 * torch.sqrt(1 - rhos ** 2))
        Z = ((y_1 - mu_1) / sigma_1) ** 2 + ((y_2 - mu_2) / sigma_2) ** 2 \
            - 2 * rhos * (y_1 - mu_1) * (y_2 - mu_2) / (sigma_1 * sigma_2)
        gaussian = torch.exp(-Z / (2 * (1 - rhos ** 2))) * norm
        gmm_likelihood = torch.clamp((pis * gaussian).sum(dim=2), min=eps)

        bernoulli = torch.where(y_3.squeeze(2) == 1.0, es.squeeze(2), 1 - es.squeeze(2))
        nll = -(torch.log(gmm_likelihood) + torch.log(bernoulli))

        mask = torch.arange(y.shape[1], device=y.device)[None, :] < lengths[:, None]
        mask = mask & ~torch.isnan(nll)
        nll = torch.where(mask, nll, torch.zeros_like(nll))
        num_valid = mask.sum(dim=1).to(nll.dtype)
        element_loss = nll.sum() / num_valid.sum().clamp(min=1.0)
        return element_loss

    # ------------------------------------------------------------------ #
    # Autoregressive sampling
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def sample(self, chars, chars_len, num_samples, max_tsteps, bias,
               x_prime=None, x_prime_len=None, rng=None):
        """Generate stroke sequences ``[B, T, 3]``.

        If ``x_prime`` is given the model is primed by teacher-forcing the style
        strokes before free-running (style transfer).  ``rng`` optionally injects
        deterministic randomness (see :class:`InjectedRNG`).
        """
        device = self.device
        chars = chars.long()
        chars_len = chars_len.long()
        av = F.one_hot(chars, num_classes=self.cell.window_size).float()
        state = self.cell.zero_state(num_samples, chars.shape[1], device)

        if x_prime is not None:
            for t in range(x_prime.shape[1]):
                _, new_state = self.cell(x_prime[:, t, :], state, av, chars_len)
                state = _select_state(t < x_prime_len, new_state, state)
            rnd = rng.draw() if rng is not None else None
            inp, _ = self.cell.sample_output(state, bias, rnd)
        else:
            inp = torch.tensor([[0.0, 0.0, 1.0]], device=device).repeat(num_samples, 1)

        finished = torch.zeros(num_samples, dtype=torch.bool, device=device)
        coords = []
        for t in range(max_tsteps):
            _, state = self.cell(inp, state, av, chars_len)
            rnd = rng.draw() if rng is not None else None
            point, es = self.cell.sample_output(state, bias, rnd)

            # independent end-of-stroke draw for the termination test (as in TF1)
            u_term = rnd['u_e_term'] if rnd is not None else torch.rand(num_samples, device=device)
            eos_term = (u_term < es).to(point.dtype)
            finished = finished | self.cell.termination_condition(state, chars_len, eos_term)

            point = torch.where(finished.unsqueeze(1), torch.zeros_like(point), point)
            coords.append(point)
            inp = point
            if bool(finished.all()):
                break

        return torch.stack(coords, dim=1)


def load_model(checkpoint_path='checkpoints/model-17900.pt', device='cpu', **kwargs):
    """Build the model and load converted weights."""
    model = HandwritingRNN(**kwargs)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
