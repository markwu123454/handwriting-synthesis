"""PyTorch port of the TF1 ``LSTMAttentionCell``.

This is a faithful re-implementation of the recurrent cell used in the
handwriting-synthesis model from Alex Graves' paper *Generating Sequences with
Recurrent Neural Networks* (https://arxiv.org/abs/1308.0850).

The cell stacks three LSTM layers with a Gaussian-window attention mechanism
(the "soft window") between the first and second layer, exactly mirroring the
original ``rnn_cell.py``:

    s1_out      = LSTM1([w_{t-1}, x_t])
    alpha,beta,kappa = softplus(Linear([w_{t-1}, x_t, s1_out]))
    phi_t(u)    = sum_k alpha_k * exp(-(kappa_k - u)^2 / beta_k)
    w_t         = sum_u phi_t(u) * onehot(c_u)
    s2_out      = LSTM2([x_t, s1_out, w_t])
    s3_out      = LSTM3([x_t, s2_out, w_t])

The output layer is a Mixture Density Network (``gmm``) producing the
parameters of a mixture of ``num_output`` bivariate Gaussians plus a Bernoulli
end-of-stroke probability.

Weight conventions (see ``convert_weights.py``):
  * TF ``LSTMCell`` uses gate order ``[i, j, f, o]`` and adds ``forget_bias=1.0``
    to the forget gate.  ``torch.nn.LSTMCell`` uses ``[i, f, g, o]`` and no
    implicit forget bias, so the conversion reorders the gates and folds the
    ``+1`` into the (single) ``bias_ih`` term.
"""
from collections import namedtuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Mirrors the original LSTMAttentionCellState.  ``alpha``/``beta`` were emitted
# by the TF cell but never consumed downstream, so we keep only the fields the
# rest of the model actually needs (kappa for the running window position, w for
# the attention context, phi for the termination test).
LSTMAttentionState = namedtuple(
    'LSTMAttentionState',
    ['h1', 'c1', 'h2', 'c2', 'h3', 'c3', 'kappa', 'w', 'phi']
)


def sequence_mask(lengths, maxlen):
    """Boolean mask ``[batch, maxlen]`` with ``True`` where ``index < length``."""
    rng = torch.arange(maxlen, device=lengths.device).unsqueeze(0)
    return rng < lengths.unsqueeze(1)


class LSTMAttentionCell(nn.Module):

    def __init__(self, lstm_size, num_attn_mixture_components,
                 num_output_mixture_components, window_size):
        super().__init__()
        self.lstm_size = lstm_size
        self.num_attn = num_attn_mixture_components
        self.num_output = num_output_mixture_components
        self.window_size = window_size
        self.output_units = 6 * num_output_mixture_components + 1

        # input layout for each LSTM exactly matches the TF concatenations
        self.lstm1 = nn.LSTMCell(window_size + 3, lstm_size)
        self.attention = nn.Linear(window_size + 3 + lstm_size, 3 * num_attn_mixture_components)
        self.lstm2 = nn.LSTMCell(3 + lstm_size + window_size, lstm_size)
        self.lstm3 = nn.LSTMCell(3 + lstm_size + window_size, lstm_size)
        self.gmm = nn.Linear(lstm_size, self.output_units)

    def zero_state(self, batch_size, char_len, device):
        def z(*shape):
            return torch.zeros(*shape, device=device)
        return LSTMAttentionState(
            z(batch_size, self.lstm_size), z(batch_size, self.lstm_size),
            z(batch_size, self.lstm_size), z(batch_size, self.lstm_size),
            z(batch_size, self.lstm_size), z(batch_size, self.lstm_size),
            z(batch_size, self.num_attn),
            z(batch_size, self.window_size),
            z(batch_size, char_len),
        )

    def forward(self, inputs, state, attention_values, attention_values_lengths):
        """One timestep.

        Args:
            inputs: ``[batch, 3]`` stroke offset (dx, dy, eos) for this step.
            state: previous ``LSTMAttentionState``.
            attention_values: one-hot character sequence ``[batch, char_len, window]``.
            attention_values_lengths: ``[batch]`` valid character counts.
        Returns:
            ``(s3_out, new_state)``.
        """
        # ---- lstm 1 ----
        s1_in = torch.cat([state.w, inputs], dim=1)
        h1, c1 = self.lstm1(s1_in, (state.h1, state.c1))
        s1_out = h1

        # ---- attention (Gaussian soft window) ----
        attention_inputs = torch.cat([state.w, inputs, s1_out], dim=1)
        alpha, beta, kappa = torch.chunk(F.softplus(self.attention(attention_inputs)), 3, dim=1)
        kappa = state.kappa + kappa / 25.0
        beta = torch.clamp(beta, min=0.01)

        char_len = attention_values.shape[1]
        u = torch.arange(char_len, device=inputs.device, dtype=torch.float32).view(1, 1, -1)
        phi = (alpha.unsqueeze(2) * torch.exp(-torch.square(kappa.unsqueeze(2) - u) / beta.unsqueeze(2))).sum(dim=1)

        mask = sequence_mask(attention_values_lengths, char_len).to(phi.dtype).unsqueeze(2)
        w = (phi.unsqueeze(2) * attention_values * mask).sum(dim=1)

        # ---- lstm 2 ----
        s2_in = torch.cat([inputs, s1_out, w], dim=1)
        h2, c2 = self.lstm2(s2_in, (state.h2, state.c2))
        s2_out = h2

        # ---- lstm 3 ----
        s3_in = torch.cat([inputs, s2_out, w], dim=1)
        h3, c3 = self.lstm3(s3_in, (state.h3, state.c3))
        s3_out = h3

        new_state = LSTMAttentionState(h1, c1, h2, c2, h3, c3, kappa, w, phi)
        return s3_out, new_state

    def parse_parameters(self, gmm_params, bias=None, eps=1e-8, sigma_eps=1e-4):
        """Split the 6K+1 raw outputs into mixture-density parameters.

        When ``bias`` is provided (sampling mode) the Graves sampling bias is
        applied and low-probability components are zeroed, exactly as in the
        original ``rnn_cell._parse_parameters``.  When ``bias is None``
        (training/eval) it matches ``rnn.parse_parameters``.
        """
        K = self.num_output
        pis = gmm_params[:, 0 * K:1 * K]
        sigmas = gmm_params[:, 1 * K:3 * K]
        rhos = gmm_params[:, 3 * K:4 * K]
        mus = gmm_params[:, 4 * K:6 * K]
        es = gmm_params[:, 6 * K:6 * K + 1]

        if bias is not None:
            b = bias.unsqueeze(1)
            pis = pis * (1 + b)
            sigmas = sigmas - b

        pis = torch.softmax(pis, dim=-1)
        if bias is not None:
            pis = torch.where(pis < 0.01, torch.zeros_like(pis), pis)
        sigmas = torch.clamp(torch.exp(sigmas), min=sigma_eps)
        rhos = torch.clamp(torch.tanh(rhos), eps - 1.0, 1.0 - eps)
        es = torch.clamp(torch.sigmoid(es), eps, 1.0 - eps)
        if bias is not None:
            es = torch.where(es < 0.01, torch.zeros_like(es), es)

        return pis, mus, sigmas, rhos, es

    def sample_output(self, state, bias, rnd=None):
        """Sample the next stroke ``[batch, 3]`` from the MDN at ``state``.

        ``rnd`` optionally injects pre-generated randomness (used by the
        verification harness so the NumPy reference and this implementation draw
        identical samples):

            rnd = {'u_cat': [B], 'z1': [B], 'z2': [B], 'u_e': [B]}
        """
        pis, mus, sigmas, rhos, es = self.parse_parameters(self.gmm(state.h3), bias=bias)
        K = self.num_output
        mu1, mu2 = mus[:, :K], mus[:, K:]
        s1, s2 = sigmas[:, :K], sigmas[:, K:]
        es = es.squeeze(1)
        batch = pis.shape[0]
        bidx = torch.arange(batch, device=pis.device)

        # select a mixture component
        if rnd is None:
            k = torch.multinomial(pis, 1).squeeze(1)
        else:
            p = pis / pis.sum(dim=1, keepdim=True).clamp_min(1e-8)
            k = (torch.cumsum(p, dim=1) < rnd['u_cat'].unsqueeze(1)).sum(dim=1).clamp(max=K - 1)

        mu1k, mu2k = mu1[bidx, k], mu2[bidx, k]
        s1k, s2k = s1[bidx, k], s2[bidx, k]
        rhok = rhos[bidx, k]

        # sample the selected bivariate normal via the standard correlated-normal
        # transform (gives covariance [[s1^2, rho*s1*s2],[rho*s1*s2, s2^2]])
        if rnd is None:
            z1 = torch.randn(batch, device=pis.device)
            z2 = torch.randn(batch, device=pis.device)
            ue = torch.rand(batch, device=pis.device)
        else:
            z1, z2, ue = rnd['z1'], rnd['z2'], rnd['u_e']

        x = mu1k + s1k * z1
        y = mu2k + s2k * (rhok * z1 + torch.sqrt(torch.clamp(1 - rhok ** 2, min=0.0)) * z2)
        e = (ue < es).to(pis.dtype)
        return torch.stack([x, y, e], dim=1), es

    def termination_condition(self, state, lengths, eos):
        """Whether each sequence should stop generating.

        Mirrors the original: stop once attention has reached the final
        character *and* an end-of-stroke was emitted, or once attention has run
        past the final character.
        """
        char_idx = torch.argmax(state.phi, dim=1)
        final_char = char_idx >= (lengths - 1)
        past_final_char = char_idx >= lengths
        is_eos = eos >= 0.5
        return (final_char & is_eos) | past_final_char
