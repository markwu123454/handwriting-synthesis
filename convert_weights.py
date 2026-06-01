"""Convert the pretrained TF1 checkpoint into a PyTorch ``state_dict``.

This is the only script that needs TensorFlow installed, and it is run once,
offline.  It reads ``checkpoints/model-17900`` with ``tf.train.load_checkpoint``
(no graph execution / no ``tf.contrib`` required) and writes
``checkpoints/model-17900.pt``.

Gate-layout conversion (TF ``LSTMCell`` -> ``torch.nn.LSTMCell``):
  * TF kernel is ``[input+hidden, 4*hidden]`` with gate order ``[i, j, f, o]``
    and a single bias; the forget gate adds ``forget_bias=1.0`` at runtime.
  * torch splits the kernel into ``weight_ih [4h, input]`` / ``weight_hh [4h, h]``
    with gate order ``[i, f, g, o]`` and two biases ``bias_ih``/``bias_hh``.
  We therefore reorder the gate blocks ``[i, j, f, o] -> [i, f, j, o]``, transpose,
  fold the ``+1`` forget bias into ``bias_ih`` and zero ``bias_hh``.
"""
import os

import numpy as np
import torch

# Importing tensorflow only for checkpoint reading.
import tensorflow as tf

LSTM_SIZE = 400


def _reorder_gates(mat):
    """Reorder the last axis from TF ``[i, j, f, o]`` to torch ``[i, f, g(=j), o]``."""
    i, j, f, o = np.split(mat, 4, axis=-1)
    return np.concatenate([i, f, j, o], axis=-1)


def convert_lstm(kernel, bias, input_dim, hidden=LSTM_SIZE, forget_bias=1.0):
    """Return torch ``(weight_ih, weight_hh, bias_ih, bias_hh)`` for one LSTMCell."""
    w_ih = kernel[:input_dim, :]           # applied to the layer input
    w_hh = kernel[input_dim:, :]           # applied to the recurrent hidden state
    w_ih = _reorder_gates(w_ih).T.copy()   # -> [4h, input]
    w_hh = _reorder_gates(w_hh).T.copy()   # -> [4h, hidden]

    i, j, f, o = np.split(bias, 4)
    bias_ih = np.concatenate([i, f + forget_bias, j, o]).copy()  # fold in forget bias
    bias_hh = np.zeros_like(bias_ih)
    return w_ih, w_hh, bias_ih, bias_hh


def main(ckpt='checkpoints/model-17900', out='checkpoints/model-17900.pt'):
    reader = tf.train.load_checkpoint(ckpt)

    def g(name):
        return reader.get_tensor(name).astype(np.float32)

    prefix = 'rnn/LSTMAttentionCell'
    sd = {}

    # three stacked LSTM cells; input dims follow the TF concatenations
    # cell1 input = [w(window=73), x(3)]              -> 76
    # cell2 input = [x(3), s1_out(400), w(73)]        -> 476
    # cell3 input = [x(3), s2_out(400), w(73)]        -> 476
    lstm_specs = [
        ('lstm1', 'lstm_cell', 76),
        ('lstm2', 'lstm_cell_1', 476),
        ('lstm3', 'lstm_cell_2', 476),
    ]
    for torch_name, tf_name, in_dim in lstm_specs:
        kernel = g(f'{prefix}/{tf_name}/kernel')
        bias = g(f'{prefix}/{tf_name}/bias')
        assert kernel.shape == (in_dim + LSTM_SIZE, 4 * LSTM_SIZE), \
            f'{tf_name} kernel {kernel.shape} != {(in_dim + LSTM_SIZE, 4 * LSTM_SIZE)}'
        w_ih, w_hh, b_ih, b_hh = convert_lstm(kernel, bias, in_dim)
        sd[f'cell.{torch_name}.weight_ih'] = torch.from_numpy(w_ih)
        sd[f'cell.{torch_name}.weight_hh'] = torch.from_numpy(w_hh)
        sd[f'cell.{torch_name}.bias_ih'] = torch.from_numpy(b_ih)
        sd[f'cell.{torch_name}.bias_hh'] = torch.from_numpy(b_hh)

    # dense layers: TF stores weights as [in, out]; torch nn.Linear wants [out, in]
    sd['cell.attention.weight'] = torch.from_numpy(g(f'{prefix}/attention/weights').T.copy())
    sd['cell.attention.bias'] = torch.from_numpy(g(f'{prefix}/attention/biases'))
    sd['cell.gmm.weight'] = torch.from_numpy(g('rnn/gmm/weights').T.copy())
    sd['cell.gmm.bias'] = torch.from_numpy(g('rnn/gmm/biases'))

    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(sd, out)
    print(f'wrote {out} with {len(sd)} tensors')
    for k, v in sd.items():
        print(f'  {k:28s} {tuple(v.shape)}')


if __name__ == '__main__':
    main()
