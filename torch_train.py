"""PyTorch training loop for the handwriting-synthesis model.

This ports the training side of the original ``rnn.py`` / ``tf_base_model.py``.
It is a streamlined, single-file trainer that keeps the essential algorithm and
hyperparameters of the original:

  * mixture-density negative-log-likelihood loss (``HandwritingRNN.nll``)
  * RMSProp(decay=0.9, momentum=0.9) with element-wise gradient clipping at 10
  * periodic validation and checkpointing

Note: running this requires the processed IAM dataset in ``data/processed/``
(``x.npy``, ``x_len.npy``, ``c.npy``, ``c_len.npy``), produced by
``prepare_data.py``.  The pretrained weights shipped in the repo were converted
from the original TF checkpoint via ``convert_weights.py`` – this script is only
needed to train from scratch.
"""
import os

import numpy as np
import torch

import drawing
from data_frame import DataFrame
from torch_rnn import HandwritingRNN


class DataReader(object):
    """Loads the processed IAM data and yields teacher-forcing batches.

    Mirrors ``rnn.DataReader`` (numpy/pandas only – no framework dependency).
    """

    def __init__(self, data_dir):
        data_cols = ['x', 'x_len', 'c', 'c_len']
        data = [np.load(os.path.join(data_dir, '{}.npy'.format(i))) for i in data_cols]
        self.test_df = DataFrame(columns=data_cols, data=data)
        self.train_df, self.val_df = self.test_df.train_test_split(train_size=0.95, random_state=2018)
        print('train size', len(self.train_df))
        print('val size', len(self.val_df))

    def batch_generator(self, batch_size, df, shuffle=True, num_epochs=10000):
        gen = df.batch_generator(batch_size=batch_size, shuffle=shuffle, num_epochs=num_epochs)
        for batch in gen:
            batch['x_len'] = batch['x_len'] - 1
            max_x_len = int(np.max(batch['x_len']))
            max_c_len = int(np.max(batch['c_len']))
            batch['y'] = batch['x'][:, 1:max_x_len + 1, :]
            batch['x'] = batch['x'][:, :max_x_len, :]
            batch['c'] = batch['c'][:, :max_c_len]
            yield batch


def to_tensors(batch, device):
    return (
        torch.tensor(batch['x'], dtype=torch.float32, device=device),
        torch.tensor(batch['y'], dtype=torch.float32, device=device),
        torch.tensor(batch['x_len'].astype(np.int64), device=device),
        torch.tensor(batch['c'].astype(np.int64), device=device),
        torch.tensor(batch['c_len'].astype(np.int64), device=device),
    )


def train(
    data_dir='data/processed/',
    checkpoint_dir='checkpoints',
    num_training_steps=100000,
    batch_size=32,
    learning_rate=1e-4,
    beta1_decay=0.9,
    grad_clip=10.0,
    log_interval=20,
    min_steps_to_checkpoint=2000,
    device=None,
):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    reader = DataReader(data_dir)
    model = HandwritingRNN(
        lstm_size=400, output_mixture_components=20, attention_mixture_components=10
    ).to(device)

    optimizer = torch.optim.RMSprop(
        model.parameters(), lr=learning_rate, alpha=beta1_decay, momentum=0.9
    )

    train_gen = reader.batch_generator(batch_size, reader.train_df, shuffle=True)
    val_gen = reader.batch_generator(batch_size, reader.val_df, shuffle=True)

    best_val = float('inf')
    os.makedirs(checkpoint_dir, exist_ok=True)

    for step in range(num_training_steps):
        # ---- validation ----
        model.eval()
        with torch.no_grad():
            x, y, x_len, c, c_len = to_tensors(next(val_gen), device)
            params, _ = model.forward_sequence(x, c, c_len)
            val_loss = model.nll(y, x_len, params).item()

        # ---- train step ----
        model.train()
        x, y, x_len, c, c_len = to_tensors(next(train_gen), device)
        params, _ = model.forward_sequence(x, c, c_len)
        loss = model.nll(y, x_len, params)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(model.parameters(), grad_clip)
        optimizer.step()

        if step % log_interval == 0:
            print(f'[step {step:>7}]  train {loss.item():.5f}  val {val_loss:.5f}')
            if val_loss < best_val and step > min_steps_to_checkpoint:
                best_val = val_loss
                path = os.path.join(checkpoint_dir, 'model-torch.pt')
                torch.save(model.state_dict(), path)
                print(f'    saved checkpoint -> {path} (val {best_val:.5f})')


if __name__ == '__main__':
    train()
