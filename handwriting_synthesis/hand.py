import os
from pathlib import Path

import numpy as np
import torch
import svgwrite

from . import drawing
from .model import load_model

_STYLES_DIR = Path(__file__).resolve().parent / 'styles'


class Hand(object):

    def __init__(self, checkpoint_path=None, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.nn = load_model(
            checkpoint_path=checkpoint_path,
            device=self.device,
            lstm_size=400,
            output_mixture_components=20,
            attention_mixture_components=10,
        )

    @staticmethod
    def _validate(lines):
        valid_char_set = set(drawing.alphabet)
        for line_num, line in enumerate(lines):
            if len(line) > 75:
                raise ValueError(
                    (
                        "Each line must be at most 75 characters. "
                        "Line {} contains {}"
                    ).format(line_num, len(line))
                )

            for char in line:
                if char not in valid_char_set:
                    raise ValueError(
                        (
                            "Invalid character {} detected in line {}. "
                            "Valid character set is {}"
                        ).format(char, line_num, valid_char_set)
                    )

    def write(self, filename, lines, biases=None, styles=None, stroke_colors=None, stroke_widths=None):
        self._validate(lines)
        strokes = self._sample(lines, biases=biases, styles=styles)
        self._draw(strokes, lines, filename, stroke_colors=stroke_colors, stroke_widths=stroke_widths)

    def strokes(self, lines, biases=None, styles=None, as_offsets=False, denoise=False, align=False):
        """Generate handwriting and return the raw stroke arrays (no SVG).

        Returns a list with one ``float32`` array of shape ``[N, 3]`` per line.
        Each row is ``(x, y, pen)`` in absolute coordinates, where ``pen`` is 1
        at the final point of a stroke (a pen lift) and 0 otherwise.  Pass
        ``as_offsets=True`` to get ``(dx, dy, pen)`` offsets instead.

        Note: the third value is a binary pen-up / end-of-stroke flag, *not* pen
        pressure.  This model is trained on the IAM online handwriting dataset,
        which records the pen trajectory and pen lifts but no pressure.

        ``denoise`` / ``align`` optionally apply the same smoothing / slant
        correction used for the SVG output (coordinate mode only).
        """
        self._validate(lines)
        sampled = self._sample(lines, biases=biases, styles=styles)
        if as_offsets:
            return sampled

        result = []
        for offsets in sampled:
            coords = drawing.offsets_to_coords(offsets)
            if denoise:
                coords = drawing.denoise(coords)
            if align:
                coords[:, :2] = drawing.align(coords[:, :2])
            result.append(coords.astype(np.float32))
        return result

    def _sample(self, lines, biases=None, styles=None):
        num_samples = len(lines)
        max_tsteps = 40*max([len(i) for i in lines])
        biases = biases if biases is not None else [0.5]*num_samples

        x_prime = np.zeros([num_samples, 1200, 3], dtype=np.float32)
        x_prime_len = np.zeros([num_samples], dtype=np.int64)
        chars = np.zeros([num_samples, 120], dtype=np.int64)
        chars_len = np.zeros([num_samples], dtype=np.int64)

        if styles is not None:
            for i, (cs, style) in enumerate(zip(lines, styles)):
                x_p = np.load(_STYLES_DIR / 'style-{}-strokes.npy'.format(style))
                c_p = np.load(_STYLES_DIR / 'style-{}-chars.npy'.format(style)).tobytes().decode('utf-8')

                c_p = str(c_p) + " " + cs
                c_p = drawing.encode_ascii(c_p)
                c_p = np.array(c_p)

                x_prime[i, :len(x_p), :] = x_p
                x_prime_len[i] = len(x_p)
                chars[i, :len(c_p)] = c_p
                chars_len[i] = len(c_p)

        else:
            for i in range(num_samples):
                encoded = drawing.encode_ascii(lines[i])
                chars[i, :len(encoded)] = encoded
                chars_len[i] = len(encoded)

        # trim padding to the widest sequences actually used
        max_c = int(chars_len.max())
        chars = chars[:, :max_c]
        device = self.device

        sample_kwargs = dict(
            chars=torch.from_numpy(chars).to(device),
            chars_len=torch.from_numpy(chars_len).to(device),
            num_samples=num_samples,
            max_tsteps=max_tsteps,
            bias=torch.tensor(np.asarray(biases, dtype=np.float32)).to(device),
        )
        if styles is not None:
            max_p = int(x_prime_len.max())
            sample_kwargs['x_prime'] = torch.from_numpy(x_prime[:, :max_p, :]).to(device)
            sample_kwargs['x_prime_len'] = torch.from_numpy(x_prime_len).to(device)

        samples = self.nn.sample(**sample_kwargs).cpu().numpy()
        samples = [sample[~np.all(sample == 0.0, axis=1)] for sample in samples]
        return samples

    def _draw(self, strokes, lines, filename, stroke_colors=None, stroke_widths=None):
        stroke_colors = stroke_colors or ['black']*len(lines)
        stroke_widths = stroke_widths or [2]*len(lines)

        line_height = 60
        view_width = 1000
        view_height = line_height*(len(strokes) + 1)

        dwg = svgwrite.Drawing(filename=filename)
        dwg.viewbox(width=view_width, height=view_height)
        dwg.add(dwg.rect(insert=(0, 0), size=(view_width, view_height), fill='white'))

        initial_coord = np.array([0, -(3*line_height / 4)])
        for offsets, line, color, width in zip(strokes, lines, stroke_colors, stroke_widths):

            if not line:
                initial_coord[1] -= line_height
                continue

            offsets[:, :2] *= 1.5
            strokes = drawing.offsets_to_coords(offsets)
            strokes = drawing.denoise(strokes)
            strokes[:, :2] = drawing.align(strokes[:, :2])

            strokes[:, 1] *= -1
            strokes[:, :2] -= strokes[:, :2].min() + initial_coord
            strokes[:, 0] += (view_width - strokes[:, 0].max()) / 2

            prev_eos = 1.0
            p = "M{},{} ".format(0, 0)
            for x, y, eos in zip(*strokes.T):
                p += '{}{},{} '.format('M' if prev_eos == 1.0 else 'L', x, y)
                prev_eos = eos
            path = svgwrite.path.Path(p)
            path = path.stroke(color=color, width=width, linecap='round').fill("none")
            dwg.add(path)

            initial_coord[1] -= line_height

        dwg.save()


def save_strokes(filename, strokes):
    """Save raw strokes (list of ``[N, 3]`` ``(x, y, pen)`` arrays) to disk.

    The format is chosen from the file extension:
      * ``.npz``  – one array per line (``arr_0``, ``arr_1``, ...)
      * ``.npy``  – a single object array holding the list of arrays
      * ``.csv``  – columns ``line,x,y,pen`` (lines concatenated)
      * ``.json`` – a list of ``[[x, y, pen], ...]`` per line
    """
    ext = os.path.splitext(filename)[1].lower()
    if ext == '.npz':
        np.savez(filename, *strokes)
    elif ext == '.npy':
        np.save(filename, np.array(strokes, dtype=object), allow_pickle=True)
    elif ext == '.csv':
        import csv
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['line', 'x', 'y', 'pen'])
            for i, line_strokes in enumerate(strokes):
                for x, y, pen in line_strokes:
                    writer.writerow([i, float(x), float(y), int(pen)])
    elif ext == '.json':
        import json
        with open(filename, 'w') as f:
            json.dump([s.tolist() for s in strokes], f)
    else:
        raise ValueError(
            "unsupported stroke format '{}'; use .npz, .npy, .csv, or .json".format(ext)
        )

