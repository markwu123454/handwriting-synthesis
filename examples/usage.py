"""Minimal usage example: render a few lines of handwriting to an SVG.

Install the package first, then run from the repo root::

    pip install -e .
    python examples/usage.py
"""
from handwriting_synthesis import Hand, save_strokes


def main():
    hand = Hand()

    lines = [
        "Handwriting synthesis in PyTorch",
        "powered by a recurrent neural network",
        "with a Gaussian attention window",
    ]
    biases = [0.75 for _ in lines]
    styles = [9 for _ in lines]
    stroke_colors = ['black', 'blue', 'green']
    stroke_widths = [1, 2, 1]

    hand.write(
        filename='usage_demo.svg',
        lines=lines,
        biases=biases,
        styles=styles,
        stroke_colors=stroke_colors,
        stroke_widths=stroke_widths,
    )
    print('wrote usage_demo.svg')

    # raw strokes: a list of [N, 3] arrays, each row (x, y, pen)
    # (pen is a binary pen-lift / end-of-stroke flag, not pressure)
    strokes = hand.strokes(lines, biases=biases, styles=styles)
    save_strokes('usage_strokes.npz', strokes)
    print('wrote usage_strokes.npz  ({} lines, line 0 has shape {})'.format(
        len(strokes), strokes[0].shape))


if __name__ == '__main__':
    main()
