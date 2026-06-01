"""Minimal usage example: render a few lines of handwriting to an SVG.

Install the package first, then run from the repo root::

    pip install -e .
    python examples/usage.py
"""
from handwriting_synthesis import Hand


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


if __name__ == '__main__':
    main()
