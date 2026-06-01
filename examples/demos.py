"""Reproduce the demonstration figures from the README.

Generates the all_star / downtown / give_up samples using style priming and the
bundled lyric data, demonstrating fixed/varying bias and style.  Run from the
repo root after installing the package::

    python examples/demos.py
"""
import numpy as np

from handwriting_synthesis import Hand
from handwriting_synthesis import lyrics


def main():
    hand = Hand()

    # demo 1 - fixed bias, fixed style
    lines = lyrics.all_star.split('\n')
    hand.write('all_star.svg', lines=lines,
               biases=[0.75] * len(lines), styles=[12] * len(lines))

    # demo 2 - fixed bias, varying style (one style per verse)
    lines = lyrics.downtown.split('\n')
    styles = np.cumsum(np.array([len(i) for i in lines]) == 0).astype(int)
    hand.write('downtown.svg', lines=lines,
               biases=[0.75] * len(lines), styles=styles)

    # demo 3 - varying bias, fixed style
    lines = lyrics.give_up.split('\n')
    biases = 0.2 * np.flip(np.cumsum([len(i) == 0 for i in lines]), 0)
    hand.write('give_up.svg', lines=lines,
               biases=biases, styles=[7] * len(lines))

    print('wrote all_star.svg, downtown.svg, give_up.svg')


if __name__ == '__main__':
    main()
