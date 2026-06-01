"""Handwriting synthesis in PyTorch.

Implementation of the handwriting-synthesis experiments from Alex Graves'
*Generating Sequences with Recurrent Neural Networks*
(https://arxiv.org/abs/1308.0850).

Basic usage::

    from handwriting_synthesis import Hand

    hand = Hand()
    hand.write(filename='output.svg', lines=['hello world'], biases=[0.75])
"""
from .hand import Hand, save_strokes

__all__ = ['Hand', 'save_strokes']
__version__ = '1.0.0'
