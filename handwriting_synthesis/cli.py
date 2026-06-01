"""Command-line interface for handwriting synthesis.

Examples::

    handwriting-synthesis "hello world" -o hello.svg --style 9 --bias 0.75
    handwriting-synthesis "hello world" --strokes hello.csv      # raw (x, y, pen)
"""
import argparse

from . import drawing
from .hand import Hand, save_strokes


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='handwriting-synthesis',
        description='Generate handwriting as an SVG and/or raw strokes from text.',
    )
    parser.add_argument('text', nargs='+', help='line(s) of text to render (one positional arg per line)')
    parser.add_argument('-o', '--output', default=None,
                        help='output SVG path (default: output.svg, unless only --strokes is given)')
    parser.add_argument('--strokes', default=None, metavar='PATH',
                        help='also export raw (x, y, pen) strokes to PATH (.npz / .npy / .csv / .json)')
    parser.add_argument('-b', '--bias', type=float, default=0.75,
                        help='legibility bias; higher is neater (default: 0.75)')
    parser.add_argument('-s', '--style', type=int, default=None,
                        help='style id 0-12 to prime the writer (default: unprimed)')
    parser.add_argument('--color', default='black', help='stroke color (default: black)')
    parser.add_argument('--width', type=int, default=1, help='stroke width (default: 1)')
    args = parser.parse_args(argv)

    lines = args.text
    n = len(lines)
    biases = [args.bias] * n
    styles = [args.style] * n if args.style is not None else None

    # write an SVG by default, but not if the user asked only for strokes
    svg_path = args.output
    if svg_path is None and args.strokes is None:
        svg_path = 'output.svg'

    hand = Hand()
    # sample once so the SVG and the exported strokes are the same sample
    offsets = hand.strokes(lines, biases=biases, styles=styles, as_offsets=True)

    if svg_path is not None:
        hand._draw([o.copy() for o in offsets], lines, svg_path,
                   stroke_colors=[args.color] * n, stroke_widths=[args.width] * n)
        print('wrote {}'.format(svg_path))

    if args.strokes is not None:
        coords = [drawing.offsets_to_coords(o) for o in offsets]
        save_strokes(args.strokes, coords)
        print('wrote {}'.format(args.strokes))


if __name__ == '__main__':
    main()
