"""Command-line interface for handwriting synthesis.

Example::

    handwriting-synthesis "hello world" -o hello.svg --style 9 --bias 0.75
"""
import argparse

from .hand import Hand


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='handwriting-synthesis',
        description='Generate handwriting as an SVG from text.',
    )
    parser.add_argument('text', nargs='+', help='line(s) of text to render (one positional arg per line)')
    parser.add_argument('-o', '--output', default='output.svg', help='output SVG path (default: output.svg)')
    parser.add_argument('-b', '--bias', type=float, default=0.75,
                        help='legibility bias; higher is neater (default: 0.75)')
    parser.add_argument('-s', '--style', type=int, default=None,
                        help='style id 0-12 to prime the writer (default: unprimed)')
    parser.add_argument('--color', default='black', help='stroke color (default: black)')
    parser.add_argument('--width', type=int, default=1, help='stroke width (default: 1)')
    args = parser.parse_args(argv)

    lines = args.text
    hand = Hand()
    hand.write(
        filename=args.output,
        lines=lines,
        biases=[args.bias] * len(lines),
        styles=[args.style] * len(lines) if args.style is not None else None,
        stroke_colors=[args.color] * len(lines),
        stroke_widths=[args.width] * len(lines),
    )
    print('wrote {}'.format(args.output))


if __name__ == '__main__':
    main()
