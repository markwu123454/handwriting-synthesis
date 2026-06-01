from demo import Hand

hand = Hand()
hand.write(
    filename='output.svg',
    lines=["Hello, this is a test"],
    biases=[0.75],
    styles=[9],
    stroke_colors=['black'],
    stroke_widths=[1]
)
print("Done — open output.svg")
