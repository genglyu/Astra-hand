"""Original face, back and case UV artwork. Only used in the studio rendering."""

from math import cos, pi, sin

from hand import ROOT
from PIL import Image, ImageDraw, ImageFont

WHERE = ROOT / ".cache/magic"
PAPER = "#fff7df"
RED = "#cc1838"
NAVY = "#102950"
BRASS = "#f5cb72"


def face():
    WHERE.mkdir(parents=True, exist_ok=True)
    w, h = 1270, 1778
    im = Image.new("RGB", (w, h), PAPER)
    draw = ImageDraw.Draw(im)

    def diamond(x, y, xr, yr, color):
        draw.polygon([(x, y - yr), (x + xr, y), (x, y + yr), (x - xr, y)], fill=color)

    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 191
    )
    for _ in range(2):
        draw.text((134, 139), "7", font=font, fill=RED, anchor="mm")
        diamond(136, 316, 72, 93, RED)
        im = im.transpose(Image.Transpose.ROTATE_180)
        draw = ImageDraw.Draw(im)
    draw.rounded_rectangle(
        (33, 33, w - 34, h - 34), radius=38, outline="#bd7e66", width=4
    )
    for x in (351, w - 351):
        for y in (319, h // 2, h - 319):
            diamond(x, y, 109, 157, RED)
    diamond(w // 2, 605, 109, 157, RED)
    im.save(WHERE / "ace.png")
    im = Image.new("RGB", (w, h), PAPER)
    draw = ImageDraw.Draw(im)
    for d, c in [(44, "#e4c392"), (54, PAPER), (80, "#e7c599"), (86, PAPER)]:
        draw.rounded_rectangle((d, d, w - d, h - d), radius=40, fill=c)
    for x in range(128, w - 110, 84):
        for y in range(150, h - 116, 88):
            diamond(x, y, 20, 27, "#f0d7b3")
            diamond(x, y, 14, 19, PAPER)
    for size, c in [
        (248, "#d29358"),
        (236, PAPER),
        (192, "#d29358"),
        (173, PAPER),
        (47, "#d29358"),
    ]:
        diamond(w // 2, h // 2, size, 1.55 * size, c)
    im.save(WHERE / "verso.png")
    w, h = 1312, 1828
    im = Image.new("RGB", (w, h), NAVY)
    draw = ImageDraw.Draw(im)
    for d, stroke in [(30, 8), (47, 2), (67, 3)]:
        draw.rounded_rectangle(
            (d, d, w - d, h - d), radius=24, outline=BRASS, width=stroke
        )
    for a in range(48):
        t = 2 * pi * a / 48
        rad = 436 if a % 2 else 525
        draw.line(
            [
                (w // 2 + int(x * cos(t)), h // 2 + int(1.42 * x * sin(t)))
                for x in (306, rad)
            ],
            fill="#5d7894",
            width=4,
        )
    for size, c in [
        (442, BRASS),
        (430, NAVY),
        (388, BRASS),
        (382, NAVY),
        (278, BRASS),
        (267, NAVY),
        (117, BRASS),
    ]:
        diamond(w // 2, h // 2, size, 1.55 * size, c)
    for x in (141, w - 141):
        for y in (173, h - 173):
            diamond(x, y, 35, 60, BRASS)
    for y in (310, h - 310):
        draw.line((112, y, 260, y), fill=BRASS, width=6)
        draw.line((w - 112, y, w - 260, y), fill=BRASS, width=6)
    im.save(WHERE / "case.png")


if __name__ == "__main__":
    face()
