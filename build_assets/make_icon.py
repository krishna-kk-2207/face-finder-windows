"""Draws the Face Finder app icon (flat indigo square, white face-scan mark like the in-app logo)."""
import sys
from PIL import Image, ImageDraw

ACCENT = (79, 70, 229, 255)   # --accent (#4f46e5)
WHITE = (255, 255, 255, 255)
K = 0.80                       # mark size inside the square


def draw(n):
    s = 4 * n                       # draw big, then shrink: smooth edges
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, s - 1, s - 1], radius=int(s * 0.22), fill=ACCENT)
    u = s / 24.0
    P = lambda x, y: ((12 + (x - 12) * K) * u, (12 + (y - 12) * K) * u)
    w = max(int(2.0 * K * u), 2)
    def L(*pts):
        d.line([P(x, y) for x, y in pts], fill=WHITE, width=w, joint="curve")
        for x, y in (pts[0], pts[-1]):        # round line ends
            cx, cy = P(x, y); d.ellipse([cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2], fill=WHITE)
    # corner brackets (in-app logo: 4..20 with 3-unit arms)
    L((4, 8), (4, 4), (8, 4)); L((16, 4), (20, 4), (20, 8))
    L((20, 16), (20, 20), (16, 20)); L((8, 20), (4, 20), (4, 16))
    # head
    (x0, y0), (x1, y1) = P(9, 7.5), P(15, 13.5)
    h = w / 2  # PIL draws thick outlines inward: grow the box so the stroke is centred
    d.ellipse([x0 - h, y0 - h, x1 + h, y1 + h], outline=WHITE, width=w)
    # shoulders: arc of radius 5 through (7.5,17.5) and (16.5,17.5), centre (12, 19.68)
    (x0, y0), (x1, y1) = P(7, 14.68), P(17, 24.68)
    d.arc([x0 - h, y0 - h, x1 + h, y1 + h], start=206, end=334, fill=WHITE, width=w)
    for x, y in ((7.5, 17.5), (16.5, 17.5)):
        cx, cy = P(x, y); d.ellipse([cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2], fill=WHITE)
    return im.resize((n, n), Image.LANCZOS)


if __name__ == "__main__":
    out = sys.argv[1]
    big = draw(256)
    big.save(out, format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    big.save(out.replace(".ico", ".png"))
    print("ok", out)
