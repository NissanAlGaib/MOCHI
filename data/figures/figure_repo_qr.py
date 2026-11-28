"""QR code of the MOCHI source code repository, for Appendix E (Relevant Source Code).

    python data/figures/figure_repo_qr.py

Writes data/figures/appendix_e_repo_qr.png. The encoder is written out here (ISO/IEC 18004: byte mode, version 3,
error correction level M, the mask with the lowest penalty), so the manuscript build needs no QR package. The
picture is then read back with OpenCV's QR decoder, and the script fails unless it decodes to the repository URL.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

URL = "https://github.com/NissanAlGaib/MOCHI"
OUT = Path(__file__).resolve().parent / "appendix_e_repo_qr.png"

VERSION, SIZE = 3, 29                 # version 3: 29 x 29 modules
DATA_CW, ECC_CW = 44, 26              # level M, version 3: one block of 44 data + 26 error correction codewords
ALIGN = [6, 22]                       # alignment pattern centres for version 3
ECL_BITS = 0                          # level M in the format information
SCALE, QUIET = 12, 4                  # pixels per module; light border of four modules


def gf_mul(x: int, y: int) -> int:
    z = 0
    for i in reversed(range(8)):
        z = (z << 1) ^ ((z >> 7) * 0x11D)
        z ^= ((y >> i) & 1) * x
    return z


def rs_ecc(data: list[int], degree: int) -> list[int]:
    div = [0] * (degree - 1) + [1]
    root = 1
    for _ in range(degree):
        for j in range(degree):
            div[j] = gf_mul(div[j], root)
            if j + 1 < degree:
                div[j] ^= div[j + 1]
        root = gf_mul(root, 0x02)
    rem = [0] * degree
    for b in data:
        f = b ^ rem.pop(0)
        rem.append(0)
        for i, c in enumerate(div):
            rem[i] ^= gf_mul(c, f)
    return rem


def codewords(text: str) -> list[int]:
    raw = text.encode("utf-8")
    bits = "0100" + f"{len(raw):08b}" + "".join(f"{b:08b}" for b in raw)
    cap = DATA_CW * 8
    assert len(bits) <= cap, "URL too long for version 3-M"
    bits += "0" * min(4, cap - len(bits))
    bits += "0" * (-len(bits) % 8)
    data = [int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)]
    pad = 0xEC
    while len(data) < DATA_CW:
        data.append(pad)
        pad ^= 0xEC ^ 0x11
    return data + rs_ecc(data, ECC_CW)


class Grid:
    def __init__(self):
        self.m = [[False] * SIZE for _ in range(SIZE)]
        self.fn = [[False] * SIZE for _ in range(SIZE)]

    def set_fn(self, x, y, dark):
        self.m[y][x] = dark
        self.fn[y][x] = True

    def functions(self):
        for i in range(SIZE):
            self.set_fn(6, i, i % 2 == 0)
            self.set_fn(i, 6, i % 2 == 0)
        for cx, cy in ((3, 3), (SIZE - 4, 3), (3, SIZE - 4)):
            for dy in range(-4, 5):
                for dx in range(-4, 5):
                    x, y = cx + dx, cy + dy
                    if 0 <= x < SIZE and 0 <= y < SIZE:
                        self.set_fn(x, y, max(abs(dx), abs(dy)) not in (2, 4))
        last = len(ALIGN) - 1
        for i, ax in enumerate(ALIGN):
            for j, ay in enumerate(ALIGN):
                if (i, j) in ((0, 0), (0, last), (last, 0)):
                    continue                      # these sit on the finder patterns
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        self.set_fn(ax + dx, ay + dy, max(abs(dx), abs(dy)) != 1)
        self.format_bits(0)                       # reserves the format areas

    def format_bits(self, mask):
        data = ECL_BITS << 3 | mask
        rem = data
        for _ in range(10):
            rem = (rem << 1) ^ ((rem >> 9) * 0x537)
        bits = (data << 10 | rem) ^ 0x5412
        bit = lambda i: (bits >> i) & 1 == 1      # noqa: E731
        for i in range(6):
            self.set_fn(8, i, bit(i))
        self.set_fn(8, 7, bit(6))
        self.set_fn(8, 8, bit(7))
        self.set_fn(7, 8, bit(8))
        for i in range(9, 15):
            self.set_fn(14 - i, 8, bit(i))
        for i in range(8):
            self.set_fn(SIZE - 1 - i, 8, bit(i))
        for i in range(8, 15):
            self.set_fn(8, SIZE - 15 + i, bit(i))
        self.set_fn(8, SIZE - 8, True)            # the dark module

    def place(self, cws):
        i, total = 0, len(cws) * 8
        right = SIZE - 1
        while right >= 1:
            if right == 6:
                right = 5
            for vert in range(SIZE):
                for j in range(2):
                    x = right - j
                    upward = ((right + 1) & 2) == 0
                    y = SIZE - 1 - vert if upward else vert
                    if not self.fn[y][x] and i < total:
                        self.m[y][x] = (cws[i >> 3] >> (7 - (i & 7))) & 1 == 1
                        i += 1
            right -= 2
        assert i == total


MASKS = [
    lambda x, y: (x + y) % 2 == 0,
    lambda x, y: y % 2 == 0,
    lambda x, y: x % 3 == 0,
    lambda x, y: (x + y) % 3 == 0,
    lambda x, y: (x // 3 + y // 2) % 2 == 0,
    lambda x, y: x * y % 2 + x * y % 3 == 0,
    lambda x, y: (x * y % 2 + x * y % 3) % 2 == 0,
    lambda x, y: ((x + y) % 2 + x * y % 3) % 2 == 0,
]


def masked(g: Grid, k: int) -> list[list[bool]]:
    out = [row[:] for row in g.m]
    for y in range(SIZE):
        for x in range(SIZE):
            if not g.fn[y][x] and MASKS[k](x, y):
                out[y][x] = not out[y][x]
    return out


def penalty(m: list[list[bool]]) -> int:
    score = 0
    lines = m + [list(col) for col in zip(*m)]
    for line in lines:                            # rule 1: runs of five or more
        run = 1
        for a, b in zip(line, line[1:]):
            if a == b:
                run += 1
            else:
                score += run - 2 if run >= 5 else 0
                run = 1
        score += run - 2 if run >= 5 else 0
        s = "".join("1" if v else "0" for v in line)  # rule 3: finder-like patterns
        score += 40 * sum(s.startswith(p, i) for p in ("10111010000", "00001011101") for i in range(len(s)))
    for y in range(SIZE - 1):                     # rule 2: 2 x 2 blocks
        for x in range(SIZE - 1):
            if m[y][x] == m[y][x + 1] == m[y + 1][x] == m[y + 1][x + 1]:
                score += 3
    dark = sum(map(sum, m)) * 100 // (SIZE * SIZE)  # rule 4: balance of dark and light
    return score + 10 * (abs(dark - 50) // 5)


def build(text: str) -> list[list[bool]]:
    g = Grid()
    g.functions()
    g.place(codewords(text))
    best = None
    for k in range(8):
        g.format_bits(k)
        m = masked(g, k)
        p = penalty(m)
        if best is None or p < best[0]:
            best = (p, m)
    return best[1]


def render(m: list[list[bool]], path: Path) -> None:
    n = (SIZE + 2 * QUIET) * SCALE
    img = Image.new("1", (n, n), 1)
    px = img.load()
    for y in range(SIZE):
        for x in range(SIZE):
            if m[y][x]:
                for dy in range(SCALE):
                    for dx in range(SCALE):
                        px[(x + QUIET) * SCALE + dx, (y + QUIET) * SCALE + dy] = 0
    img.save(path, dpi=(300, 300))


def check(path: Path) -> None:
    import cv2                                    # read the picture back as a phone would
    text, _, _ = cv2.QRCodeDetector().detectAndDecode(cv2.imread(str(path)))
    assert text == URL, f"QR code decodes to {text!r}, not {URL!r}"


if __name__ == "__main__":
    render(build(URL), OUT)
    check(OUT)
    print(f"QR code of {URL}: {OUT.name} (decoded back and checked)")
