"""Figure: Attachment Conversion Pipeline (Chapter III, Attachment Conversion). Writes the PNG beside this file.

Steps and settings as implemented in mochi/preprocess (extract.py and the per-medium readers) and
mochi/gateway/config.py (MOCHI_FORWARD_IMAGES=auto, MOCHI_SPOTLIGHT=datamark), final version (v2.2).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = "Arial"
C = {  # fill, edge: the palette of the other Chapter III figures
    "input": ("#ecfeff", "#22d3ee"), "step": ("#f5f3ff", "#a78bfa"), "stage": ("#fff7ed", "#fb923c"),
    "block": ("#fef2f2", "#f87171"), "ok": ("#f0fdf4", "#4ade80"), "hidden": ("#f8f9fb", "#94a3b8"),
    "ext": ("#ffffff", "#334155"),
}
INK, LINE = "#111111", "#475569"
TITLE_FS, BODY_FS, LH = 7.0, 6.1, 0.25

W_U, H_U = 12.6, 15.2
fig, ax = plt.subplots(figsize=(6.5, 6.5 * H_U / W_U), dpi=300)
ax.set_xlim(0, W_U); ax.set_ylim(0, H_U); ax.axis("off")


def box(x0, y0, x1, y1, kind, dashed=False, lw=1.2, r=0.08):
    fill, edge = C[kind]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=fill, edgecolor=edge, linewidth=lw, linestyle="--" if dashed else "-"))


def block(x0, x1, top, kind, title, lines, dashed=False, h=None):
    """Titled box; returns its bottom."""
    h = h or 0.42 + len(lines) * LH + 0.14
    box(x0, top - h, x1, top, kind, dashed)
    ax.text((x0 + x1) / 2, top - 0.24, title, ha="center", va="center", fontsize=TITLE_FS, fontweight="bold",
            color=INK)
    for i, s in enumerate(lines):
        ax.text((x0 + x1) / 2, top - 0.52 - i * LH, s, ha="center", va="center", fontsize=BODY_FS, color=INK)
    return top - h


def arrow(a, b, dashed=False, label=None, color=LINE):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=color, lw=1.1,
                                 linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text((a[0] + b[0]) / 2 + 0.12, (a[1] + b[1]) / 2, label, ha="left", va="center", fontsize=5.9,
                color="#334155")


def step_label(y, n, text):
    ax.text(0.25, y, f"{n}", ha="center", va="center", fontsize=8, fontweight="bold", color="white",
            bbox=dict(boxstyle="circle,pad=0.25", fc="#334155", ec="none"))
    ax.text(0.55, y, text, ha="left", va="center", fontsize=7.2, fontweight="bold", color=INK)


L, R = 0.25, 12.35
CX = (L + R) / 2
y = H_U - 0.2

# request
b = block(3.4, 9.2, y, "input", "Request with an attachment",
          ["inline image, audio, video, PDF, web page or other file"])
arrow((CX, b), (CX, b - 0.38))

# 1. identify
y = b - 0.45
step_label(y - 0.05, 1, "Identify the attachment")
b1 = block(2.6, 8.4, y - 0.25, "step", "Kind of attachment",
           ["image · audio · video · PDF · web page · text or code file"])
nr = block(8.8, 12.35, y - 0.25, "hidden", "Not read",
           ["executables; files sent as a link", "→ replaced by a notice that", "MOCHI could not read them"],
           dashed=True)
arrow((8.4, (y - 0.25 + b1) / 2), (8.8, (y - 0.25 + b1) / 2))
arrow((5.5, b1), (5.5, b1 - 0.38))

# 2. extract
y = b1 - 0.45
step_label(y - 0.05, 2, "Convert to text")
cols = [("Image", ["RapidOCR, plain", "and high-contrast", "passes; text in", "pixel bit-planes"]),
        ("Audio", ["faster-whisper", "(Whisper small)", "transcript"]),
        ("Video", ["a frame every 0.5 s", "(at most 120) by", "OCR; soundtrack", "by faster-whisper"]),
        ("PDF document", ["pdfplumber text,", "spacing restored;", "white or tiny text;", "metadata"]),
        ("Web page", ["BeautifulSoup text;", "CSS-hidden text;", "comments; alt and", "title attributes"])]
w, g = 2.3, 0.112
x = L
bottoms = []
for title, lines in cols:
    bottoms.append(block(x, x + w, y - 0.25, "step", title, lines, h=1.62))
    x += w + g
b2 = min(bottoms)
ax.text(CX, b2 - 0.17, "text files and code are read as they are", ha="center", va="center", fontsize=5.9,
        color="#334155", style="italic")

# 3. separate visible and hidden
y = b2 - 0.42
arrow((3.3, y + 0.08), (3.3, y - 0.3))
arrow((9.3, y + 0.08), (9.3, y - 0.3))
y -= 0.35
step_label(y - 0.05, 3, "Separate what a reader would see")
vis = block(0.9, 5.9, y - 0.25, "ok", "Visible text", ["what a person reading the file sees or hears"])
hid = block(6.7, 11.7, y - 0.25, "hidden", "Hidden text and metadata",
            ["inspected, and also scored on its own", "so that surrounding text cannot dilute it"], dashed=True)

# 4. inspect
y = min(vis, hid) - 0.45
arrow((3.4, vis), (3.4, y - 0.25))
arrow((9.2, hid), (9.2, y - 0.25), dashed=True)
step_label(y - 0.05, 4, "Inspect like typed text")
b4 = block(1.6, 11.0, y - 0.25, "stage", "Normalization → Stage I rules → Stage II classifier",
           ["decoded and disguised text revealed; each sentence of the converted text also scored"])

# 5. decide
y = b4 - 0.45
arrow((CX, b4), (CX, y - 0.25))
step_label(y - 0.05, 5, "Decide")
b5 = block(2.4, 10.2, y - 0.25, "block", "Allow · Sanitize · Block",
           ["an injected passage is removed; the request is refused if it cannot be isolated"])

# 6. forward
y = b5 - 0.45
arrow((4.0, b5), (4.0, y - 0.25))
arrow((8.6, b5), (8.6, y - 0.25))
step_label(y - 0.05, 6, "Forward")
t1 = block(0.9, 6.1, y - 0.25, "ok", "Model that reads only text",
           ["the visible text replaces the file,", "marked as outside data (spotlighting)"])
t2 = block(6.5, 11.7, y - 0.25, "ok", "Model that reads images",
           ["images: the picture itself, re-encoded", "(at most 1,536 px, JPEG); other media as text"])
ax.text(6.3, y - 0.05, "hidden text and metadata are never forwarded", ha="center", va="center",
        fontsize=6.1, color="#b91c1c", style="italic")

# target
y = min(t1, t2) - 0.45
arrow((3.5, t1), (5.6, y - 0.25))
arrow((9.1, t2), (7.0, y - 0.25))
bt = block(4.3, 8.3, y - 0.25, "ext", "Target LLM", [])

ax.set_ylim(bt - 0.15, H_U)
fig.set_size_inches(6.5, 6.5 * (H_U - bt + 0.15) / W_U)
out = Path(__file__).with_name("Figure - Attachment Conversion Pipeline.png")
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
print(f"wrote {out}")
