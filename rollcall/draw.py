"""Drawing results on photos."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

GREEN, YELLOW, AMBER, RED = "#4F7D32", "#FFD16A", "#F5B52E", "#D9361E"
STATUS_COLORS = {"match": GREEN, "check": AMBER, "unknown": RED}


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def fit(draw, text, font, max_width):
    """Shortens a label with an ellipsis so it is not much wider than its face box."""
    if draw.textlength(text, font=font) <= max_width:
        return text
    while len(text) > 1 and draw.textlength(text + "…", font=font) > max_width:
        text = text[:-1]
    return text.rstrip() + "…"


def annotate(rgb, faces, labels, colors, max_side=1400):
    """Boxes and labels on a copy of the photo, scaled down to max_side for display."""
    img = Image.fromarray(rgb)
    scale = min(1.0, max_side / max(img.size))
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    width = max(2, round(max(img.size) / 400))
    font = _font(max(12, round(max(img.size) / 55)))
    for face, label, color in zip(faces, labels, colors):
        x, y, w, h = (v * scale for v in face.box)
        draw.rectangle([x, y, x + w, y + h], outline=color, width=width)
        if label:
            label = fit(draw, label, font, max(w * 1.3, 40))
            l, t, r, b = draw.textbbox((0, 0), label, font=font)
            tw, th = r - l, b - t
            ty = y - th - 2 * width - 4 if y - th - 2 * width - 4 > 0 else y + h + 2
            draw.rectangle([x, ty, x + tw + 2 * width + 4, ty + th + 2 * width + 4], fill=color)
            ink = "#2b2b2b" if color in (AMBER, YELLOW) else "white"  # dark text on light labels
            draw.text((x + width + 2 - l, ty + width + 2 - t), label, fill=ink, font=font)
    return np.asarray(img)


def thumbnail(crop, size=96):
    return np.asarray(Image.fromarray(crop).resize((size, size), Image.LANCZOS))
