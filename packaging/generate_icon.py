"""
Generates the placeholder app icon (a stylized green leaf) and exports it
as .png, .icns (macOS), and .ico (Windows).

Run once (`python packaging/generate_icon.py`) whenever the source design
changes — the PyInstaller spec references the generated .icns/.ico files
directly rather than regenerating them on every build. Swap in real
branding later by replacing these three output files with your own artwork
under the same filenames; nothing else needs to change.
"""
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

OUT_DIR = Path(__file__).resolve().parent
SIZE = 1024

BG_COLOR = (34, 118, 61, 255)       # dark green, matches the GUI's CTk 'green' theme
LEAF_COLOR = (167, 224, 130, 255)   # light green
VEIN_COLOR = (34, 118, 61, 255)


def draw_icon() -> Image.Image:
    """Draw the leaf icon at high resolution for crisp downscaling."""
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    margin = int(SIZE * 0.04)
    radius = int(SIZE * 0.22)
    draw.rounded_rectangle([margin, margin, SIZE - margin, SIZE - margin], radius=radius, fill=BG_COLOR)

    # Leaf shape: the intersection of two overlapping circles (a classic
    # "vesica piscis" leaf silhouette), via ImageChops.multiply of two masks.
    cx, cy = SIZE // 2, int(SIZE * 0.50)
    r = int(SIZE * 0.30)
    offset = int(r * 0.62)

    mask_a = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(mask_a).ellipse([cx - offset - r, cy - r, cx - offset + r, cy + r], fill=255)
    mask_b = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(mask_b).ellipse([cx + offset - r, cy - r, cx + offset + r, cy + r], fill=255)
    leaf_mask = ImageChops.multiply(mask_a, mask_b)

    leaf_layer = Image.new("RGBA", (SIZE, SIZE), LEAF_COLOR)
    img.paste(leaf_layer, (0, 0), leaf_mask)

    # Central vein + a short stem
    draw = ImageDraw.Draw(img)
    vein_top = (cx, cy - int(r * 0.85))
    vein_bottom = (cx, cy + int(r * 0.85))
    draw.line([vein_top, vein_bottom], fill=VEIN_COLOR, width=int(SIZE * 0.012))
    stem_bottom = (cx, int(SIZE * 0.84))
    draw.line([vein_bottom, stem_bottom], fill=VEIN_COLOR, width=int(SIZE * 0.02))

    return img


def main():
    icon = draw_icon()

    png_path = OUT_DIR / "icon_source.png"
    icon.save(png_path)
    print(f"wrote {png_path}")

    icns_path = OUT_DIR / "app_icon.icns"
    icon.save(icns_path)
    print(f"wrote {icns_path}")

    ico_path = OUT_DIR / "app_icon.ico"
    icon.save(ico_path, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"wrote {ico_path}")


if __name__ == "__main__":
    main()
