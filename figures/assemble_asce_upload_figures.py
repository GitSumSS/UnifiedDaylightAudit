from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path('/mnt/data/figurefix/UnifiedDaylightAudit')
SRC = ROOT / 'figures' / 'final_figures'
OUT = Path('/mnt/data/ASCE_JAE_Figure_PNG_Black_White_Corrected')
OUT.mkdir(parents=True, exist_ok=True)

# Use a stable publication width. Composite source panels are scaled proportionally,
# with a dedicated panel-letter gutter so panel markers never cover plotted content.
PANEL_W = 2440
OUTER_W = 2600
SIDE = (OUTER_W - PANEL_W) // 2
HEADER_H = 84
GAP = 26
FONT_PATH = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
try:
    FONT = ImageFont.truetype(FONT_PATH, 56)
except OSError:
    FONT = ImageFont.load_default()

def gray(src_path):
    im = Image.open(src_path).convert('L')
    # Standardize a true white canvas without changing the relative grayscale encoding.
    return ImageOps.autocontrast(im, cutoff=0)

def single(src_name, dest_name):
    im = gray(SRC / src_name)
    im.save(OUT / dest_name, dpi=(300, 300), optimize=True)

def composite(files, dest_name):
    panels = [gray(SRC / f) for f in files]
    scaled = []
    for im in panels:
        h = round(im.height * PANEL_W / im.width)
        scaled.append(im.resize((PANEL_W, h), Image.Resampling.LANCZOS))
    total_h = sum(im.height + HEADER_H for im in scaled) + GAP * (len(scaled)-1) + 2*24
    canvas = Image.new('L', (OUTER_W, total_h), 255)
    draw = ImageDraw.Draw(canvas)
    y = 24
    for i, im in enumerate(scaled):
        draw.text((SIDE, y + 8), chr(ord('A') + i), font=FONT, fill=0)
        y += HEADER_H
        canvas.paste(im, (SIDE, y))
        y += im.height
        if i < len(scaled)-1:
            # Thin neutral separator; it does not encode data.
            draw.line((SIDE, y + GAP//2, OUTER_W-SIDE, y + GAP//2), fill=170, width=2)
            y += GAP
    canvas.save(OUT / dest_name, dpi=(300, 300), optimize=True)

single('figure_1_office_geometry.png', 'Figure_1.png')
single('figure_2_audit_workflow.png', 'Figure_2.png')
composite(['figure_3_static_audit.png','figure_4_factor_attribution.png','figure_5_declaration_search.png'], 'Figure_3.png')
composite(['figure_6_controller_comparison.png','figure_7_resolution_sensitivity.png'], 'Figure_4.png')
single('figure_8_radiance_benchmark.png', 'Figure_5.png')
single('figure_9_evalglare_benchmark.png', 'Figure_6.png')

for p in sorted(OUT.glob('*.png')):
    im = Image.open(p)
    print(p.name, im.size, im.mode, im.info.get('dpi'))
