#!/usr/bin/env python3
"""Synthetic test images for the vision path. usage: gen_images.py OUTDIR"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
F = "/usr/share/fonts/truetype/dejavu/"

# 1. shapes + readable text, 640x320 (128 image tokens)
im = Image.new("RGB", (640, 320), (245, 240, 225))
d = ImageDraw.Draw(im)
d.rectangle([20, 20, 619, 299], outline=(30, 60, 160), width=8)
d.ellipse([60, 80, 220, 240], fill=(220, 40, 40))
d.polygon([(300, 240), (380, 80), (460, 240)], fill=(40, 160, 60))
d.rectangle([500, 100, 590, 220], fill=(250, 200, 0))
d.text((60, 250), "ORIN 2048", font=ImageFont.truetype(F + "DejaVuSans-Bold.ttf", 36), fill=(0, 0, 0))
im.save(out / "shapes.png")

# 2. screenshot-like: a terminal window with an error message, 1000x600
im = Image.new("RGB", (1000, 600), (200, 200, 205))
d = ImageDraw.Draw(im)
d.rectangle([40, 30, 960, 570], fill=(30, 30, 36), outline=(90, 90, 100), width=2)
d.rectangle([40, 30, 960, 64], fill=(60, 60, 70))
for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
    d.ellipse([56 + i * 26, 40, 72 + i * 26, 56], fill=c)
d.text((420, 38), "build.log - bash", font=ImageFont.truetype(F + "DejaVuSans.ttf", 18), fill=(220, 220, 220))
mono = ImageFont.truetype(F + "DejaVuSansMono.ttf", 22)
lines = [
    ("$ make -j6", (180, 220, 180)),
    ("nvcc -O3 -arch=sm_87 -c engine/orinfer.cu", (200, 200, 200)),
    ("engine/vision.cu(212): error: identifier \"tile_k\"", (255, 110, 110)),
    ("    is undefined", (255, 110, 110)),
    ("1 error detected in the compilation of", (200, 200, 200)),
    ("\"engine/vision.cu\".", (200, 200, 200)),
    ("make: *** [Makefile:9: build/vision.o] Error 2", (255, 200, 90)),
    ("$ _", (180, 220, 180)),
]
for i, (s, c) in enumerate(lines):
    d.text((64, 84 + i * 40), s, font=mono, fill=c)
im.save(out / "terminal.png")

# 3. a second small synthetic image for the two-image prompt: a bar chart, 480x360
im = Image.new("RGB", (480, 360), (255, 255, 255))
d = ImageDraw.Draw(im)
f = ImageFont.truetype(F + "DejaVuSans.ttf", 18)
d.text((150, 12), "Fruit sold per day", font=f, fill=(0, 0, 0))
d.line([60, 320, 450, 320], fill=(0, 0, 0), width=2); d.line([60, 50, 60, 320], fill=(0, 0, 0), width=2)
for i, (name, v, c) in enumerate([("apples", 120, (200, 50, 50)), ("pears", 200, (120, 180, 60)), ("plums", 80, (110, 60, 160))]):
    x = 100 + i * 120
    d.rectangle([x, 320 - v, x + 70, 320], fill=c)
    d.text((x + 5, 326), name, font=f, fill=(0, 0, 0))
    d.text((x + 18, 296 - v), str(v), font=f, fill=(0, 0, 0))
im.save(out / "chart.png")
print("ok")
