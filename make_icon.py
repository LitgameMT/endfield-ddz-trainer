# -*- coding: utf-8 -*-
"""生成应用图标 icon.ico / icon.png（256 基准，多尺寸）"""
import os
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
S = 512
img = Image.new('RGBA', (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)

# 圆角渐变底
bg = Image.new('RGBA', (S, S), (0, 0, 0, 0))
bd = ImageDraw.Draw(bg)
for y in range(S):
    t = y / (S - 1)
    r = int(28 + (52 - 28) * t)
    g = int(32 + (34 - 32) * t)
    b = int(58 + (86 - 58) * t)
    bd.line([(0, y), (S, y)], fill=(r, g, b, 255))
mask = Image.new('L', (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle([8, 8, S - 8, S - 8], radius=96, fill=255)
img.paste(bg, (0, 0), mask)

d = ImageDraw.Draw(img)
# 外圈描边
d.rounded_rectangle([8, 8, S - 8, S - 8], radius=96, outline=(120, 220, 150, 255), width=10)

def card(cx, cy, ang, w=220, h=310, fill=(250, 250, 252, 255), edge=(210, 214, 228, 255)):
    c = Image.new('RGBA', (w + 20, h + 20), (0, 0, 0, 0))
    cd = ImageDraw.Draw(c)
    cd.rounded_rectangle([10, 10, w + 10, h + 10], radius=26, fill=fill, outline=edge, width=4)
    c = c.rotate(ang, expand=True, resample=Image.BICUBIC)
    img.alpha_composite(c, (int(cx - c.width / 2), int(cy - c.height / 2)))

card(190, 270, 14, fill=(236, 240, 250, 255))     # 后面一张牌
card(300, 250, -10)                                 # 前面一张牌

# 前牌上的红色“斗”与花色
try:
    font = ImageFont.truetype(r'C:/Windows/Fonts/msyhbd.ttc', 150)
except Exception:
    font = ImageFont.load_default()
txt = '斗'
bb = d.textbbox((0, 0), txt, font=font)
tw, th = bb[2] - bb[0], bb[3] - bb[1]
# 在旋转前的前牌上大致居中（前牌中心约 (300,250)，旋转-10°）
d.text((300 - tw / 2 - bb[0], 250 - th / 2 - bb[1] - 10), txt, font=font, fill=(228, 52, 78, 255))
# 角标红桃/方块点
d.ellipse([372, 132, 398, 158], fill=(228, 52, 78, 255))
d.ellipse([196, 372, 222, 398], fill=(228, 52, 78, 255))

# 光晕
glow = Image.new('RGBA', (S, S), (0, 0, 0, 0))
gd = ImageDraw.Draw(glow)
gd.ellipse([60, 60, 200, 200], fill=(120, 220, 150, 60))
glow = glow.filter(ImageFilter.GaussianBlur(40))
img.alpha_composite(glow)

img.save(os.path.join(HERE, 'icon.png'))
sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
img.save(os.path.join(HERE, 'icon.ico'), format='ICO', sizes=sizes)
print('icon saved')
