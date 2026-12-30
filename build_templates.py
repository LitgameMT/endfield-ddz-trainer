# -*- coding: utf-8 -*-
"""
从带标注的截图中提取识别模板（bbox 归一化字形，抗缩放/透视压扁）：
  templates/hand/<rank>/*.png   手牌角标（二值字形，28x28）
  templates/digits/<d>/*.png    计数数字（16x24）
  templates/pass_text.png       “放弃”气泡文字模板（原生尺寸）
运行后查看 templates/sheets/ 下拼图确认。
"""
import os

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TPL = os.path.join(HERE, 'templates')

HANDS = {
    'shots/seq/f_000.png': (19, ['X', '2', '2', 'A', 'A', 'Q', 'Q', 'Q', 'J', 'J', '10', '8', '7', '6', '6', '5', '5', '4', '3']),
    'shots/seq/f_020.png': (18, ['X', '2', '2', 'A', 'A', 'Q', 'Q', 'Q', 'J', 'J', '8', '7', '6', '6', '5', '5', '4', '3']),
    'shots/seq/f_056.png': (17, ['X', '2', '2', 'A', 'A', 'Q', 'Q', 'J', 'J', '8', '7', '6', '6', '5', '5', '4', '3']),
    'shots/seq/f_080.png': (12, ['X', '2', '2', 'Q', 'Q', '8', '6', '6', '5', '5', '4', '3']),
    'shots/seq/f_092.png': (11, ['2', '2', 'Q', 'Q', '8', '6', '6', '5', '5', '4', '3']),
    'shots/seq/f_119.png': (9, ['2', '2', '8', '6', '6', '5', '5', '4', '3']),
    'shots/now2.png': (9, ['X', 'Q', 'Q', 'J', '10', '6', '5', '4', '3']),
    # 视频帧（1920x1200，原生分辨率；用于补齐 K、9 模板）
    'shots/vid/v_0073.jpg': (17, ['2', '2', 'K', 'K', 'Q', 'J', '10', '10', '9', '8', '8', '6', '5', '4', '3', '3', '3']),
    'shots/vid/v_0097.jpg': (17, ['2', '2', 'K', 'K', 'Q', 'J', '10', '10', '9', '8', '8', '6', '5', '4', '3', '3', '3']),
}
COUNTS = {
    'shots/seq/f_000.png': {'left': 16, 'right': 16, 'me': 19},
    'shots/seq/f_056.png': {'left': 8, 'right': 16, 'me': 17},
    'shots/seq/f_057.png': {'left': 8, 'right': 16, 'me': 15},
    'shots/seq/f_065.png': {'left': 6, 'right': 16, 'me': 13},
    'shots/seq/f_078.png': {'left': 3, 'right': 15, 'me': 12},
    'shots/seq/f_088.png': {'left': 2, 'right': 15, 'me': 11},
    'shots/seq/f_094.png': {'left': 2, 'right': 15, 'me': 11},
    'shots/seq/f_116.png': {'left': 2, 'right': 15, 'me': 9},
    'shots/seq/f_119.png': {'left': 0, 'right': 15, 'me': 9},
    'shots/now2.png': {'left': 17, 'right': 8, 'me': 9},
}
COUNT_REGIONS = {
    'left': (215, 915, 282, 955),
    'right': (2270, 915, 2345, 955),
    'me': (1326, 1226, 1400, 1278),
}


def load_rgb(rel):
    return np.array(Image.open(os.path.join(HERE, rel)).convert('RGB'))


def hand_geom(n):
    total = min(1282, 151 + (n - 1) * 73.6)
    left = 1280 - total / 2.0
    pitch = (total - 151) / (n - 1) if n > 1 else 0
    return left, pitch


def card_tops(frame, n):
    """逐张检测手牌顶边 y（被选中的牌会抬高 ~30px，不能用整排统一值）。"""
    s = frame.shape[1] / 2560.0
    left, pitch = hand_geom(n)
    tops = []
    for i in range(n):
        x = int(round((left + i * pitch) * s))
        col = frame[int(945 * s):int(1120 * s), x + int(12 * s):x + int(34 * s)].min(axis=2)
        white = (col > 190).mean(axis=1)
        ys = np.where(white > 0.6)[0]
        tops.append(int(ys[0] + 945 * s) if len(ys) else None)
    return tops


def glyph_norm(mask, size=(28, 28)):
    ys, xs = np.where(mask > 0)
    if len(xs) < 15:
        return None
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return cv2.resize(m.astype(np.float32), size, interpolation=cv2.INTER_AREA)


def build_hand_templates():
    out_dir = os.path.join(TPL, 'hand')
    os.makedirs(out_dir, exist_ok=True)
    for d in os.listdir(out_dir):
        p = os.path.join(out_dir, d)
        if os.path.isdir(p):
            for f in os.listdir(p):
                os.remove(os.path.join(p, f))
    sheet_rows = []
    for rel, (n, ranks) in HANDS.items():
        fr = load_rgb(rel)
        s = fr.shape[1] / 2560.0
        tops = card_tops(fr, n)
        left, pitch = hand_geom(n)
        row = []
        for i, rk in enumerate(ranks):
            x = int(round((left + i * pitch) * s))
            yt = tops[i] if tops[i] else int(994 * s)
            patch = fr[yt + int(6 * s):yt + int(62 * s), x + int(6 * s):x + int(62 * s)]
            ink = (patch.min(axis=2) < 190).astype(np.float32)
            ink[:, :2] = 0
            norm = glyph_norm(ink)
            if norm is None:
                print('WARN empty glyph', rel, i, rk)
                continue
            tag = rel.split('/')[-1].split('.')[0]
            d = os.path.join(out_dir, rk)
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, '%s_%02d.png' % (tag, i)), (norm * 255).astype(np.uint8))
            row.append((rk, norm))
        sheet_rows.append((rel, row))
    sh_dir = os.path.join(TPL, 'sheets')
    os.makedirs(sh_dir, exist_ok=True)
    W, H = 28, 28
    for k, (rel, row) in enumerate(sheet_rows):
        sheet = np.full((H + 4, (W + 2) * len(row), 3), 40, np.uint8)
        for j, (rk, norm) in enumerate(row):
            t = (255 - norm * 255).astype(np.uint8)
            sheet[2:2 + H, j * (W + 2):j * (W + 2) + W] = t[:, :, None]
        cv2.imwrite(os.path.join(sh_dir, 'hand_%d.png' % k), cv2.resize(sheet, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    print('hand templates:', sum(len(r) for _, r in sheet_rows), 'ranks:', sorted(os.listdir(out_dir)))


def build_digit_templates():
    out_dir = os.path.join(TPL, 'digits')
    os.makedirs(out_dir, exist_ok=True)
    for d in os.listdir(out_dir):
        p = os.path.join(out_dir, d)
        if os.path.isdir(p):
            for f in os.listdir(p):
                os.remove(os.path.join(p, f))
    cnt = 0
    for rel, lab in COUNTS.items():
        fr = load_rgb(rel)
        for seat, val in lab.items():
            x0, y0, x1, y1 = COUNT_REGIONS[seat]
            sub = fr[y0:y1, x0:x1]
            white = (sub.min(axis=2) > 185).astype(np.uint8)
            n, la, st, ce = cv2.connectedComponentsWithStats(white, 8)
            boxes = []
            for i in range(1, n):
                x, y, w, h, a = st[i]
                if 16 <= h <= 27 and 5 <= w <= 20 and a >= 25:
                    boxes.append((x, y, w, h))
            boxes.sort()
            s = str(val)
            if len(boxes) != len(s):
                print('SKIP', rel, seat, val, 'found', len(boxes), boxes)
                continue
            for ch, (x, y, w, h) in zip(s, boxes):
                crop = white[y:y + h, x:x + w].astype(np.float32)
                norm = cv2.resize(crop, (16, 24), interpolation=cv2.INTER_AREA)
                d = os.path.join(out_dir, ch)
                os.makedirs(d, exist_ok=True)
                tag = rel.split('/')[-1].split('.')[0]
                cv2.imwrite(os.path.join(d, '%s_%s.png' % (tag, seat)), (norm * 255).astype(np.uint8))
                cnt += 1
    print('digit templates:', cnt, 'digits:', sorted(os.listdir(out_dir)))


def build_pass_template():
    fr = load_rgb('shots/seq/f_020.png')
    crop = fr[575:655, 1615:1725]
    ink = (crop.min(axis=2) > 185).astype(np.float32)
    ys, xs = np.where(ink > 0)
    m = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    cv2.imwrite(os.path.join(TPL, 'pass_text.png'), (m * 255).astype(np.uint8))
    print('pass template saved', m.shape)


if __name__ == '__main__':
    build_hand_templates()
    build_digit_templates()
    build_pass_template()
