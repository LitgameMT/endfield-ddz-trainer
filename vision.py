# -*- coding: utf-8 -*-
"""
终末地斗地主 —— 屏幕识别模块（纯截屏分析，不碰游戏进程）

一帧 = RGB ndarray（基准分辨率 2560x1600；其他分辨率按宽度比例自动缩放坐标）。
observe(frame) 返回：
{
  'in_game': bool,
  'badges': {'me': 'landlord'|'farmer'|None, 'left':..., 'right':...},
  'counts': {'me': int|None, 'left':..., 'right':...},
  'hand': {'n': int, 'ranks': [...], 'scores': [...], 'ok': bool},
  'bottom3': {'ranks': [...], 'scores': [...], 'hidden': bool},
  'zones': {'left': ZoneState, 'right': ZoneState, 'me': ZoneState},
}
ZoneState = {'state': 'empty'|'cards'|'pass'|'timer', 'ranks': [...], 'scores': [...], 'box': (x,y,w,h)}
牌面文本：'3'..'10','J','Q','K','A','2','X'(小王),'D'(大王)
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPL_DIR = os.path.join(HERE, 'templates')

BASE_W, BASE_H = 2560, 1600

BADGE_POINTS = {'me': (1210, 1251), 'left': (491, 908), 'right': (2068, 908)}
# 张数数字区域要同时兼容两种牌桌布局：
#  - 训练/人机（“环塔商会的萝卜”那类）：左家数字在 x≈225~265，右家在 x≈2295~2328
#  - 真人对局（“故事就#2159”带 # 编号）：左右名牌整体错位，左家在 x≈270~305，右家在 x≈2255~2292
# 放宽窗口后统一覆盖（窗口内除数字外只有白色 “M”牌图标，高度 30px 会被 h/(24s)<=1.15 的过滤挡掉）。
COUNT_REGIONS = {
    'left': (220, 913, 313, 956),
    'right': (2240, 913, 2345, 956),
    'me': (1260, 1224, 1420, 1284),
}
BOTTOM3_BOXES = [(1156, 93, 117, 165), (1292, 93, 117, 165), (1428, 93, 117, 165)]
ZONE_REGIONS = {
    'left': (740, 540, 1300, 750),
    'right': (1260, 540, 1820, 750),
    'me': (950, 760, 1610, 960),
}
BANNER_ROI = (700, 640, 1650, 800)   # 阶段转场横幅标题所在区域（基准 2560x1600）

PASS_SEARCH = {
    'left': (640, 555, 1280, 690),
    'right': (1280, 555, 1960, 690),
    'me': (1000, 760, 1560, 960),
}
SIDE_CARD = dict(w=119, h=117, pitch=48, single_w=119)
MY_CARD = dict(w=108, h=136, pitch=64, single_w=108)

_TPL = None


def _norm_ink(mask, size=(28, 28)):
    """裁到墨迹外接框再缩放到固定尺寸。用“有效行/列”（墨迹>=2 像素）定框，
    避免边上 1~2 像素的闪点/压缩噪点把外接框撑大、把字形挤扁。"""
    ys, xs = np.where(mask > 0)
    if len(xs) < 12:
        return None
    col = (mask > 0).sum(axis=0)
    row = (mask > 0).sum(axis=1)
    xv = np.where(col >= 2)[0]
    yv = np.where(row >= 2)[0]
    if len(xv) < 2 or len(yv) < 2:
        return None
    x0, x1 = int(xv.min()), int(xv.max())
    y0, y1 = int(yv.min()), int(yv.max())
    m = mask[y0:y1 + 1, x0:x1 + 1]
    return cv2.resize(m.astype(np.float32), size, interpolation=cv2.INTER_AREA)


def _glyph_mask(patch, top_limit=12.0, bottom_limit=None, strip_filter=True):
    """只保留从顶部开始的字形连通域（排除下方花色/边框阴影、边角闪点）。
    bottom_limit：连通域底边（y+h）上限；与下方花色/邻牌边线粘在一起的杂讯块会一直延伸到
    牌底（>36px），用它能剔除；正常字形高度约 28~31px。
    strip_filter：剔除“细高竖条”（邻牌边缘/阴影）。底牌是独立大卡、没有邻牌遮挡，
    且大号字体的数字 “1”（约 11x44）会被误当竖条删掉导致 “10” 只剩 “0” 认成 Q，
    所以底牌读取时传 False。"""
    ink = (patch.min(axis=2) < 150).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if bottom_limit is not None and (y + h) > bottom_limit:
            continue
        if y <= top_limit and a >= 5 and w >= 0.15 * h and h >= 8:
            # 细高竖条（宽<=12 且 高>=33）是邻牌边缘/阴影造成的杂讯，不是字形
            # （手牌/出牌区字形“1”约 12x29，高度不到 33，不会被误删）
            if strip_filter and w <= 12 and h >= 33:
                continue
            comps.append((i, a))
    out = np.zeros(ink.shape, np.float32)
    if not comps:
        return out
    max_a = max(a for _, a in comps)
    for i, a in comps:
        # 碎杂讯（邻牌边条/压缩噪点）面积远小于主字形；"10" 的 1/0 面积比约 0.45 以上，不会被误删
        if a < 0.20 * max_a and len(comps) > 1:
            continue
        out[lab == i] = 1.0
    return out


def _joker_kind(frame, x0, y0, x1, y1):
    """竖排 JOKER 字母识别：大小王左侧是 5 个等高的字母段；普通牌是 字形(1~2段)+花色(1段)。
    统计“足够长的墨迹行段”数量：>=4 段判为王。返回 'X'(小王/黑) / 'D'(大王/红) / None。"""
    sub = frame[int(y0):int(y1), int(x0):int(x1)].astype(np.int32)
    if sub.size == 0:
        return None
    ink = sub.min(axis=2) < 150
    row = ink.any(axis=1)
    h = len(row)
    min_len = max(6, int(0.11 * h))
    runs = 0
    cur = 0
    for v in row:
        if v:
            cur += 1
        else:
            if cur >= min_len:
                runs += 1
            cur = 0
    if cur >= min_len:
        runs += 1
    if runs < 4 or ink.sum() < 10:
        return None
    rg = float((sub[:, :, 0] - sub[:, :, 1])[ink].mean())
    return 'D' if rg > 35 else 'X'


def _cos(a, b):
    a = a.ravel()
    b = b.ravel()
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / d) if d > 0 else 0.0


def load_templates():
    global _TPL
    if _TPL is not None:
        return _TPL
    hand = {}
    hdir = os.path.join(TPL_DIR, 'hand')
    for rk in os.listdir(hdir):
        p = os.path.join(hdir, rk)
        if os.path.isdir(p):
            hand[rk] = [cv2.imread(os.path.join(p, f), 0).astype(np.float32) / 255.0 for f in os.listdir(p)]
    digits = {}
    ddir = os.path.join(TPL_DIR, 'digits')
    for ch in os.listdir(ddir):
        p = os.path.join(ddir, ch)
        if os.path.isdir(p):
            digits[ch] = [cv2.imread(os.path.join(p, f), 0).astype(np.float32) / 255.0 for f in os.listdir(p)]
    pass_tpl = cv2.imread(os.path.join(TPL_DIR, 'pass_text.png'), 0).astype(np.float32) / 255.0
    pass_me = cv2.imread(os.path.join(TPL_DIR, 'pass_text_me.png'), 0).astype(np.float32) / 255.0
    banner = {}
    for key, fn in (('bidding', 'banner_bid.png'), ('playing', 'banner_play.png')):
        p = os.path.join(TPL_DIR, fn)
        if os.path.exists(p):
            # 存的是 0~255 灰度，统一到 0~1 浮点，匹配时用归一化互相关
            banner[key] = cv2.imread(p, 0).astype(np.float32) / 255.0
    _TPL = {'hand': hand, 'digits': digits, 'pass': pass_tpl, 'pass_me': pass_me, 'banner': banner}
    return _TPL


def read_banner(frame):
    """识别阶段转场横幅（覆盖画面中部的白色横幅 + 标题）：
    '夺权 / 军阀会额外获得军权牌' → 'bidding'；'对局开始 / 优先打出所有手牌的一方胜利' → 'playing'。
    横幅滑入/停留约 2 秒，只有标题滑到位的那几帧能到高置信（实测录像里 1.0 vs 非横幅帧 <0.35）。"""
    tpl = load_templates().get('banner') or {}
    if not tpl:
        return None
    s = frame.shape[1] / float(BASE_W)
    x0, y0, x1, y1 = [int(round(v * s)) for v in BANNER_ROI]
    sub = frame[y0:y1, x0:x1]
    if sub.size == 0:
        return None
    if sub.ndim == 3:
        gray = cv2.cvtColor(sub[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    else:
        gray = sub.astype(np.float32) / 255.0
    best_k, best_sc = None, 0.0
    for key, t in tpl.items():
        if abs(s - 1.0) > 1e-3:
            t2 = cv2.resize(t, (int(t.shape[1] * s), int(t.shape[0] * s)))
        else:
            t2 = t
        if t2.shape[0] > gray.shape[0] or t2.shape[1] > gray.shape[1]:
            continue
        res = cv2.matchTemplate(gray, t2, cv2.TM_CCOEFF_NORMED)
        sc = float(res.max())
        if sc > best_sc:
            best_k, best_sc = key, sc
    return best_k if best_sc >= 0.80 else None


def classify_glyph(norm, hand=None):
    tpl = hand or load_templates()['hand']
    best = {}
    for rk, arrs in tpl.items():
        if not arrs:
            continue
        best[rk] = max(_cos(norm, t) for t in arrs)
    order = sorted(best.items(), key=lambda kv: -kv[1])
    rk, sc = order[0]
    second = order[1][1] if len(order) > 1 else 0.0
    return rk, sc, second


# ---------------------------------------------------------------------------
def read_badge(frame, seat):
    s = frame.shape[1] / float(BASE_W)
    x, y = BADGE_POINTS[seat]
    x, y = int(x * s), int(y * s)
    r0 = max(3, int(26 * s))
    patch = frame[y - r0:y + r0, x - r0:x + r0].astype(np.int32)
    r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    # 只比较相对大小，避免不同压缩/色温下阈值擦边
    green = ((g > 140) & (g - r > 25) & (g - b > 25)).sum()
    yellow = ((r > 160) & (g > 140) & (r - b > 60) & (g - b > 40)).sum()
    area = float(patch.shape[0] * patch.shape[1])
    if green > 0.12 * area:
        return 'landlord'
    if yellow > 0.12 * area:
        return 'farmer'
    return None


def read_count(frame, seat, detail=False):
    tpl = load_templates()['digits']
    s = frame.shape[1] / float(BASE_W)
    x0, y0, x1, y1 = [int(round(v * s)) for v in COUNT_REGIONS[seat]]
    sub = frame[y0:y1, x0:x1]
    white = (sub.min(axis=2) > 185).astype(np.uint8)
    n, la, st, ce = cv2.connectedComponentsWithStats(white, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 0.60 <= h / (24.0 * s) <= 1.15 and 5 * s <= w <= 22 * s and a >= 20 * s * s:
            boxes.append((x, y, w, h))
    boxes.sort()
    if not boxes or len(boxes) > 2:
        return (None, []) if detail else None
    out = ''
    info = []
    for (x, y, w, h) in boxes:
        crop = white[y:y + h, x:x + w].astype(np.float32)
        norm = cv2.resize(crop, (16, 24), interpolation=cv2.INTER_AREA)
        best_ch, best_sc = None, -1
        for ch, arrs in tpl.items():
            sc = max(_cos(norm, t) for t in arrs)
            if sc > best_sc:
                best_ch, best_sc = ch, sc
        info.append((best_ch, round(best_sc, 3)))
        if best_sc < 0.78:
            return (None, info) if detail else None
        out += best_ch
    val = int(out)
    return (val, info) if detail else val


def hand_geom(n):
    total = min(1282, 151 + (n - 1) * 73.6)
    left = 1280 - total / 2.0
    pitch = (total - 151) / (n - 1) if n > 1 else 0
    return left, pitch


def _hand_runs(frame):
    """按白色牌条的列 run 数手牌张数（不依赖数字 OCR；鼠标挡住张数数字时仍可用）。"""
    s = frame.shape[1] / float(BASE_W)
    band = frame[int(1150 * s):int(1205 * s), int(500 * s):int(2150 * s)]
    if band.size == 0:
        return 0
    cnt = (band.min(axis=2) > 190).sum(axis=0)
    m = cnt > max(3, int(15 * s))
    runs = []
    st = None
    for i, v in enumerate(m):
        if v and st is None:
            st = i
        elif not v and st is not None:
            runs.append((st, i - 1))
            st = None
    if st is not None:
        runs.append((st, len(m) - 1))
    return len([r for r in runs if (r[1] - r[0] + 1) >= 25 * s])


def _read_hand_n(frame, n):
    s = frame.shape[1] / float(BASE_W)
    tpl = load_templates()['hand']
    left, pitch = hand_geom(n)
    ranks, scores = [], []
    for i in range(n):
        x = int(round((left + i * pitch) * s))
        # 逐张找牌顶（选中/悬停的牌会抬高）
        xa, xb = x + int(12 * s), x + int(34 * s)
        col = frame[int(945 * s):int(1120 * s), xa:xb].min(axis=2)
        white = (col > 190).mean(axis=1)
        ys = np.where(white > 0.6)[0]
        if len(ys) == 0:
            ranks.append(None)
            scores.append(0.0)
            continue
        yt = int(ys[0] + 945 * s)
        jk = _joker_kind(frame, x + int(8 * s), yt + int(4 * s), x + int(38 * s), yt + int(192 * s))
        if jk:
            ranks.append(jk)
            scores.append(1.0)
            continue
        x0, x1 = x + int(6 * s), x + int(62 * s)
        y0, y1 = yt + int(6 * s), yt + int(62 * s)
        patch = frame[y0:y1, x0:x1].astype(np.int32)
        ink = (patch.min(axis=2) < 190).astype(np.float32)
        ink[:, :2] = 0
        norm = _norm_ink(ink)
        if norm is None:
            ranks.append(None)
            scores.append(0.0)
            continue
        rk, sc, second = classify_glyph(norm, tpl)
        if rk == 'X':
            # 大小王字形相同，按墨色区分：红=大王(D)，黑=小王(X)
            r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
            m = ink > 0
            if m.sum() > 10 and float((r - g)[m].mean()) > 45:
                rk = 'D'
        ranks.append(rk)
        scores.append(round(sc, 3))
    ok = all(r is not None for r in ranks) and all(sc >= 0.72 for sc in scores)
    return {'n': n, 'ranks': ranks, 'scores': scores, 'ok': ok}


def _is_sub(a, b):
    from collections import Counter
    ca, cb = Counter(a), Counter(b)
    return all(cb[k] >= v for k, v in ca.items())


def read_hand(frame, n=None, expect=None):
    """读手牌。
    - n 显式给出：按该张数读（采集模板用）
    - 否则自动定张数：数字 OCR 与牌条数都可能被鼠标/动画干扰（尤其剩几张牌时数字被挡、
      牌被抬起导致牌条数错），所以从 expect（上一帧手牌张数）往下逐个试，
      优先取“整手都认得出且是上一帧手牌的 sub-multiset”的最大张数。
    """
    if n is not None:
        r = _read_hand_n(frame, n)
        r['present'] = n > 0
        return r
    ocr = read_count(frame, 'me')
    rn = _hand_runs(frame)
    prev_n = len(expect) if expect else 0
    present = rn > 0 or prev_n == 0
    if not present and ocr in (None, 0):
        return {'n': 0, 'ranks': [], 'scores': [], 'ok': False, 'present': False}

    def kval(x):
        sc = x['scores'] or [0.0]
        return (sum(1 for v in sc if v and v > 0.72), min(sc), sum(sc))

    # 1) 期望路径：张数没变（expect），或变少后能整手认出且是旧手牌子集
    if expect:
        cand_ns = [prev_n]
        for d in range(1, 10):
            if prev_n - d >= 1:
                cand_ns.append(prev_n - d)
        for c in (ocr, rn):
            if c and c > 0 and c not in cand_ns:
                cand_ns.append(c)
        fallback = None
        for c in cand_ns:
            r = _read_hand_n(frame, c)
            r['present'] = True
            if r['ok'] and _is_sub(r['ranks'], expect):
                return r
            if fallback is None or kval(r) > kval(fallback):
                fallback = r
        return fallback
    # 2) 无期望：OCR 与牌条数各读一遍取好的
    cands = []
    for c in (ocr, rn):
        if c and c > 0 and c not in cands:
            cands.append(c)
    best = None
    for c in cands:
        r = _read_hand_n(frame, c)
        r['present'] = True
        if best is None:
            best = r
        elif r['ok'] != best['ok']:
            if r['ok']:
                best = r
        elif kval(r) > kval(best):
            best = r
    if best is None:
        return {'n': 0, 'ranks': [], 'scores': [], 'ok': False, 'present': present}
    return best


def read_bottom3(frame):
    s = frame.shape[1] / float(BASE_W)
    tpl = load_templates()['hand']
    out, scores = [], []
    for (x, y, w, h) in BOTTOM3_BOXES:
        xa, ya = int(round((x + 4) * s)), int(round((y + 3) * s))
        xb, yb = int(round((x + 4 + 58) * s)), int(round((y + 3 + 68) * s))
        patch = frame[ya:yb, xa:xb]
        if float(patch[:, :, 2].mean()) - float(patch[:, :, 0].mean()) > 35:
            out.append(None)
            scores.append(0.0)
            continue
        jk = _joker_kind(frame, (x + 8) * s, (y + 4) * s, (x + 40) * s, (y + 148) * s)
        if jk:
            out.append(jk)
            scores.append(1.0)
            continue
        ink = _glyph_mask(patch, top_limit=18 * s, strip_filter=False)
        norm = _norm_ink(ink)
        if norm is None:
            out.append(None)
            scores.append(0.0)
            continue
        rk, sc, second = classify_glyph(norm, tpl)
        out.append(rk)
        scores.append(round(sc, 3))
    hidden = all((sc or 0) < 0.55 for sc in scores)
    return {'ranks': out, 'scores': scores, 'hidden': bool(hidden)}


def _read_zone_cards(frame, blob, seat):
    """按出牌区固定中心与牌距切牌（blob 边缘有阴影误差，只用它估张数）。"""
    s = frame.shape[1] / float(BASE_W)
    tpl = load_templates()['hand']
    bx, by, bw, bh = blob
    geo = MY_CARD if seat == 'me' else SIDE_CARD
    if seat == 'me':
        center, y0, edge = 1280.0, 796.0, 8.0
    else:
        center, y0, edge = (1024.0 if seat == 'left' else 1536.0), 576.0, 10.0
    k = max(1, int(round((bw / s - geo['single_w'] + 2 * edge) / geo['pitch'])) + 1)
    total = geo['single_w'] + (k - 1) * geo['pitch']
    x_start = center - total / 2.0
    ranks, scores = [], []
    for j in range(k):
        x = (x_start + j * geo['pitch']) * s
        y = y0 * s
        jk = _joker_kind(frame, x + 8 * s, y + 4 * s, x + 40 * s, y + geo['h'] * 0.9 * s)
        if jk:
            ranks.append(jk)
            scores.append(1.0)
            continue
        if seat == 'me':
            x0, y0c = x + 6 * s, y + 3 * s
            x1, y1 = x + 52 * s, y + 49 * s
            patch = frame[int(y0c):int(y1), int(x0):int(x1)]
            if patch.size == 0:
                ranks.append(None)
                scores.append(0.0)
                continue
            ink = (patch.min(axis=2) < 150).astype(np.float32)
            ink[:, :1] = 0
        else:
            if j < k - 1:   # 被后一张压住，只露 ~48px 竖条
                # 统一从牌左缘内 5px 起裁；最左一张左缘外的深色背景条交给 _glyph_mask 的“细高竖条”规则滤掉
                # （之前把最左一张右移 11px 会把 Q 等靠左的字形削掉一截，导致分数掉到 0.79）
                x0, y0c = x + 5 * s, y + 2 * s
                x1, y1 = x + 48 * s, y + 47 * s
            else:           # 最后一张完整露出
                x0, y0c = x + 7 * s, y + 2 * s
                x1, y1 = x + 54 * s, y + 47 * s
            patch = frame[int(y0c):int(y1), int(x0):int(x1)]
            if patch.size == 0:
                ranks.append(None)
                scores.append(0.0)
                continue
            ink = _glyph_mask(patch, top_limit=10 * s, bottom_limit=36 * s)
        norm = _norm_ink(ink)
        if norm is None:
            ranks.append(None)
            scores.append(0.0)
            continue
        rk, sc, second = classify_glyph(norm, tpl)
        ranks.append(rk)
        scores.append(round(sc, 3))
    return ranks, scores



def read_zone_multi(frame, seat):
    """多排/非固定牌距的出牌区读取（单排读不好时的兜底）：
    找出每个“牌角字形块”（h 25~38、宽高比<=1.32、在白牌面上），排除紧邻重复块，逐个独立裁切识别。
    能读两排错位叠压的飞机/长顺子，不依赖固定中心或牌距。"""
    s = frame.shape[1] / float(BASE_W)
    tpl = load_templates()['hand']
    x0, y0, x1, y1 = ZONE_REGIONS[seat]
    X0, Y0, X1, Y1 = int((x0 - 60) * s), int((y0 - 80) * s), int((x1 + 60) * s), int((y1 + 60) * s)
    X0, Y0 = max(0, X0), max(0, Y0)
    sub = frame[Y0:Y1, X0:X1].astype(np.int32)
    white = (sub.min(axis=2) > 185).astype(np.uint8)
    ink = (sub.min(axis=2) < 150).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    cands = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if h < 25 * s or h > 38 * s or w < 7 * s or w > 46 * s or a < 90 * s * s:
            continue
        if w > 1.32 * h:
            continue
        lx, ly = max(0, x - int(8 * s)), max(0, y - int(4 * s))
        rx, ry = min(white.shape[1], x + w + int(6 * s)), min(white.shape[0], y + int(40 * s))
        if rx <= lx or ry <= ly or white[ly:ry, lx:rx].mean() < 0.45:
            continue
        cands.append((X0 + x, Y0 + y, int(w), int(h), int(a)))
    cands.sort(key=lambda c: -c[4])
    keep = []
    for c in cands:
        if all(abs(c[0] - k[0]) > 22 * s or abs(c[1] - k[1]) > 18 * s for k in keep):
            keep.append(c)
    # 排除“花色主体”：位于另一字形正下方 33~43px、水平偏差<=14px（两排牌的第二排与上排相距 45~47px，不会误伤）
    keep2 = []
    for c in keep:
        is_suit = False
        for o in keep:
            if o is c:
                continue
            dy = c[1] - o[1]
            if 33 * s <= dy <= 43 * s and abs(c[0] - o[0]) <= 14 * s:
                is_suit = True
                break
        if not is_suit:
            keep2.append(c)
    cards = []
    for gx, gy, w, h, a in keep2:
        px0, py0 = int(gx - 6 * s), int(gy - 3 * s)
        patch = frame[py0:py0 + int(37 * s), px0:px0 + int(46 * s)]
        if patch.size == 0:
            continue
        jk = _joker_kind(frame, gx - 8 * s, gy - 4 * s, gx + 30 * s, gy + 110 * s)
        if jk:
            cards.append((gx, gy, jk, 1.0))
            continue
        m = _glyph_mask(patch, top_limit=10 * s, bottom_limit=35 * s)
        norm = _norm_ink(m)
        if norm is None:
            continue
        rk, sc, sec = classify_glyph(norm, tpl)
        cards.append((gx, gy, rk, round(float(sc), 3)))
    # 排序：先按排（y 容差 22px）再按 x
    cards.sort(key=lambda c: (c[1], c[0]))
    rows = []
    for c in cards:
        for r in rows:
            if abs(r[0][1] - c[1]) <= 22 * s:
                r.append(c)
                break
        else:
            rows.append([c])
    rows.sort(key=lambda r: min(x[1] for x in r))
    ordered = []
    for r in rows:
        r.sort(key=lambda c: c[0])
        ordered.extend(r)
    return ([c[2] for c in ordered], [c[3] for c in ordered])


def _match_pass(frame, seat):
    tpl = load_templates()['pass_me' if seat == 'me' else 'pass']
    s = frame.shape[1] / float(BASE_W)
    x0, y0, x1, y1 = [int(round(v * s)) for v in PASS_SEARCH[seat]]
    sub = frame[y0:y1, x0:x1]
    white = (sub.min(axis=2) > 185).astype(np.float32)
    if white.sum() < 0.6 * tpl.sum():
        return 0.0
    t = cv2.resize(tpl, (int(tpl.shape[1] * s), int(tpl.shape[0] * s))) if abs(s - 1.0) > 1e-3 else tpl
    res = cv2.matchTemplate(white, t, cv2.TM_CCOEFF_NORMED)
    return float(res.max())


def read_zone(frame, seat):
    s = frame.shape[1] / float(BASE_W)
    x0, y0, x1, y1 = [int(round(v * s)) for v in ZONE_REGIONS[seat]]
    sub = frame[y0:y1, x0:x1]
    white = (sub.min(axis=2) > 185).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, la, st, ce = cv2.connectedComponentsWithStats(white, 8)
    blobs = []
    exp_h = (136.0 if seat == 'me' else 117.0) * s
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a >= 1500 * s * s and w >= 40 * s and abs(h - exp_h) <= 0.22 * exp_h:
            blobs.append((x + x0, y + y0, w, h, int(a)))
    blobs.sort(key=lambda b: -b[4])
    if blobs:
        bx, by, bw, bh, area = blobs[0]
        fill = area / float(bw * bh)
        if seat == 'me' and (area < 6000 * s * s or fill < 0.5):
            return {'state': 'timer', 'ranks': [], 'scores': [], 'box': (bx, by, bw, bh)}
        ranks, scores = _read_zone_cards(frame, (bx, by, bw, bh), seat)
        # 单排读数完整且置信够就直接用；否则尝试多排（飞机等两排错位叠压时，白色大连通块高度超限，
        # 只会剩下边缘小碎块被当成“1 张牌”）
        ok_single = bool(ranks) and all(ranks) and len(ranks) <= 14 and min(scores or [0]) >= 0.78
        if not ok_single:
            mr, ms = read_zone_multi(frame, seat)
            if mr and len(mr) <= 14:
                # 单排没读全（含 None/低置信）时，只要多排结果整手认出且置信过线，或认出的好牌明显更多就采用
                good_m = sum(1 for r, s2 in zip(mr, ms) if r and s2 >= 0.75)
                good_s = sum(1 for r, s2 in zip(ranks, scores) if r and s2 >= 0.75)
                if (all(mr) and min(ms) >= 0.72) or (good_m >= good_s + 2 and min(ms) >= 0.75):
                    return {'state': 'cards', 'ranks': mr, 'scores': ms, 'box': (bx, by, bw, bh), 'multi': True}
        return {'state': 'cards', 'ranks': ranks, 'scores': scores, 'box': (bx, by, bw, bh)}
    # 单排完全没找到牌块：多排兜底只接受“>=4 张、全部认出、最低置信>=0.72”（多排只出现在飞机/长顺等大手牌；
    # 背景小图标/按钮不可能凑出 4 张过线字形；横幅帧已在 observe 里把牌区置空）
    if seat != 'me':
        mr, ms = read_zone_multi(frame, seat)
        if len(mr) >= 4 and len(mr) <= 14 and all(mr) and min(ms) >= 0.72:
            return {'state': 'cards', 'ranks': mr, 'scores': ms, 'box': None, 'multi': True}
    ps = _match_pass(frame, seat)
    if ps >= 0.75:
        return {'state': 'pass', 'ranks': [], 'scores': [], 'box': None, 'pass_score': round(ps, 3)}
    return {'state': 'empty', 'ranks': [], 'scores': [], 'box': None, 'pass_score': round(ps, 3)}


def observe(frame, expect_hand=None):
    obs = {'in_game': False}
    obs['badges'] = {s: read_badge(frame, s) for s in ('me', 'left', 'right')}
    obs['counts'] = {s: read_count(frame, s) for s in ('me', 'left', 'right')}
    obs['hand'] = read_hand(frame, expect=expect_hand)
    obs['banner'] = read_banner(frame)
    if obs['banner']:
        obs['zones'] = {s: {'state': 'empty', 'ranks': [], 'scores': [], 'box': None, 'banner': True}
                        for s in ('left', 'right', 'me')}
    else:
        obs['zones'] = {s: read_zone(frame, s) for s in ('left', 'right', 'me')}
    obs['bottom3'] = read_bottom3(frame)
    hn = obs['hand']['n']
    obs['in_game'] = bool(hn and hn > 0 and obs['hand']['ok']
                          and (obs['badges']['me'] in ('landlord', 'farmer') or hn == 17))
    return obs


def grab_frame():
    """快速截取主屏（mss），返回 RGB ndarray。"""
    import mss
    with mss.mss() as sct:
        shot = sct.grab(sct.monitors[1])
        return np.frombuffer(shot.rgb, dtype=np.uint8).reshape(shot.height, shot.width, 3).copy()
