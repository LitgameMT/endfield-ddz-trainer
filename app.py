# -*- coding: utf-8 -*-
"""
终末地·环带斗牌 桌面悬浮助手

用法：
    python app.py

工作方式（纯外部截屏 + 本地推理，不注入、不读写游戏内存、不模拟点击）：
    1. 后台线程以 ~10fps 截屏，识别手牌/出牌区/张数/身份徽章/底牌；
    2. 画面连续两帧一致才采信（去抖，过滤动画）；
    3. GameTracker 重建整局历史；
    4. 轮到我时用 DouZero 引擎给出最优出牌与胜率估计，悬浮窗置顶显示。

热键：F8 强制刷新建议 | F9 显示/隐藏 | F10 退出
"""
import json
import os
import sys
import threading
import time
from collections import Counter

from PySide6.QtCore import QObject, Qt, QTimer, Signal, QRectF
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QBrush, QLinearGradient, QIcon, QGuiApplication
from PySide6.QtWidgets import QApplication, QWidget, QSystemTrayIcon, QMenu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import vision  # noqa: E402
from tracker import GameTracker, signature, me_position, SEATS, RANK_ORDER  # noqa: E402

CONFIG_PATH = os.path.join(HERE, 'config.json')
ICON_PATH = os.path.join(HERE, 'icon.ico')
LOG_PATH = os.path.join(HERE, 'app_error.log')


def log(msg):
    try:
        with open(LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + str(msg) + '\n')
    except Exception:
        pass

RANK_TEXT = {'3': '3', '4': '4', '5': '5', '6': '6', '7': '7', '8': '8', '9': '9',
             '10': '10', 'J': 'J', 'Q': 'Q', 'K': 'K', 'A': 'A', '2': '2',
             'X': '小王', 'D': '大王'}


def cards_text(cards):
    if cards == 'PASS':
        return '不出'
    if not cards:
        return '??'
    return ' '.join(RANK_TEXT.get(c, '?') for c in sorted(cards, key=lambda r: RANK_ORDER.get(r, 99)))


def bid_score(hand):
    c = Counter(hand)
    s = 0.0
    if c.get('D'):
        s += 3.0
    if c.get('X'):
        s += 2.5
    if c.get('D') and c.get('X'):
        s += 1.5
    s += 1.5 * c.get('2', 0)
    s += 0.7 * c.get('A', 0)
    s += 0.3 * c.get('K', 0)
    for rk, n in c.items():
        if n == 4:
            s += 4.0
    return s


class Worker(QObject):
    updated = Signal(dict)
    toggleRequested = Signal()

    def __init__(self):
        super().__init__()
        self._stop = False
        self._force = False
        self.engine = None
        self.tracker = GameTracker()
        self.view = {'status': 'starting'}
        self._last_sig = None
        self._last_key = None
        self._last_view = None
        self._paused = False
        self._reset_flag = False
        self._await_new = False
        self._await_t0 = 0.0
        self._force_cmd = None

    def stop(self):
        self._stop = True

    def force(self):
        self._force = True

    def force_phase(self, cmd):
        """手动强制阶段：'bidding' | 'playing:auto' | 'playing:me' | 'playing:left' | 'playing:right'"""
        log('hotkey/menu: 强制阶段 %s' % cmd)
        self._force_cmd = cmd

    def next_round(self):
        """F7：告诉助手本局已结束，丢弃当前跟踪，只等下一局真正开局（三家 51/54 张、桌面空）。"""
        log('hotkey/menu: 下一局 (F7)')
        self._reset_flag = True

    def _emit(self, v):
        self.updated.emit(v)

    # ------------------------------------------------------------------
    def run(self):
        import mss
        import numpy as np
        from engine import DdzEngine

        self._emit({'status': 'loading', 'text': '加载引擎中…'})
        try:
            self.engine = DdzEngine()
        except Exception as e:  # noqa
            self._emit({'status': 'error', 'text': '引擎加载失败: %s' % e})
            return
        self._emit({'status': 'waiting', 'text': '等待进入牌局…'})

        with mss.mss() as sct:
            mon = sct.monitors[1]
            while not self._stop:
                t0 = time.time()
                if self._reset_flag:
                    self._reset_flag = False
                    self.tracker = GameTracker()
                    self._last_sig = None
                    self._last_view = None
                    self._last_key_view = ''
                    self._paused = False
                    self._await_new = True
                    self._await_t0 = time.time()
                    self._emit({'status': 'waiting', 'text': '本局已结束', 'sub': '等待检测下一局开始…'})
                try:
                    shot = sct.grab(mon)
                    frame = np.frombuffer(shot.rgb, dtype=np.uint8).reshape(shot.height, shot.width, 3)
                    exp = list(self.tracker.my_hand) if self.tracker.my_hand else None
                    obs = vision.observe(frame, expect_hand=exp)
                except Exception as e:  # noqa
                    self._emit({'status': 'error', 'text': '识别异常: %s' % e})
                    time.sleep(0.5)
                    continue
                if self._force_cmd:
                    # 手动强制阶段：以当前画面为基准重建一个全新的跟踪器
                    cmd = self._force_cmd
                    self._force_cmd = None
                    self._await_new = False
                    tr = GameTracker()
                    if cmd == 'bidding':
                        okc = tr.force_bidding(obs)
                    else:
                        seat = cmd.split(':')[1]
                        okc = tr.force_playing(obs, None if seat == 'auto' else seat)
                    log('manual force %s ok=%s -> phase=%s landlord=%s hand=%s counts=%s banner=%s zones=%s' % (
                        cmd, okc, tr.phase, tr.landlord, len(tr.my_hand or []), tr.counts, obs.get('banner'),
                        {s: (obs['zones'][s]['state'], obs['zones'][s]['ranks']) for s in SEATS}))
                    if okc:
                        self.tracker = tr
                        self._last_sig = None
                        self._last_key_view = ''
                        self._last_view = None
                        self._paused = False
                        self._force = True
                    else:
                        self._emit({'status': 'error', 'text': '强制失败',
                                    'sub': '当前画面读不到完整手牌，等牌面稳定再按'})
                        self._force = False
                elif self._force and getattr(self.tracker, 'manual_hold', None):
                    # F8：解除手动锁定，恢复自动判断
                    log('manual hold cleared by F8')
                    self.tracker.manual_hold = None
                    self._force = True

                if self._await_new:
                    # 只认“真正的新一局开局”：
                    #  - 看到“夺权”/“对局开始”转场横幅（最可靠，横幅帧本身读不到牌面也行）
                    #  - 或三家张数合计 51/54、手牌 17/20 张、桌面清空
                    # 以前这里还要求三家出牌区都是 empty/timer：夺权阶段“放弃/夺权”按钮经常被误读成
                    # pass 气泡、再加上横幅遮挡，结果整局都碰不到这个条件，F7 之后永远停在“本局已结束”。
                    c = obs['counts']
                    cs = [c.get('me'), c.get('left'), c.get('right')]
                    zs = obs['zones']
                    h0 = obs['hand']
                    bn = obs.get('banner')
                    fresh = (bn in ('bidding', 'playing')) or (
                        None not in cs and sum(cs) in (51, 54)
                        and all(zs[x]['state'] in ('empty', 'timer') for x in SEATS)
                        and h0['ok'] and h0['n'] in (17, 20))
                    waited = time.time() - self._await_t0
                    if not fresh and not self._force and waited < 8.0:
                        dt = time.time() - t0
                        time.sleep(max(0.0, 0.05 - dt))
                        continue
                    if not fresh:
                        # 等太久 / 按了 F8：不再死等。用新的跟踪器从当前画面接手（会自动进“中途接入”）
                        log('await_new timeout/force (%.1fs), resume mid-round tracking' % waited)
                        self.tracker = GameTracker()
                        self._last_sig = None
                        self._last_key_view = ''
                        self._last_view = None
                    else:
                        log('await_new fresh detected: banner=%s counts=%s hand=%s' % (bn, cs, h0['n']))
                    self._await_new = False
                    self._force = False
                # 每帧都喂给 tracker：对手出牌需要“连续两帧读法一致/高置信”才提交，不能跳过重复帧
                occluded = self._occluded(obs)
                if occluded and obs.get('banner'):
                    # 转场横幅帧里张数/手牌会被挡住，但横幅本身是阶段切换的权威信号，单独喂给跟踪器
                    try:
                        self.tracker.on_banner(obs['banner'])
                    except Exception:
                        pass
                if not occluded:
                    try:
                        self.tracker.update(obs)
                    except Exception as e:  # noqa
                        self._emit({'status': 'error', 'text': '状态异常: %s' % e})
                    self._log_state(obs)
                    try:
                        self._refresh_view(force=self._force)
                    except Exception as e:  # noqa
                        import traceback
                        log('refresh error: %r\n%s' % (e, traceback.format_exc()))
                elif self.tracker.phase in ('bidding', 'playing'):
                    self._paused = True
                    v = dict(self._last_view or {})
                    if not v.get('status'):
                        v = {'status': 'waiting', 'text': '等待进入牌局…'}
                    v['paused'] = True
                    bn = obs.get('banner')
                    if bn == 'playing':
                        v['paused_note'] = '⏸ 转场动画：对局开始…'
                    elif bn == 'bidding':
                        v['paused_note'] = '⏸ 转场动画：夺权阶段…'
                    else:
                        v.pop('paused_note', None)
                    self._emit_if_changed(v, True)
                    if self._force:
                        self._refresh_view(force=True)
                else:
                    self._refresh_view(force=self._force)
                self._force = False
                dt = time.time() - t0
                time.sleep(max(0.0, 0.03 - dt))

    def _log_state(self, obs):
        """阶段切换写日志；夺权阶段停留超过 1.5 秒后每 2 秒记一次现场，方便定位卡在夺权的原因。"""
        tr = self.tracker
        now = time.time()
        z = obs['zones']
        if getattr(self, '_last_phase', None) != tr.phase:
            self._last_phase = tr.phase
            self._bid_t0 = now
            log('phase -> %s landlord=%s counts=%s hand=%s/%s zones=%s' % (
                tr.phase, tr.landlord, obs['counts'], obs['hand']['n'], obs['hand']['ok'],
                {s: (z[s]['state'], z[s]['ranks'], z[s]['scores']) for s in SEATS}))
        if tr.phase == 'bidding' and now - getattr(self, '_bid_t0', now) > 1.5 \
                and now - getattr(self, '_bid_log', 0) > 2.0:
            self._bid_log = now
            b3 = obs['bottom3']
            log('bidding wait: badges=%s counts=%s hand=%s/%s landlord=%s bottom3=%s/%s zones=%s' % (
                obs['badges'], obs['counts'], obs['hand']['n'], obs['hand']['ok'], tr.landlord,
                b3['ranks'], b3['hidden'],
                {s: (z[s]['state'], z[s]['ranks'], z[s]['scores']) for s in SEATS}))

    def _occluded(self, obs):
        """对局中三家张数/我方手牌读不全 → 认为界面被面板遮挡。"""
        if self.tracker.phase not in ('bidding', 'playing'):
            return False
        c = obs['counts']
        if c.get('left') is None or c.get('right') is None:
            return True
        if c.get('me') is None and not obs['hand']['ok']:
            return True
        return False

    # ------------------------------------------------------------------
    def _refresh_view(self, force=False):
        tr = self.tracker
        if getattr(tr, 'broken', False):
            info = getattr(tr, 'broken_info', None)
            k = json.dumps(info, ensure_ascii=False, default=str)
            if k != getattr(self, '_logged_broken', None):
                self._logged_broken = k
                log('tracker broken: ' + k)
            self._emit_if_changed({'status': 'error', 'text': '识别异常', 'sub': '按 F7 重开下一局'}, force)
            return
        v = {'phase': tr.phase, 'partial': tr.partial, 'landlord': tr.landlord,
             'manual': getattr(tr, 'manual_hold', None)}
        if tr.phase in ('idle', 'over'):
            if tr.phase == 'over':
                res = '你赢了 🎉' if self._i_won() else '你输了'
                v.update({'status': 'over', 'text': res})
            else:
                v.update({'status': 'waiting', 'text': '等待进入牌局…'})
            self._emit_if_changed(v, force)
            return
        if tr.phase == 'bidding':
            hand = tr.my_hand or []
            if len(hand) == 20:
                # 已夺权成功：拿到 3 张底牌，等自己先出牌
                v.update({
                    'status': 'bidding',
                    'text': '你已成为军阀',
                    'sub': '已拿到底牌，等待出牌…',
                    'hand_n': len(hand),
                    'bottom3': tr.bottom3,
                    'landlord': tr.landlord,
                    'hand': hand,
                })
            else:
                sc = bid_score(hand)
                v.update({
                    'status': 'bidding',
                    'text': '夺权建议：%s' % ('夺权' if sc >= 5.5 else '放弃'),
                    'sub': '手牌强度 %.1f（≥5.5 建议夺权）' % sc,
                    'hand_n': len(hand),
                    'bottom3': tr.bottom3,
                    'landlord': tr.landlord,
                    'hand': hand,
                })
            self._emit_if_changed(v, force)
            return
        # playing
        v.update({
            'status': 'playing',
            'my_turn': tr.is_my_turn(),
            'next': tr.next_actor,
            'hand': list(tr.my_hand or []),
            'hand_n': len(tr.my_hand or []),
            'bottom3': tr.bottom3,
            'counts': dict(tr.counts),
            'last': tr.last_action,
            'pending': tr.pending,
            'partial': tr.partial,
            'history_len': len(tr.history),
            'my_pos': me_position(tr.landlord) if tr.landlord else None,
        })
        if tr.is_my_turn() and tr.my_hand and self.engine is not None:
            # 每次都重算（约 2ms），不复用旧结果：之前按 (手牌,历史长度) 缓存，
            # 轮次在“我的回合/对手回合”间抖动时会命中缓存但视图里没有 suggest → 显示“…” 0%
            try:
                if tr.sanitize_history():
                    log('history sanitized: len=%d tail=%s' % (len(tr.history), tr.history[-6:]))
                try:
                    res = self.engine.suggest(me_position(tr.landlord), tr.my_hand,
                                              tr.history_for_engine(), tr.bottom3)
                except Exception as e1:  # noqa
                    # 再自愈一次（例如非法牌型但点数未超4）后重试一次
                    if tr.sanitize_history():
                        log('history sanitized after error: %r' % (e1,))
                        res = self.engine.suggest(me_position(tr.landlord), tr.my_hand,
                                                  tr.history_for_engine(), tr.bottom3)
                    else:
                        raise
                from engine import explain_move
                r_seat, r_cnt = None, None
                if res.get('last_move'):
                    for s, a in reversed(tr.history):
                        if a != 'PASS' and a:
                            r_seat = s
                            r_cnt = (tr.counts or {}).get(s)
                            break
                v['suggest'] = {
                    'text': res['text'], 'type': res['type'], 'prob': res['win_prob'],
                    'cands': [(c['text'], c['type'], c['prob']) for c in res['candidates'][:3]],
                    'reason': explain_move(res, counts=tr.counts,
                                          my_pos=v.get('my_pos') or me_position(tr.landlord),
                                          landlord_seat=tr.landlord,
                                          rival_seat=r_seat, rival_count=r_cnt),
                }
            except Exception as e:  # noqa
                v['suggest'] = {'error': str(e)}
                try:
                    import traceback
                    ek = repr(e)
                    if ek != getattr(self, '_last_eng_err', None):
                        self._last_eng_err = ek
                        log('engine error: %r hand=%s history=%s\n%s' % (
                            e, tr.my_hand, tr.history_for_engine(), traceback.format_exc()))
                except Exception:
                    pass
        self._emit_if_changed(v, force)

    def _i_won(self):
        tr = self.tracker
        if not tr.result or not tr.landlord:
            return False
        i_am_landlord = (tr.landlord == 'me')
        return (tr.result == 'landlord_win') == i_am_landlord

    def _emit_if_changed(self, v, force=False):
        key = json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)
        if force or key != self._last_key_view:
            self._last_key_view = key
            self._last_view = dict(v)
            self.updated.emit(v)

    _last_key_view = ''


class Overlay(QWidget):
    BASE_W, BASE_H = 360, 282

    def __init__(self):
        super().__init__()
        # 不加 Qt.Tool：让任务栏也显示图标，方便点击切换显示/隐藏
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setWindowTitle('斗地主助手')
        self.setWindowIcon(QIcon(ICON_PATH))
        self.setMouseTracking(True)
        self.view = {'status': 'starting', 'text': '启动中…'}
        self._drag = None
        self._resize = None
        self.cfg = self._load_cfg()
        try:
            size = self.cfg.get('size')
            if size and len(size) == 2:
                self.resize(max(30, int(size[0])), max(30, int(size[1])))
            else:
                scale = float(self.cfg.get('scale') or 1.0)
                self.resize(max(30, int(round(self.BASE_W * scale))),
                            max(30, int(round(self.BASE_H * scale))))
        except Exception:
            self.resize(self.BASE_W, self.BASE_H)
        # Qt 用逻辑坐标（150% 缩放下屏幕是 1707x1067），默认贴屏幕右侧
        g = QGuiApplication.primaryScreen().availableGeometry()
        pos = self.cfg.get('pos') or [g.right() - self.width() - 14, g.top() + 150]
        x = min(max(int(pos[0]), g.left()), max(g.left(), g.right() - self.width()))
        y = min(max(int(pos[1]), g.top()), max(g.top(), g.bottom() - self.height()))
        self.move(x, y)
        self.setWindowOpacity(0.96)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(60)
        # 定期重新置顶，避免被游戏全屏/切窗后压下去
        self._top_timer = QTimer(self)
        self._top_timer.timeout.connect(self._keep_top)
        self._top_timer.start(1500)

    def _keep_top(self):
        if self.isVisible():
            self.raise_()

    def _load_cfg(self):
        try:
            with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_cfg(self):
        try:
            cfg = {'pos': [self.x(), self.y()], 'size': [self.width(), self.height()]}
            with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
                json.dump(cfg, f)
        except Exception:
            pass

    def set_view(self, v):
        self.view = v
        self.update()

    def _in_grip(self, pos):
        # 热区随窗口大小自适应，窗口很小时也只占右下角一小块，方便抓空白处移动窗口
        m = max(12, min(40, int(min(self.width(), self.height()) * 0.3)))
        return pos.x() >= self.width() - m and pos.y() >= self.height() - m

    # --- 鼠标拖动 / 右下角自由拉伸 ---
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            if self._in_grip(e.position().toPoint()):
                self._resize = (e.globalPosition().toPoint(), self.width(), self.height())
                self._drag = None
            else:
                self._drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()
                self._resize = None

    def mouseMoveEvent(self, e):
        if self._resize is not None and e.buttons() & Qt.LeftButton:
            start, w0, h0 = self._resize
            d = e.globalPosition().toPoint() - start
            nw = max(30, w0 + d.x())
            nh = max(30, h0 + d.y())
            self.resize(nw, nh)
        elif self._drag is not None and e.buttons() & Qt.LeftButton:
            self.move(e.globalPosition().toPoint() - self._drag)
        else:
            if self._in_grip(e.position().toPoint()):
                self.setCursor(Qt.SizeFDiagCursor)
            else:
                self.unsetCursor()

    def mouseReleaseEvent(self, e):
        if self._drag is not None or self._resize is not None:
            self._drag = None
            self._resize = None
            self._save_cfg()

    # --- 绘制 ---
    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        # 内部固定按 BASE_W x BASE_H 绘制，再整体等比缩放到当前窗口大小
        p.scale(self.width() / float(self.BASE_W), self.height() / float(self.BASE_H))
        w, h = self.BASE_W, self.BASE_H
        r = 20
        # 背景渐变卡片
        path = QLinearGradient(0, 0, w, h)
        path.setColorAt(0, QColor(22, 26, 38, 242))
        path.setColorAt(1, QColor(34, 30, 52, 242))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(path))
        p.drawRoundedRect(1, 1, w - 2, h - 2, r, r)
        # 状态强调色
        st = self.view.get('status')
        accent = QColor(120, 220, 150) if st == 'playing' and self.view.get('my_turn') else QColor(110, 160, 255)
        if st == 'bidding':
            accent = QColor(255, 205, 90)
        if st in ('error', 'over'):
            accent = QColor(255, 150, 120)
        pen = QPen(accent, 2)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(2, 2, w - 4, h - 4, r, r)

        # 标题
        p.setPen(QColor(235, 238, 250))
        f = QFont('Microsoft YaHei UI', 11, QFont.Bold)
        p.setFont(f)
        p.drawText(20, 34, '斗地主助手')
        f2 = QFont('Microsoft YaHei UI', 8)
        p.setFont(f2)
        p.setPen(QColor(160, 168, 190))
        st_txt = {'starting': '启动中', 'loading': '加载中', 'waiting': '等待牌局', 'bidding': '夺权阶段',
                  'playing': '出牌中', 'over': '本局结束', 'error': '出错'}.get(st, '')
        p.drawText(w - 170, 33, '● ' + st_txt)
        p.setPen(QColor(160, 168, 190))
        p.drawText(w - 76, 33, 'F10 退出')

        # 主内容
        if st == 'playing':
            if self.view.get('my_turn'):
                sg = self.view.get('suggest') or {}
                p.setPen(QColor(160, 168, 190))
                p.setFont(QFont('Microsoft YaHei UI', 9))
                p.drawText(20, 64, '轮到你 · 建议出牌')
                if 'error' in sg:
                    p.setPen(QColor(255, 170, 150))
                    p.setFont(QFont('Microsoft YaHei UI', 14, QFont.Bold))
                    p.drawText(20, 104, '计算失败')
                    p.setPen(QColor(150, 158, 180))
                    p.setFont(QFont('Microsoft YaHei UI', 8))
                    p.drawText(20, 132, '牌局记录异常，按 F7 重开下一局')
                else:
                    txt = sg.get('text', '…')
                    # 胜率标签放右上角副标题行右对齐，长牌面独占下方整行不撞车
                    p.setPen(accent)
                    p.setFont(QFont('Microsoft YaHei UI', 9, QFont.Bold))
                    p.drawText(QRectF(w - 210, 48, 190, 22), Qt.AlignRight | Qt.AlignVCenter,
                               '%s · 胜率 %d%%' % (sg.get('type', ''), int(round(sg.get('prob', 0) * 100))))
                    fsize = 26 if len(txt) <= 6 else (21 if len(txt) <= 15 else 15)
                    while fsize > 10:
                        f = QFont('Microsoft YaHei UI', fsize, QFont.Bold)
                        p.setFont(f)
                        if p.fontMetrics().horizontalAdvance(txt) <= w - 40:
                            break
                        fsize -= 1
                    p.setPen(QColor(255, 255, 255))
                    p.drawText(QRectF(20, 74, w - 40, 40), Qt.AlignLeft | Qt.AlignBottom, txt)
                # 备选
                cands = sg.get('cands') or []
                if len(cands) > 1:
                    p.setPen(QColor(150, 158, 180))
                    p.setFont(QFont('Microsoft YaHei UI', 8))
                    alt = '   '.join('%s(%d%%)' % (c[0] if c[0] != '不出' else '过', int(round(c[2] * 100))) for c in cands[1:3])
                    p.drawText(20, 132, '备选：' + alt)
                # 简要出牌思路
                reason = sg.get('reason')
                if reason and 'error' not in sg:
                    p.setPen(QColor(125, 200, 255))
                    p.setFont(QFont('Microsoft YaHei UI', 10, QFont.Bold))
                    p.drawText(20, 162, '思路')
                    p.setPen(QColor(214, 222, 240))
                    p.setFont(QFont('Microsoft YaHei UI', 11))
                    p.drawText(QRectF(54, 145, w - 74, 76), Qt.TextWordWrap | Qt.AlignTop, reason)
            else:
                p.setPen(QColor(160, 168, 190))
                p.setFont(QFont('Microsoft YaHei UI', 9))
                if self.view.get('pending'):
                    p.drawText(20, 64, '对手已出牌')
                    p.setPen(QColor(235, 238, 250))
                    p.setFont(QFont('Microsoft YaHei UI', 16, QFont.Bold))
                    p.drawText(20, 100, '正在识别…')
                else:
                    p.drawText(20, 64, '等待对手出牌…')
                    nxt = {'left': '左家', 'right': '右家'}.get(self.view.get('next'), '')
                    p.setPen(QColor(235, 238, 250))
                    p.setFont(QFont('Microsoft YaHei UI', 16, QFont.Bold))
                    txt = ('%s 思考中' % nxt) if nxt else ('正在识别手牌…' if self.view.get('next') == 'me' else '对手回合')
                    p.drawText(20, 100, txt)
        elif st == 'bidding':
            p.setPen(QColor(160, 168, 190))
            p.setFont(QFont('Microsoft YaHei UI', 9))
            p.drawText(20, 64, '夺权阶段（决定是否抢军阀）')
            p.setPen(QColor(255, 220, 120))
            p.setFont(QFont('Microsoft YaHei UI', 24, QFont.Bold))
            p.drawText(20, 106, self.view.get('text', ''))
            p.setPen(QColor(150, 158, 180))
            p.setFont(QFont('Microsoft YaHei UI', 8))
            p.drawText(20, 130, self.view.get('sub', ''))
        else:
            p.setPen(QColor(220, 225, 240))
            p.setFont(QFont('Microsoft YaHei UI', 15, QFont.Bold))
            p.drawText(20, 96, self.view.get('text', ''))
            sub = self.view.get('sub') or ('进入对局后自动开始跟踪，轮到你时给出建议' if st == 'waiting' else '')
            if sub:
                p.setPen(QColor(150, 158, 180))
                p.setFont(QFont('Microsoft YaHei UI', 8))
                p.drawText(20, 126, sub)

        # 遮挡暂停提示
        if self.view.get('paused') and st in ('playing', 'bidding'):
            p.setPen(QColor(255, 190, 110))
            p.setFont(QFont('Microsoft YaHei UI', 8))
            p.drawText(20, h - 40, self.view.get('paused_note') or '⏸ 画面被遮挡或转场动画中，识别暂停…')
        elif self.view.get('manual') and st in ('playing', 'bidding'):
            p.setPen(QColor(255, 190, 110))
            p.setFont(QFont('Microsoft YaHei UI', 8))
            p.drawText(20, h - 40, '🔒 手动锁定：%s阶段（F8 恢复自动）' % ('夺权' if st == 'bidding' else '出牌'))
        # 中途接入提示
        if st == 'playing' and self.view.get('partial') and not self.view.get('paused') and not self.view.get('manual'):
            p.setPen(QColor(255, 190, 110))
            p.setFont(QFont('Microsoft YaHei UI', 8))
            p.drawText(20, h - 40, '⚠ 中途接入：本局记录不完整，建议下一局开始前启动')

        # 底部状态行
        y = h - 22
        p.setPen(QColor(150, 158, 180))
        p.setFont(QFont('Microsoft YaHei UI', 8))
        if st == 'playing':
            b3 = self.view.get('bottom3')
            b3s = '底牌 ' + ' '.join(RANK_TEXT.get(c, '?') for c in b3) if b3 else ''
            c = self.view.get('counts') or {}
            pos = {'landlord': '军阀', 'landlord_down': '农民·下家', 'landlord_up': '农民·上家'}.get(self.view.get('my_pos'), '')
            line = '%s · 手牌 %d 张 · 对手 %s/%s' % (
                pos, self.view.get('hand_n', 0), c.get('left', '?'), c.get('right', '?'))
            p.drawText(20, y, line)
            p.drawText(w - 150, y, b3s)
        else:
            p.drawText(20, y, 'F1夺权 F2-5出牌 F7下一局 F8刷新 F9隐藏')

        # 右下角缩放手柄提示线
        p.setPen(QPen(QColor(140, 152, 180, 170), 1.5, Qt.SolidLine, Qt.RoundCap))
        for off in (9, 15, 21):
            p.drawLine(w - off, h - 5, w - 5, h - off)

        p.end()


def main():
    # 单实例：重复双击不再启动第二份
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.CreateMutexW(None, False, 'EndfieldDdzAssistant_SingleInstance_v1')
        if k32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
            return
    except Exception:
        pass
    try:
        sys.excepthook = lambda *a: log('uncaught: ' + ''.join(__import__('traceback').format_exception(*a)))
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('Baijiu.EndfieldDdzTrainer')
        except Exception:
            pass
        app = QApplication(sys.argv)
        app.setWindowIcon(QIcon(ICON_PATH))
        app.setQuitOnLastWindowClosed(False)
        ov = Overlay()
        ov.show()

        worker = Worker()
        worker.updated.connect(ov.set_view)
        th = threading.Thread(target=worker.run, daemon=True)
        th.start()

        # 系统托盘图标
        tray = QSystemTrayIcon(QIcon(ICON_PATH), app)
        tray.setToolTip('斗地主助手 · 环带斗牌')
        menu = QMenu()
        a_show = menu.addAction('显示 / 隐藏  (F9)')
        a_ref = menu.addAction('刷新建议 / 解除手动锁定  (F8)')
        menu.addSeparator()
        a_bid = menu.addAction('强制：夺权阶段  (F1)')
        a_play = menu.addAction('强制：出牌阶段 · 自动认地主  (F2)')
        a_play_me = menu.addAction('强制：出牌阶段 · 我是军阀  (F3)')
        a_play_l = menu.addAction('强制：出牌阶段 · 左家是军阀  (F4)')
        a_play_r = menu.addAction('强制：出牌阶段 · 右家是军阀  (F5)')
        menu.addSeparator()
        a_next = menu.addAction('本局结束·检测下一局  (F7)')
        a_quit = menu.addAction('退出  (F10)')
        tray.setContextMenu(menu)

        def _force():
            worker.force()

        def _toggle():
            if ov.isMinimized() or not ov.isVisible():
                ov.showNormal()
                ov.raise_()
            else:
                ov.hide()
        worker.toggleRequested.connect(_toggle)

        def _next_round():
            worker.next_round()

        def _quit():
            worker.stop()
            tray.hide()
            QApplication.instance().quit()

        a_show.triggered.connect(_toggle)
        a_ref.triggered.connect(_force)
        a_bid.triggered.connect(lambda: worker.force_phase('bidding'))
        a_play.triggered.connect(lambda: worker.force_phase('playing:auto'))
        a_play_me.triggered.connect(lambda: worker.force_phase('playing:me'))
        a_play_l.triggered.connect(lambda: worker.force_phase('playing:left'))
        a_play_r.triggered.connect(lambda: worker.force_phase('playing:right'))
        a_next.triggered.connect(_next_round)
        a_quit.triggered.connect(_quit)
        tray.activated.connect(lambda reason: _toggle() if reason == QSystemTrayIcon.Trigger else None)
        tray.show()

        # 全局热键（失败不影响主功能）
        try:
            import keyboard
            keyboard.add_hotkey('F1', lambda: worker.force_phase('bidding'))
            keyboard.add_hotkey('F2', lambda: worker.force_phase('playing:auto'))
            keyboard.add_hotkey('F3', lambda: worker.force_phase('playing:me'))
            keyboard.add_hotkey('F4', lambda: worker.force_phase('playing:left'))
            keyboard.add_hotkey('F5', lambda: worker.force_phase('playing:right'))
            keyboard.add_hotkey('F7', _next_round)
            keyboard.add_hotkey('F8', _force)
            keyboard.add_hotkey('F9', lambda: worker.toggleRequested.emit())
            keyboard.add_hotkey('F10', _quit)
        except Exception as e:  # noqa
            log('hotkey unavailable: %r' % (e,))

        sys.exit(app.exec())
    except SystemExit:
        raise
    except Exception:
        import traceback
        log('fatal: ' + traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
