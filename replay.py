# -*- coding: utf-8 -*-
"""离线回放：对一组帧跑 vision -> tracker -> engine，打印牌局重建过程。"""
import glob
import os
import sys
import time

import cv2
import numpy as np

import vision
from tracker import GameTracker, signature, me_position, next_seat, SEATS, pos_of

HERE = os.path.dirname(os.path.abspath(__file__))


def load_frames(kind):
    if kind == 'seq':
        files = sorted(glob.glob(os.path.join(HERE, 'shots', 'seq', 'f_*.png')))
        for f in files:
            im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
            yield os.path.basename(f), im
    elif kind in ('vid', 'vid3', 'vid4', 'real1', 'real2'):
        sub = 'vid3' if kind == 'vid' else kind
        files = sorted(glob.glob(os.path.join(HERE, 'shots', sub, 'v_*.jpg')))
        if not files:
            files = sorted(glob.glob(os.path.join(os.environ.get('TEMP', ''), 'ddzchk', sub, 'v_*.jpg')))
        for f in files:
            im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
            if im.shape[1] != 2560:
                im = cv2.resize(im, (2560, 1600), interpolation=cv2.INTER_CUBIC)
            yield os.path.basename(f), im


def fmt_action(a):
    if a == 'PASS':
        return '不出'
    if not a:
        return '??'
    return ''.join(str(x) if x else '?' for x in a)


def main(kind='vid', use_engine=True):
    engine = None
    if use_engine:
        from engine import DdzEngine
        engine = DdzEngine()
    tr = GameTracker()
    prev_sig = None
    accepted = 0
    last_phase = None
    last_advised = -1
    t0 = time.time()
    for name, fr in load_frames(kind):
        exp = list(tr.my_hand) if tr.my_hand else None
        obs = vision.observe(fr, expect_hand=exp)
        accepted += 1
        n_hist = len(tr.history)
        tr.update(obs)
        if tr.phase != last_phase:
            print('[%s] phase: %s -> %s  landlord=%s partial=%s hand=%s' % (
                name, last_phase, tr.phase, tr.landlord, tr.partial,
                ''.join(tr.my_hand) if tr.my_hand else None))
            last_phase = tr.phase
        if len(tr.history) > n_hist:
            for seat, act in tr.history[n_hist:]:
                pos = pos_of(seat, tr.landlord) if tr.landlord else '?'
                print('[%s] %-5s %-10s %-14s | next=%s' % (name, seat, fmt_action(act), pos, tr.next_actor))
        if tr.phase == 'playing' and tr.next_actor == 'me' and tr.my_hand and engine and len(tr.history) != last_advised:
            last_advised = len(tr.history)
            try:
                res = engine.suggest(me_position(tr.landlord), tr.my_hand, tr.history_for_engine(), tr.bottom3)
                print('        >>> [%s] 建议: %s (%s) 胜率 %.0f%% | 我手牌 %s' % (
                    name, res['text'], res['type'], res['win_prob'] * 100, ' '.join(tr.my_hand)))
            except Exception as e:
                print('        >>> engine error', repr(e))
        if getattr(tr, 'broken', False):
            print('[%s] !!! tracker broken: 对手出牌超时仍读不可靠' % name)
            break
        if tr.phase == 'over' and tr.result:
            print('[%s] RESULT %s' % (name, tr.result))
            tr.result = None
            # 允许下一次 idle->新局
    print('frames accepted(stable):', accepted, 'time %.1fs' % (time.time() - t0))
    print('FINAL history:')
    for seat, act in tr.history:
        print('   %-5s %s' % (seat, fmt_action(act)))
    print('landlord', tr.landlord, 'next', tr.next_actor, 'phase', tr.phase, 'my_hand', tr.my_hand)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'vid', use_engine='--no-engine' not in sys.argv)
