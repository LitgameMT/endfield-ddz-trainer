# -*- coding: utf-8 -*-
"""
engine.py 自检：
用 DouZero 官方 GameEnv 随机发牌打完整对局，每一步同时让
  (a) 官方 DeepAgent 在「上帝视角 infoset」上决策（基准）
  (b) 我们的 DdzEngine 只用「我方可见信息」重建状态后决策
比较两者动作是否完全一致；一致 => 状态重建与编码无误。
同时统计单次决策耗时。
"""
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from douzero.env.game import GameEnv
from douzero.evaluation.deep_agent import DeepAgent

from engine import CYCLE, POSITIONS, DdzEngine, cards_to_text

MODEL_DIR = os.path.join(HERE, 'models', 'douzero_WP')


class PerspectiveAgent:
    def __init__(self, engine, ref, position, deal, stats):
        self.engine = engine
        self.ref = ref
        self.position = position
        self.deal = deal
        self.stats = stats

    def act(self, infoset):
        seq = [list(a) for a in infoset.card_play_action_seq]
        history = [(CYCLE[i % 3], seq[i]) for i in range(len(seq))]
        t0 = time.perf_counter()
        res = self.engine.suggest(self.position, list(infoset.player_hand_cards),
                                  history, self.deal['three_landlord_cards'])
        dt = time.perf_counter() - t0
        ref_act = list(self.ref.act(infoset))
        ok = list(res['action']) == ref_act
        self.stats['n'] += 1
        self.stats['lat'].append(dt)
        if not ok:
            self.stats['mismatch'].append({
                'pos': self.position,
                'hand': cards_to_text(infoset.player_hand_cards),
                'history': [cards_to_text(a) for a in seq],
                'ours': res['text'], 'ref': cards_to_text(ref_act),
            })
        return res['action']


def run_game(engine, refs, deal, stats):
    players = {p: PerspectiveAgent(engine, refs[p], p, deal, stats) for p in POSITIONS}
    env = GameEnv(players)
    env.card_play_init(deal)
    steps = 0
    while not env.game_over:
        env.step()
        steps += 1
        if steps > 400:
            raise RuntimeError('对局未正常结束')
    return env.get_winner(), steps


def main(n_games=5, seed=20261230):
    rng = random.Random(seed)
    deck = []
    for i in range(3, 15):
        deck.extend([i] * 4)
    deck.extend([17] * 4)
    deck.extend([20, 30])

    t0 = time.perf_counter()
    engine = DdzEngine()
    print('engine loaded in %.2fs (variant=%s, device=%s)' % (time.perf_counter() - t0, engine.variant, engine.device))
    refs = {p: DeepAgent(p, os.path.join(MODEL_DIR, p + '.ckpt')) for p in POSITIONS}

    stats = {'n': 0, 'lat': [], 'mismatch': []}
    wins = {'landlord': 0, 'farmer': 0}
    t_all = time.perf_counter()
    for g in range(n_games):
        d = deck.copy()
        rng.shuffle(d)
        deal = {'landlord': sorted(d[:20]), 'landlord_up': sorted(d[20:37]),
                'landlord_down': sorted(d[37:54]), 'three_landlord_cards': sorted(d[17:20])}
        winner, steps = run_game(engine, refs, deal, stats)
        wins['landlord' if winner == 'landlord' else 'farmer'] += 1
        print('game %d: winner=%s steps=%d' % (g + 1, winner, steps))

    lat = np.array(stats['lat']) * 1000
    print('---')
    print('decisions: %d, mismatch: %d' % (stats['n'], len(stats['mismatch'])))
    print('latency ms: mean=%.1f p50=%.1f p95=%.1f max=%.1f' % (
        lat.mean(), np.percentile(lat, 50), np.percentile(lat, 95), lat.max()))
    print('total %.1fs' % (time.perf_counter() - t_all))
    for m in stats['mismatch'][:5]:
        print('MISMATCH', m)
    return 0 if not stats['mismatch'] else 1


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    sys.exit(main(n))
