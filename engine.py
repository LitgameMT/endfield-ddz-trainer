# -*- coding: utf-8 -*-
"""
DouZero 决策引擎封装 —— 终末地斗地主辅助

对外只暴露一个类 DdzEngine：

    eng = DdzEngine()                                # 默认加载 models/douzero_WP
    res = eng.suggest(position='landlord',           # 'landlord' / 'landlord_up' / 'landlord_down'
                      my_hand='33456789TJQKA2XD',
                      history=['3', '44', '', '5'],  # 从地主第一手开始按出牌顺序；'' 表示不出
                      landlord_cards='3DQ')

    res['text']       推荐出的牌，如 '3 3 4 5 6'，或 '不出'
    res['action']     内部牌值列表（env 编码）
    res['win_prob']   模型估计的胜率 0~1
    res['candidates'] 前几名候选 [(text, prob, type_name), ...]
    res['forced']     是否唯一合法动作

牌面编码（与 DouZero env 一致）：
    3..14 -> 3..A，17 -> 2，20 -> 小王(X)，30 -> 大王(D)
牌面文本：'3'..'10','J','Q','K','A','2','X'(小王),'D'(大王)，大小写不敏感，可带空格。

位置约定（出牌顺序）：landlord -> landlord_down -> landlord_up -> landlord
    landlord_up   地主上家（我坐在他下家，他先出、我后出）
    landlord_down 地主下家（我先出、他后出）
"""
import os

import numpy as np
import torch

from douzero.dmc.models import model_dict
from douzero.env import move_detector as md
from douzero.env import move_selector as ms
from douzero.env.env import get_obs
from douzero.env.game import InfoSet, bombs
from douzero.env.move_generator import MovesGener

POSITIONS = ('landlord', 'landlord_up', 'landlord_down')
# 出牌顺序：地主先出，然后下家，再上家
CYCLE = ('landlord', 'landlord_down', 'landlord_up')

CHAR2CARD = {
    '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9, 'T': 10,
    'J': 11, 'Q': 12, 'K': 13, 'A': 14, '2': 17, 'X': 20, 'D': 30,
}
CARD2CHAR = {v: k for k, v in CHAR2CARD.items()}
CARD2TEXT = {3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9', 10: '10',
             11: 'J', 12: 'Q', 13: 'K', 14: 'A', 17: '2', 20: '小王', 30: '大王'}

DECK = []
for _i in range(3, 15):
    DECK.extend([_i] * 4)
DECK.extend([17] * 4)
DECK.extend([20, 30])

TYPE_NAMES = {
    md.TYPE_0_PASS: '不出',
    md.TYPE_1_SINGLE: '单张',
    md.TYPE_2_PAIR: '对子',
    md.TYPE_3_TRIPLE: '三张',
    md.TYPE_4_BOMB: '炸弹',
    md.TYPE_5_KING_BOMB: '王炸',
    md.TYPE_6_3_1: '三带一',
    md.TYPE_7_3_2: '三带二',
    md.TYPE_8_SERIAL_SINGLE: '顺子',
    md.TYPE_9_SERIAL_PAIR: '连对',
    md.TYPE_10_SERIAL_TRIPLE: '飞机',
    md.TYPE_11_SERIAL_3_1: '飞机带单',
    md.TYPE_12_SERIAL_3_2: '飞机带对',
    md.TYPE_13_4_2: '四带二',
    md.TYPE_14_4_22: '四带两对',
    md.TYPE_15_WRONG: '非法牌型',
}


# ----------------------------------------------------------------------------
# 牌面文本 <-> 内部牌值
# ----------------------------------------------------------------------------
def parse_cards(cards):
    """把牌面文本/列表转成排好序的内部牌值列表。"""
    if cards is None:
        return []
    if isinstance(cards, (list, tuple)):
        if all(isinstance(c, (int, np.integer)) for c in cards):
            return sorted(int(c) for c in cards)
        cards = ' '.join(str(c) for c in cards)
    s = str(cards).strip()
    if not s or s in ('不出', 'pass', 'PASS', '过'):
        return []
    tokens = s.split()
    out = []
    for tok in tokens:
        if tok in ('10',):
            out.append(10)
            continue
        if tok in ('小王', 'X', 'x', '王'):
            out.append(20)
            continue
        if tok in ('大王', 'D', 'd'):
            out.append(30)
            continue
        i = 0
        while i < len(tok):
            ch = tok[i]
            if ch == '1' and i + 1 < len(tok) and tok[i + 1] == '0':
                out.append(10)
                i += 2
                continue
            key = ch.upper() if ch.isalpha() else ch
            if key not in CHAR2CARD:
                raise ValueError('无法识别的牌: %r (来自 %r)' % (tok, cards))
            out.append(CHAR2CARD[key])
            i += 1
    return sorted(out)


def cards_to_text(cards, compact=False):
    """内部牌值 -> 文本。compact=True 时 '10' 也连写，用于日志/比对。"""
    if not cards:
        return '不出'
    names = [CARD2TEXT[c] for c in sorted(cards)]
    if compact:
        return ''.join(CARD2CHAR[c] for c in sorted(cards))
    return ' '.join(names)


def move_type_name(action):
    if not action:
        return '不出'
    return TYPE_NAMES.get(md.get_move_type(list(action))['type'], '未知牌型')


# ----------------------------------------------------------------------------
# 合法动作生成（照搬 DouZero GameEnv.get_legal_card_play_actions 的分支逻辑）
# ----------------------------------------------------------------------------
def rival_move_of(seq):
    """从动作序列求当前需要压过的牌：数末尾连续 PASS 数——
    末尾无 PASS 或 1 个 PASS 时压最后一手非空牌；连续 >=2 个 PASS 表示上一墩已结束，进入自由出牌。
    （比只看 seq[-1]/seq[-2] 更稳：即使混入第 3 个多余 PASS 也不会把炸弹误判成自由出牌。）"""
    trailing = 0
    for a in reversed(seq or []):
        if a:
            break
        trailing += 1
    if trailing >= 2:
        return []
    for a in reversed(seq or []):
        if a:
            return list(a)
    return []


def legal_actions(hand, seq):
    """hand: 我方手牌(内部牌值)；seq: 出牌顺序的历史动作列表（[] 表示不出）。"""
    mg = MovesGener(sorted(hand))
    rival_move = rival_move_of(seq)
    rival_type = md.get_move_type(list(rival_move))
    rival_move_type = rival_type['type']
    rival_move_len = rival_type.get('len', 1)
    moves = []

    if rival_move_type == md.TYPE_0_PASS:
        moves = mg.gen_moves()
    elif rival_move_type == md.TYPE_1_SINGLE:
        moves = ms.filter_type_1_single(mg.gen_type_1_single(), rival_move)
    elif rival_move_type == md.TYPE_2_PAIR:
        moves = ms.filter_type_2_pair(mg.gen_type_2_pair(), rival_move)
    elif rival_move_type == md.TYPE_3_TRIPLE:
        moves = ms.filter_type_3_triple(mg.gen_type_3_triple(), rival_move)
    elif rival_move_type == md.TYPE_4_BOMB:
        moves = ms.filter_type_4_bomb(mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb(), rival_move)
    elif rival_move_type == md.TYPE_5_KING_BOMB:
        moves = []
    elif rival_move_type == md.TYPE_6_3_1:
        moves = ms.filter_type_6_3_1(mg.gen_type_6_3_1(), rival_move)
    elif rival_move_type == md.TYPE_7_3_2:
        moves = ms.filter_type_7_3_2(mg.gen_type_7_3_2(), rival_move)
    elif rival_move_type == md.TYPE_8_SERIAL_SINGLE:
        moves = ms.filter_type_8_serial_single(mg.gen_type_8_serial_single(repeat_num=rival_move_len), rival_move)
    elif rival_move_type == md.TYPE_9_SERIAL_PAIR:
        moves = ms.filter_type_9_serial_pair(mg.gen_type_9_serial_pair(repeat_num=rival_move_len), rival_move)
    elif rival_move_type == md.TYPE_10_SERIAL_TRIPLE:
        moves = ms.filter_type_10_serial_triple(mg.gen_type_10_serial_triple(repeat_num=rival_move_len), rival_move)
    elif rival_move_type == md.TYPE_11_SERIAL_3_1:
        moves = ms.filter_type_11_serial_3_1(mg.gen_type_11_serial_3_1(repeat_num=rival_move_len), rival_move)
    elif rival_move_type == md.TYPE_12_SERIAL_3_2:
        moves = ms.filter_type_12_serial_3_2(mg.gen_type_12_serial_3_2(repeat_num=rival_move_len), rival_move)
    elif rival_move_type == md.TYPE_13_4_2:
        moves = ms.filter_type_13_4_2(mg.gen_type_13_4_2(), rival_move)
    elif rival_move_type == md.TYPE_14_4_22:
        moves = ms.filter_type_14_4_22(mg.gen_type_14_4_22(), rival_move)

    if rival_move_type not in (md.TYPE_0_PASS, md.TYPE_4_BOMB, md.TYPE_5_KING_BOMB):
        moves = moves + mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb()

    if len(rival_move) != 0:  # 对手出过牌，可以选择不出
        moves = moves + [[]]

    for m in moves:
        m.sort()
    return moves


def _normalize_history(history):
    """history 支持两种写法：
    1) [(position, action), ...]  —— 直接给出每个动作是谁出的
    2) [action, action, ...]      —— 只给动作，按 地主→下家→上家 循环推断位置
    action 可以是文本('33456'/'')、列表、或 None。
    返回 (positions, seq)
    """
    positions, seq = [], []
    for i, item in enumerate(history or []):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) and item[0] in POSITIONS:
            pos, act = item
        else:
            pos, act = CYCLE[i % 3], item
        positions.append(pos)
        seq.append(parse_cards(act))
    return positions, seq


# ----------------------------------------------------------------------------
# 引擎
# ----------------------------------------------------------------------------
class DdzEngine:
    def __init__(self, model_dir=None, variant='douzero_WP', device='cpu'):
        if model_dir is None:
            model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
        self.variant = variant
        self.device = torch.device(device)
        self.models = {}
        for pos in POSITIONS:
            path = os.path.join(model_dir, variant, pos + '.ckpt')
            model = model_dict[pos]()
            state = torch.load(path, map_location='cpu')
            sd = model.state_dict()
            sd.update({k: v for k, v in state.items() if k in sd})
            model.load_state_dict(sd)
            model.eval()
            model.to(self.device)
            self.models[pos] = model

    # -- 构造 DouZero 视角的信息集（只用我方可见信息） -------------------------
    def build_infoset(self, position, my_hand, history, landlord_cards=None):
        if position not in POSITIONS:
            raise ValueError('position 必须是 %s 之一' % (POSITIONS,))
        hand = parse_cards(my_hand)
        positions, seq = _normalize_history(history)
        if seq and any(len(a) > 0 for a in seq) and positions[0] != 'landlord':
            # 第一手必须是地主出的（若调用方显式给了位置，信任调用方）
            pass

        played = {p: [] for p in POSITIONS}
        last_move_dict = {p: [] for p in POSITIONS}
        bomb_num = 0
        last_pid = 'landlord'
        for pos, act in zip(positions, seq):
            if act and md.get_move_type(list(act))['type'] == md.TYPE_15_WRONG:
                raise ValueError('牌局记录含非法牌型: %s' % act)
            last_move_dict[pos] = list(act)
            played[pos] += act
            if act:
                last_pid = pos
            if act in bombs:
                bomb_num += 1

        last_move = rival_move_of(seq)
        last_two_moves = [[], []]
        for a in seq[-2:]:
            last_two_moves = (last_two_moves + [list(a)])[-2:]

        # 其余两家手牌并集 = 整副牌 - 我的手牌 - 已经打出的所有牌（纯记牌可得）
        remain = list(DECK)
        for c in hand:
            if c in remain:
                remain.remove(c)
        for p in POSITIONS:
            for c in played[p]:
                if c in remain:
                    remain.remove(c)

        from collections import Counter as _Counter
        for _p in POSITIONS:
            for _c, _n in _Counter(played[_p]).items():
                if _n > 4:
                    raise ValueError('牌局记录异常: %s 的点数 %s 出现 %d 次' % (_p, _c, _n))
        num_left = {
            'landlord': 20 - len(played['landlord']),
            'landlord_up': 17 - len(played['landlord_up']),
            'landlord_down': 17 - len(played['landlord_down']),
        }

        info = InfoSet(position)
        info.player_position = position
        info.player_hand_cards = list(hand)
        info.num_cards_left_dict = num_left
        info.three_landlord_cards = list(parse_cards(landlord_cards)) if landlord_cards else []
        info.card_play_action_seq = [list(a) for a in seq]
        info.other_hand_cards = remain
        info.legal_actions = legal_actions(hand, seq)
        info.last_move = list(last_move)
        info.last_two_moves = last_two_moves
        info.last_move_dict = last_move_dict
        info.played_cards = played
        info.all_handcards = None
        info.last_pid = last_pid
        info.bomb_num = bomb_num
        return info

    # -- 推荐 ----------------------------------------------------------------
    def suggest(self, position, my_hand, history, landlord_cards=None, topk=4):
        info = self.build_infoset(position, my_hand, history, landlord_cards)
        acts = info.legal_actions
        if not acts:
            raise RuntimeError('没有合法动作，状态识别可能有误')

        obs = get_obs(info)
        z = torch.from_numpy(obs['z_batch']).float().to(self.device)
        x = torch.from_numpy(obs['x_batch']).float().to(self.device)
        with torch.no_grad():
            values = self.models[position].forward(z, x, return_value=True)['values']
        values = values.detach().cpu().numpy().reshape(-1)
        # WP 模型输出在 [-1,1]，线性映射成胜率
        probs = np.clip((values + 1.0) / 2.0, 0.0, 1.0)

        order = np.argsort(-values)
        best = int(order[0])
        candidates = []
        for idx in order[:max(1, topk)]:
            a = acts[int(idx)]
            candidates.append({
                'text': cards_to_text(a),
                'action': list(a),
                'prob': float(probs[int(idx)]),
                'type': move_type_name(a),
            })
        best_act = list(acts[best])
        return {
            'position': position,
            'action': best_act,
            'text': cards_to_text(best_act),
            'type': move_type_name(best_act),
            'win_prob': float(probs[best]),
            'candidates': candidates,
            'forced': len(acts) == 1,
            'n_legal': len(acts),
            'my_hand': list(info.player_hand_cards),
        }
