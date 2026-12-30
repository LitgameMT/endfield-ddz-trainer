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
            'last_move': list(info.last_move),
        }


# ----------------------------------------------------------------------------
# 出牌思路说明（纯本地规则解释，基于局面/牌型/张数/胜率差，不联网、零额外推理耗时）
# ----------------------------------------------------------------------------
def _can_finish_in_one(cards):
    if not cards:
        return True
    try:
        return md.get_move_type(list(cards))['type'] != md.TYPE_15_WRONG
    except Exception:
        return False


def explain_move(res, counts=None, my_pos=None, landlord_seat=None,
                 rival_seat=None, rival_count=None):
    """根据 suggest() 的结果和当前局面生成 1~2 句简短的出牌思路说明（中文，约 30~60 字）。"""
    from collections import Counter

    act = list(res.get('action') or [])
    atype = res.get('type') or ''
    prob = float(res.get('win_prob') or 0.0)
    n_legal = int(res.get('n_legal') or 0)
    cands = res.get('candidates') or []
    last_move = list(res.get('last_move') or [])
    last_type = move_type_name(last_move) if last_move else ''

    hand = Counter(int(c) for c in (res.get('my_hand') or []))
    for c in act:
        if hand[c] > 1:
            hand[c] -= 1
        else:
            hand.pop(c, None)
    rem = sum(hand.values())
    rem_cards = sorted(hand.elements())
    can_next_one = bool(rem) and _can_finish_in_one(rem_cards)

    seat_cn = {'left': '左家', 'right': '右家'}.get(rival_seat, '对手')
    rival_is_partner = bool(my_pos and my_pos != 'landlord'
                            and rival_seat in ('left', 'right')
                            and landlord_seat and rival_seat != landlord_seat)

    # 胜率与第二候选的差距（一手清完或胜率极高时不啰嗦对比）
    tail = ''
    if len(cands) >= 2 and prob < 0.985:
        gap = (prob - float(cands[1].get('prob') or 0.0)) * 100.0
        if gap >= 8.0:
            tail = '比备选方案胜率领先约 %d 个点。' % int(round(gap))

    main = ''
    # 1) 建议不出
    if not act:
        if last_move and atype == '不出' and last_type in ('炸弹', '王炸') and n_legal <= 1:
            main = '对手甩出%s，手里没有更大的炸弹能压，省下实力不硬拼。' % last_type
        elif rival_is_partner:
            main = '%s的%s占着牌权，不拆自己的牌去压同伴，让他继续往下走。' % (seat_cn, last_type or '牌')
        elif n_legal <= 1:
            main = '手里没有能压过对手%s的牌，硬拆也管不上，保留整牌等下一轮机会。' % (last_type or '牌')
        else:
            alt = next((c for c in cands if c.get('action')), None)
            if alt is not None:
                main = '虽然能用「%s」压过，但容易拆乱牌型、胜率仅 %d%%，留好整牌和大牌后手更划算。' % (
                    alt.get('text', ''), int(round(float(alt.get('prob') or 0) * 100)))
            else:
                main = '能压但需要拆散好牌、收益不高，留大牌控后手，等能接手整手牌时再出。'
        return (main + (' ' + tail if tail and len(main) < 38 else '')).strip()

    # 2) 出炸弹 / 王炸
    if atype in ('炸弹', '王炸'):
        if rem == 0:
            main = '炸弹把手牌一次全部清完，直接锁定胜局！' if prob >= 0.9 else '用炸弹把所有手牌一次清完，全力冲下这一把。'
        elif can_next_one:
            main = '炸完只剩 %d 张且能一手走完，用%s抢下牌权后直接连续收尾。' % (rem, atype)
        elif not last_move:
            main = '主动甩%s确立绝对牌权，先把难处理的组合清掉，接下来按自己的节奏出牌。' % atype
        else:
            main = '对手这手威胁较大，用%s强行夺回出牌权，打断对方节奏、把主动权抢回来。' % atype
        return (main + (' ' + tail if tail and len(main) < 34 else '')).strip()

    # 3) 自由出牌（无人可压，轮到我领出）
    if not last_move:
        if rem == 0:
            main = '手里只剩这一手，直接全部打出锁定胜局！' if prob >= 0.9 else '只剩最后一手牌了，直接打出争取一把收掉。'
        elif can_next_one:
            main = '这手先出完这组，剩下 %d 张还能一手走完，牌权在手直接冲。' % rem
        elif rem <= 4:
            main = '出完只剩 %d 张，先把手牌精简到短牌冲刺，不给对手拦截的机会。' % rem
        elif len(act) >= 5:
            main = '优先把整手%s甩出，一次清掉 %d 张大幅减少零散小牌，比拆成单张划算。' % (atype, len(act))
        elif atype == '单张' and act[0] <= 12:
            main = '先出小单张探路，把 2、王和炸弹留作后手大牌，关键时刻再收牌权。'
        elif atype == '对子':
            if act[0] <= 11:
                main = '先出小对子试探外面大小，大牌留着回手，避免小对子卡在最后走不掉。'
            else:
                main = '用较大的对子先占住牌权，随后顺势带出手里的零散小牌。'
        else:
            main = '先把带牌/整手组合处理掉，减少零散单张，让剩余手牌结构更整齐。'
        return (main + (' ' + tail if tail and len(main) < 34 else '')).strip()

    # 4) 跟牌压对手
    if rem == 0:
        main = '这手刚好走完最后几张牌，直接压牌锁定胜局！' if prob >= 0.9 else '这手压过去刚好把最后几张牌走完，冲牌！'
    elif rival_count is not None and rival_count <= 2:
        main = '%s只剩 %d 张了，这手必须顶住压住，绝不能放他下一手直接走完！' % (seat_cn, rival_count)
    elif rival_count is not None and rival_count <= 5:
        main = '%s只剩 %d 张临近出完，优先压死打断他的节奏，别给他顺势溜走的机会。' % (seat_cn, rival_count)
    elif can_next_one:
        main = '压住对手后只剩 %d 张还能一手出完，顺势把这一手牌权转成胜势。' % rem
    elif atype == last_type:
        main = '用%s刚好压过对手的%s，花最小代价抢回出牌权，把大牌留到更关键的时候。' % (atype, last_type)
    else:
        main = '用%s压过对手的%s，把出牌权拿回自己手里，方便后续整手组合出牌。' % (atype, last_type)
    return (main + (' ' + tail if tail and len(main) < 34 else '')).strip()
