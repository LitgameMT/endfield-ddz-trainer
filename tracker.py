# -*- coding: utf-8 -*-
"""
牌局跟踪器：把逐帧识别结果（vision.observe）串成完整牌局状态。

座位：'me'(下) / 'left'(左) / 'right'(右)
出牌顺序（实测）：me -> left -> right -> me
身份：军阀=绿色星标（地主），拓荒者=黄色镐标（农民）
DouZero 位置：landlord / landlord_down(地主下家，即下一个出牌的人) / landlord_up(地主上家)
"""
from collections import Counter

from douzero.env import move_detector as md

SEATS = ('me', 'left', 'right')
CYCLE = ('me', 'left', 'right')
RANK_ORDER = {'3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9, '10': 10,
              'J': 11, 'Q': 12, 'K': 13, 'A': 14, '2': 15, 'X': 16, 'D': 17}


def next_seat(seat):
    return CYCLE[(CYCLE.index(seat) + 1) % 3]


def prev_seat(seat):
    return CYCLE[(CYCLE.index(seat) - 1) % 3]


def pos_of(seat, landlord):
    if landlord not in CYCLE:   # 身份尚未识别时的兜底，避免崩溃
        return 'landlord'
    if seat == landlord:
        return 'landlord'
    if next_seat(landlord) == seat:
        return 'landlord_down'
    return 'landlord_up'


def me_position(landlord):
    return pos_of('me', landlord)


def order_from(first):
    """按出牌顺序排列三家：从 first 开始。"""
    i = CYCLE.index(first)
    return [CYCLE[(i + k) % 3] for k in range(3)]


def clean_douzero_seq(items, partial=False):
    """把 [(key, action)] 过滤成符合斗地主出牌规则的序列（供引擎、回合推算共用）：
    - 只有本墩桌上已有活牌（刚出过非 PASS 牌）时才允许 PASS；
    - 连续 PASS 最多 2 个（第 3 个 PASS 或新一轮首出 PASS 都丢弃）；
    - partial=True 时允许开头带 PASS（中途接入、前面牌局未记录）。
    返回过滤后的新列表（元素仍是原元组）。"""
    out = []
    can_pass = bool(partial)
    pass_run = 0
    for item in items:
        act = item[1]
        if act == 'PASS' or not act:
            if not can_pass or pass_run >= 2:
                continue
            pass_run += 1
            out.append(item)
            if pass_run >= 2:
                can_pass = False
        else:
            can_pass = True
            pass_run = 0
            out.append(item)
    return out


RANK2ENV = {'3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9, '10': 10,
            'J': 11, 'Q': 12, 'K': 13, 'A': 14, '2': 17, 'X': 20, 'D': 30}
ALL_RANKS = list(RANK2ENV.keys())


def _env_cards(action):
    return sorted(RANK2ENV[r] for r in action if r in RANK2ENV)


def move_type(action):
    if not action:
        return md.TYPE_0_PASS
    return md.get_move_type(_env_cards(action))['type']


def is_legal_move(action):
    return bool(action) and len(_env_cards(action)) == len(action) and move_type(action) != md.TYPE_15_WRONG


def beats(a, rival):
    if not rival:
        return True
    ta = md.get_move_type(_env_cards(a))
    tr = md.get_move_type(_env_cards(rival))
    if ta['type'] == md.TYPE_15_WRONG:
        return False
    if ta['type'] == md.TYPE_5_KING_BOMB:
        return True
    if ta['type'] == md.TYPE_4_BOMB:
        return tr['type'] not in (md.TYPE_4_BOMB, md.TYPE_5_KING_BOMB) or ta['rank'] > tr['rank']
    if tr['type'] in (md.TYPE_4_BOMB, md.TYPE_5_KING_BOMB):
        return False
    return (ta['type'] == tr['type'] and ta.get('len', 1) == tr.get('len', 1)
            and ta['rank'] > tr['rank'])


def repair_action(action, rival, scores=None):
    """识别出的牌不合法/压不住时，尝试改一张牌修正为最可能的合法动作。"""
    if is_legal_move(action) and beats(action, rival):
        return action, False
    n = len(action)
    order = list(range(n))
    if scores and len(scores) == n:
        order.sort(key=lambda i: scores[i])
    for i in order:
        for rk in ALL_RANKS:
            if rk == action[i]:
                continue
            cand = list(action)
            cand[i] = rk
            if is_legal_move(cand) and beats(cand, rival):
                return cand, True
    return action, False


def _is_submultiset(a, b):
    ca, cb = Counter(a), Counter(b)
    return all(cb[k] >= v for k, v in ca.items())


def hand_diff(before, after):
    """before 去掉 after 后剩下的牌 = 我出的牌。"""
    c = Counter(before)
    c.subtract(Counter(after))
    out = []
    for rk, n in c.items():
        if n > 0:
            out.extend([rk] * n)
    return sorted(out, key=lambda r: RANK_ORDER.get(r, 99))


def signature(obs):
    """用于去抖：连续两帧签名一致才认为画面稳定。"""
    h = obs['hand']
    z = obs['zones']
    return (
        h['n'], tuple(h['ranks']) if h['ok'] else None,
        obs['counts']['me'], obs['counts']['left'], obs['counts']['right'],
        tuple(obs['badges'][s] for s in SEATS),
        tuple((z[s]['state'], tuple(z[s]['ranks']) if z[s]['state'] == 'cards' else None) for s in SEATS),
        obs['bottom3']['hidden'], tuple(obs['bottom3']['ranks']),
    )


class GameTracker:
    def __init__(self):
        self.phase = 'idle'   # idle | bidding | playing | over
        self.partial = False
        self.out_count = 0
        self._idle_sig = None
        self._idle_cnt = 0
        self._reset_round()
        self.phase = 'idle'

    def _reset_round(self):
        self.partial = False
        self.landlord = None
        self.history = []          # [(seat, action)] action: list[str] 或 'PASS'
        self.my_hand = None
        self.bottom3 = None
        self.counts = {}
        self.next_actor = None
        self.zone_disp = {s: None for s in SEATS}
        self.result = None
        self.last_action = None
        self.repaired = []
        self._pending_drop = 0
        self._pend_cand = None
        self._pend_cnt = 0
        self._pend_wait = 0
        self.pending = None
        self.broken = False
        self.broken_info = None
        self.hand_syncing = False
        self.manual_hold = None      # 用户手动锁定：'bidding' | 'playing' | None
        self._banner_start = False   # 见过“对局开始”横幅：夺权已结束，确定进入出牌阶段
        self._banner_bid = False     # 见过“夺权”横幅：本局正处于夺权阶段
        self._phantom = {}
        self._pend_hand = None
        self._pend_hand_cnt = 0
        # PASS 新鲜度：别人回合里残留的“放弃”气泡不算本回合新出的 PASS
        self.pass_fresh = {s: True for s in SEATS}
        self._pass_turn_tag = None
        self._exp_pass_frames = 0

    def _can_append_pass(self):
        """DouZero 规则约束：只有本墩有活牌（已出非 PASS）且连续 PASS <2 时才可再记 PASS。"""
        can_pass = bool(self.partial)
        pass_run = 0
        for _s, a in self.history:
            if a == 'PASS' or not a:
                if not can_pass or pass_run >= 2:
                    continue
                pass_run += 1
                if pass_run >= 2:
                    can_pass = False
            else:
                can_pass = True
                pass_run = 0
        return can_pass

    def _append_pass(self, seat):
        if not self._can_append_pass():
            return False
        self.history.append((seat, 'PASS'))
        self.last_action = (seat, 'PASS')
        self.zone_disp[seat] = 'PASS'
        self.pass_fresh[seat] = False
        return True

    def _rival_action(self, seat):
        for s, act in reversed(self.history):
            if act != 'PASS' and act:
                return act if s != seat else None
        return None

    def on_banner(self, banner):
        """转场横幅是阶段切换的权威信号（横幅帧本身会挡住张数/牌区，所以单独喂进来）：
        '夺权' → 夺权阶段；'对局开始' → 夺权结束、进入出牌阶段。"""
        if banner == 'playing':
            self._banner_start = True
            if self.manual_hold == 'bidding':
                self.manual_hold = None   # 横幅是权威信号：游戏已经进对局了
        elif banner == 'bidding':
            self._banner_bid = True
            if self.manual_hold == 'playing':
                self.manual_hold = None

    # ---------------- 手动强制阶段（快捷键用） ----------------
    def _obs_hand(self, obs):
        h = obs.get('hand') or {}
        ranks = list(h.get('ranks') or [])
        if h.get('ok') and ranks and all(ranks):
            return ranks
        if self.my_hand and (not h.get('n') or len(self.my_hand) == h.get('n')):
            return list(self.my_hand)
        return list(self.my_hand) if self.my_hand else None

    def _obs_counts(self, obs, hand):
        raw = obs.get('counts') or {}
        out = {}
        for s in SEATS:
            v = raw.get(s)
            if s == 'me' and hand:
                v = len(hand)
            out[s] = 0 if v is None else v
        return out

    def _take_bottom3(self, obs):
        b3 = obs.get('bottom3') or {}
        if b3 and not b3.get('hidden', True) and b3.get('ranks') and all(b3['ranks']):
            self.bottom3 = list(b3['ranks'])

    def force_bidding(self, obs):
        """手动强制回到“夺权阶段”（F1）。保留当前手牌，丢弃之前的出牌记录。"""
        hand = self._obs_hand(obs)
        if not hand:
            return False
        self._reset_round()
        self.my_hand = list(hand)
        self.counts = self._obs_counts(obs, hand)
        self._take_bottom3(obs)
        for s in SEATS:
            if (obs.get('badges') or {}).get(s) == 'landlord':
                self.landlord = s
        self.phase = 'bidding'
        self.partial = False
        self.manual_hold = 'bidding'
        return True

    def force_playing(self, obs, landlord=None):
        """手动强制进入“出牌阶段”（F2 自动认地主 / F3 我 / F4 左家 / F5 右家）。
        当前桌面上的出牌/放弃气泡会按顺序重建成这一墩的历史。"""
        hand = self._obs_hand(obs)
        self._reset_round()
        if hand:
            self.my_hand = list(hand)
        counts = self._obs_counts(obs, hand)
        self.counts = counts
        self._take_bottom3(obs)
        for s in SEATS:
            if (obs.get('badges') or {}).get(s) == 'landlord':
                self.landlord = s
        if landlord in SEATS:
            self.landlord = landlord
        elif self.landlord is None:
            self.landlord = self._infer_landlord(counts, obs.get('zones') or {})
        if self.landlord is None:
            over = [s for s in SEATS if (counts.get(s) or 0) > 17]
            self.landlord = over[0] if over else 'me'
        self.phase = 'playing'
        self.partial = False
        self.manual_hold = 'playing'
        zones = obs.get('zones') or {}
        self._enter_playing(zones, counts)
        return True

    # ------------------------------------------------------------------
    def update(self, obs):
        hand = obs['hand']
        counts_raw = obs['counts']
        zones = obs['zones']
        badges = obs['badges']
        b3 = obs['bottom3']
        if obs.get('banner'):
            self.on_banner(obs['banner'])

        # 手牌“真的没了”才判结束：牌条区域无白牌（present=False）或 OCR 明确为 0；
        # 仅 OCR 读空/读错不算（鼠标挡住张数数字时会出现）。
        # 阶段转场动画（全屏横幅盖住中间）时牌条读不到、三家张数也全被挡住（None），
        # 这时绝不能判“手牌出完/我赢了”，必须等同桌对手张数可读才采信 present=False。
        raw_empty_hand = (counts_raw.get('me') == 0) or (
            (not hand.get('present', True))
            and counts_raw.get('left') is not None and counts_raw.get('right') is not None)
        hand_ok = bool(hand['ok'] and hand['n'] and all(hand['ranks']))
        if raw_empty_hand and self.phase == 'playing' and self.my_hand:
            # 出牌飞牌动画会让手牌条短暂闪空 1 帧：必须连续多帧确认，绝不单帧宣布出完
            self._empty_hand_n = getattr(self, '_empty_hand_n', 0) + 1
            need = 2 if counts_raw.get('me') == 0 else 4
            if self._empty_hand_n >= need:
                final = hand_diff(self.my_hand, [])
                if self.next_actor == 'me' and final and is_legal_move(final):
                    self.history.append(('me', final))
                    self.last_action = ('me', final)
                self.my_hand = []
                self.counts['me'] = 0
                self._empty_hand_n = 0
                self._check_over({'me': 0, self.landlord: self.counts.get(self.landlord, 1),
                                  'left': self.counts.get('left', 1), 'right': self.counts.get('right', 1)})
                return
        else:
            self._empty_hand_n = 0
        if self.my_hand is not None and self.phase in ('bidding', 'playing'):
            # 一局内手牌只减不增；唯一例外：夺权成功 17 -> 20（拿到底牌）。读失败/误读时沿用旧手牌
            if hand_ok:
                new_h = list(hand['ranks'])
                ok = _is_submultiset(new_h, self.my_hand) or (
                    len(self.my_hand) == 17 and len(new_h) == 20 and _is_submultiset(self.my_hand, new_h))
                if ok and new_h != list(self.my_hand) and len(new_h) < len(self.my_hand):
                    # 新读出的手牌必须能解释成一手合法且压得过的出牌；否则是动画/抬起造成的误读，拒绝
                    diff = hand_diff(self.my_hand, new_h)
                    rival = self._rival_action('me')
                    if not (is_legal_move(diff) and beats(diff, rival)):
                        ok = False
                if not ok:
                    hand_ok = False
                elif new_h != list(self.my_hand):
                    if tuple(new_h) == self._pend_hand:
                        self._pend_hand_cnt += 1
                    else:
                        self._pend_hand = tuple(new_h)
                        self._pend_hand_cnt = 1
                    # 连续两帧读到同一手新牌，或单帧识别置信极高，才确认手牌变化
                    if self._pend_hand_cnt < 2 and min(hand.get('scores') or [0]) < 0.95:
                        hand_ok = False
                    else:
                        self._pend_hand = None
                        self._pend_hand_cnt = 0
                else:
                    self._pend_hand = None
                    self._pend_hand_cnt = 0
            hand_use = list(hand['ranks']) if hand_ok else list(self.my_hand)

        else:
            hand_use = list(hand['ranks']) if hand_ok else None

        if hand_use is None:
            self._out()
            return
        counts = dict(counts_raw)
        counts['me'] = len(hand_use)
        # 我是军阀、OCR 已显示 20 张但手里还只读出 17 张：底牌还在翻牌动画里没读进来，
        # 先别给建议（会漏掉底牌），等 20 张整手认出来再算
        self.hand_syncing = bool(self.phase == 'playing' and self.landlord == 'me'
                                 and len(hand_use) == 17 and counts_raw.get('me') == 20)

        if self.manual_hold == 'bidding':
            # 手动锁定在夺权阶段：只更新手牌/张数/底牌/地主，不自动切出牌
            return
        if self._banner_bid and self.phase == 'bidding':
            self._banner_bid = False
        # “夺权”横幅出现 = 新一局发牌完成（横幅本身挡住张数/牌区，用干净桌面 + 手牌张数开局）
        if self._banner_bid and hand_ok and len(hand_use) in (17, 20) \
                and self.phase in ('idle', 'over', 'playing'):
            self._banner_bid = False
            cs = {s: (counts_raw.get(s) if counts_raw.get(s) is not None
                      else (len(hand_use) if s == 'me' else 17)) for s in SEATS}
            ez = {s: {'state': 'empty', 'ranks': [], 'scores': [], 'box': None} for s in SEATS}
            self._start_round(hand_use, cs, ez, badges, b3)
            return

        if self.phase == 'over':
            # 结算画面仍可能显示剩余手牌：只有确认是新一局开局才重开，否则保持本局结果
            cs = [counts.get('me'), counts.get('left'), counts.get('right')]
            fresh = (None not in cs and sum(cs) in (51, 54)) \
                and all(zones[s]['state'] in ('empty', 'timer') for s in SEATS) \
                and len(hand_use) in (17, 20)
            if not fresh:
                return
            self._start_round(hand_use, counts, zones, badges, b3)
            return

        if self.phase == 'idle':
            self._over_to_idle_wait = max(0, getattr(self, '_over_to_idle_wait', 0) - 1)
            # 开局发牌动画期间，手牌可能只读出一两张、或张数/出牌区读到动画残影（全 0 分的假 cards）。
            # 以前只要“手牌 ok”就开一局，动画帧会被误判成“中途接入的出牌阶段”（显示轮到你/给错误建议），
            # 过两秒再自我纠正成夺权。这里要求三家张数齐全、无残影、且与我方整手张数自洽才开局。
            cs0 = [counts_raw.get(x) for x in SEATS]
            zjunk = any(zones[s]['state'] == 'cards'
                        and max(zones[s].get('scores') or [0]) < 0.30 for s in SEATS)
            cards_visible = any(zones[s]['state'] == 'cards'
                                and max(zones[s].get('scores') or [0]) >= 0.70 for s in SEATS)
            b3_open = (not b3.get('hidden', True)) and all(b3.get('ranks') or [])
            base_ok = (hand_ok and None not in cs0 and not zjunk
                       and sum(cs0) <= 54 and cs0[0] == len(hand_use))
            if len(hand_use) in (17, 20):
                # 满手牌（17/20）的两种合法开局：
                #  - 发牌完成/夺权阶段：三家 17/17/17 或 17/20/17，桌面没有真牌
                #  - 中途接入：底牌已翻开（出牌阶段画面）或桌上有可读的牌
                # 关键：发牌/入场动画里名牌还没显示时，OCR 会把张数读成 1、7 之类的垃圾值
                # （17/1/7 合计 25），以前被当成“残局中途接入”→直接进 playing(地主默认我)，
                # 之后夺权阶段的“抢夺上位”按钮又被误认成 pass，partial→fresh 永远修不回来。
                fresh = base_ok and sum(cs0) in (51, 54) and not cards_visible
                mid = base_ok and (b3_open or cards_visible)
                ok_start = fresh or mid
            else:
                # 残局中途接入：底牌早已翻开/桌上有真牌，张数合计 <51
                ok_start = base_ok and (b3_open or cards_visible) and sum(cs0) < 51
            if self._over_to_idle_wait > 0 and len(hand_use) not in (17, 20):
                ok_start = False
            if not ok_start:
                self._idle_sig = None
                self._idle_cnt = 0
                self._out()
                return
            # 发牌动画是一张张发的：会出现 3/3/3、7/6/6、10/10/9 这种“三家相等、手牌 3/7/10 张”的过渡状态，
            # 只看单帧会被当成残局中途接入，甚至把正在发的 10 10 10 当成一手牌直接进 playing。
            # 要求候选状态连续稳定 >=3 帧（10fps 约 0.3 秒；发牌每 0.2~0.3 秒就变一次）才开局。
            sig = (tuple(hand_use), tuple(cs0), tuple(
                (zones[s]['state'], tuple(zones[s]['ranks']), tuple(zones[s].get('scores') or []))
                for s in SEATS), bool(b3.get('hidden', True)), tuple(b3.get('ranks') or []))
            if sig == self._idle_sig:
                self._idle_cnt += 1
            else:
                self._idle_sig = sig
                self._idle_cnt = 1
            if self._idle_cnt < 3:
                return
            self._idle_sig = None
            self._idle_cnt = 0
            self._start_round(hand_use, counts, zones, badges, b3)
            return

        # bidding / playing
        self.out_count = 0
        if self.phase == 'bidding':
            self._update_bidding(hand_use, counts, zones, badges, b3)
        elif self.phase == 'playing':
            self._update_playing(hand_use, counts, zones, hand_ok)

    def _out(self):
        self.out_count += 1
        if self.phase in ('playing', 'bidding') and self.out_count >= 6:
            self.phase = 'over' if self.phase == 'playing' else 'idle'
        if self.phase == 'over' and self.out_count >= 9:
            self.phase = 'idle'
            self._over_to_idle_wait = 30   # 结算画面残留保护：30 帧内只允许满手(17/20)新开局，拒绝残局 partial 重进覆盖历史

    # ------------------------------------------------------------------
    def _start_round(self, hand, counts, zones, badges, b3):
        bs = self._banner_start
        self._idle_sig = None
        self._idle_cnt = 0
        self._reset_round()
        self.my_hand = list(hand)
        self.counts = dict(counts)
        if not b3['hidden'] and all(b3['ranks']):
            self.bottom3 = list(b3['ranks'])
        cs = [counts.get('me'), counts.get('left'), counts.get('right')]
        # 开新局只看“桌上没有真牌”：夺权阶段按钮常被误认成 pass 气泡，不能因此否定开局
        no_real_cards = all(zones[s]['state'] != 'cards'
                            or max(zones[s].get('scores') or [0]) < 0.30 for s in SEATS)
        all_fresh = (None not in cs and sum(cs) in (51, 54)) and no_real_cards
        self.partial = not all_fresh
        self.phase = 'bidding'
        for s in SEATS:
            if badges[s] == 'landlord':
                self.landlord = s
        if self.partial:
            self.phase = 'playing'
            self._enter_playing(zones, counts)
        elif bs:
            # 开局瞬间已经见过“对局开始”横幅：直接进出牌阶段（不留在夺权）
            self._banner_start = False
            self.phase = 'playing'
            self._enter_playing(zones, counts)

    @staticmethod
    def _valid_cards(z):
        """出牌区是真牌（不是横幅/动画残影）：牌面都读出来且最高置信够高。"""
        return (z.get('state') == 'cards' and bool(z.get('ranks')) and all(z['ranks'])
                and max(z.get('scores') or [0]) >= 0.60)

    def _infer_landlord(self, counts, zones):
        """身份徽章没读出来时，按张数/桌面反推军阀（地主）。
        开局 17/17/17，夺权后军阀 20；出过牌后军阀可能 >17。唯一一个 !=17 的人只有在
        “他桌上确实有牌 / 三家总数明显已经打掉几手 / 正好 20 张”时才敢认，避免动画残帧把 1、7
        这类误读当成残局比分推出错误地主。"""
        vals = {s: counts.get(s) for s in SEATS}
        over = [s for s in SEATS if vals[s] is not None and vals[s] > 17]
        if len(over) == 1:
            return over[0]
        known = [v for v in vals.values() if v is not None]
        diff = [s for s in SEATS if vals[s] is not None and vals[s] != 17]
        if len(diff) == 1:
            s = diff[0]
            z = zones.get(s) or {}
            if self._valid_cards(z) or vals[s] == 20 or (len(known) == 3 and sum(known) < 48):
                return s
        cards = [s for s in SEATS if self._valid_cards(zones.get(s) or {})]
        if len(cards) == 1 and len(diff) <= 1:
            return cards[0]
        return None

    def _update_bidding(self, hand, counts, zones, badges, b3):
        self.my_hand = list(hand)
        self.counts = dict(counts)
        if not b3['hidden'] and all(b3['ranks']):
            self.bottom3 = list(b3['ranks'])
        for s in SEATS:
            if badges[s] == 'landlord':
                self.landlord = s
        # 进入出牌阶段：
        #  - 我是军阀且已拿到底牌（20 张）：立刻进入，轮到我首出
        #  - 其他：底牌已亮（夺权结束）/ 有人拿到底牌(>17) / 桌上出现可读的牌 / 有人张数掉到 17 以下且桌上有牌
        if self.landlord == 'me' and len(hand) == 20:
            self.phase = 'playing'
            self._enter_playing(zones, counts)
            return
        if self.landlord is None:
            self.landlord = self._infer_landlord(counts, zones)
        known = [counts.get(s) for s in SEATS if counts.get(s) is not None]
        dropped = any(c < 17 for c in known)
        gained = any(c > 17 for c in known)
        bottom_open = (not b3['hidden']) and all(b3['ranks'])
        has_cards = any(self._valid_cards(zones[s]) for s in SEATS)
        ok_cards = False
        for s in SEATS:
            z = zones[s]
            if z['state'] == 'cards' and z['ranks'] and all(z['ranks']):
                zs = z.get('scores') or []
                conf = min(zs) if (zs and len(zs) == len(z['ranks'])) else 0.0
                # 0.70 只是“确认已开始出牌”的门槛；具体牌面在 _enter_playing 里还要过
                # 合法/压得住/修复校验，读不准的留给出牌阶段的逐帧门控
                if conf >= 0.70:
                    ok_cards = True
        if self.landlord is None:
            # 身份还没认出来（且张数也推不出）：继续等，否则座位定位会错
            return
        if ok_cards or gained or bottom_open or (dropped and has_cards) or self._banner_start:
            self._banner_start = False
            self.phase = 'playing'
            self._enter_playing(zones, counts)

    def _enter_playing(self, zones, counts):
        """根据当前桌面显示初始化：本墩已发生的动作 + 下一个行动者。"""
        if self.landlord is None:
            self.landlord = 'me'
        order = order_from(self.landlord)
        self.zone_disp = {s: None for s in SEATS}
        next_actor = None
        rival = None
        # 桌上还没有任何牌时，出牌区里的“放弃”气泡可能是夺权阶段按钮的残留（转场动画期间常见），
        # 不能当成本墩的 PASS 记进历史
        cards_on_table = any(self._valid_cards(zones[s]) for s in SEATS)
        for s in order:
            z = zones[s]
            if z['state'] == 'cards' and z['ranks'] and all(z['ranks']):
                zs = z.get('scores') or []
                conf = min(zs) if (zs and len(zs) == len(z['ranks'])) else 0.0
                fixed = None
                if conf >= 0.70:
                    fixed, changed = repair_action(list(z['ranks']), rival, zs)
                    if not (is_legal_move(fixed) and beats(fixed, rival)):
                        fixed = None
                if fixed is not None:
                    self.history.append((s, list(fixed)))
                    self.zone_disp[s] = tuple(fixed)
                    rival = list(fixed)
                    continue
                # 读不可靠/不合法：先不记，等进入出牌阶段后的逐帧门控再定
                if next_actor is None:
                    next_actor = s
            elif z['state'] == 'pass' and cards_on_table:
                self._append_pass(s)
            else:
                if next_actor is None:
                    next_actor = s
        if next_actor is None:
            next_actor = next_seat(order[-1])
        self.next_actor = next_actor
        if all(counts.get(x) is not None for x in SEATS):
            self.counts = dict(counts)
        self._check_over(counts)

    def _check_over(self, counts):
        if counts.get(self.landlord) == 0:
            self.phase = 'over'
            self.result = 'landlord_win'
        elif any(counts.get(s) == 0 for s in SEATS if s != self.landlord):
            self.phase = 'over'
            self.result = 'farmer_win'

    # ------------------------------------------------------------------
    def _update_playing(self, hand, counts, zones, hand_ok):
        # 中途接入（partial）后若观察到新一局发牌（三家 17 张、桌面空），切换回正常跟踪
        cs = [counts.get(x) for x in SEATS]
        no_real_cards = all(zones[s]['state'] != 'cards'
                            or max(zones[s].get('scores') or [0]) < 0.30 for s in SEATS)
        if self.partial and None not in cs and sum(cs) == 51 and len(hand) in (17, 20) \
                and no_real_cards:
            self._start_round(list(hand), counts, zones, {'me': 'farmer', 'left': None, 'right': None},
                              {'ranks': [None, None, None], 'scores': [0, 0, 0], 'hidden': True})
            return
        old_hand = list(self.my_hand)
        my_new = list(hand)
        self.my_hand = my_new
        # 夺权后拿到底牌 17→20（或切入出牌阶段那几帧手牌读数滞后）：模型张数要跟着向上同步。
        # 否则模型一直以为我只有 17 张：首手出牌后 OCR 19 不小于 17，会被当成“我没出”，
        # 进而把下家出牌前的我误记成 PASS（vid4 回放里出现过 me 不出 + left 7 的错记）。
        if len(my_new) > (self.counts.get('me') or 0):
            self.counts['me'] = len(my_new)
        # 桌面清空是逐座位发生的：某座位显示清空即重置该座位的显示缓存（旧 PASS 气泡重记由 pass_fresh 负责拦截）
        for s in SEATS:
            st = zones[s]['state']
            if st in ('empty', 'timer'):
                self.zone_disp[s] = None
            # PASS 新鲜度维护：
            #  出真牌 / 出倒计时 -> 旧 PASS 气泡已被替换；本座位回合内牌区清空 -> 也说明轮到他了；
            #  别人回合里看到未记过的 pass -> 上一手残留的旧气泡，标为不新鲜，绝不重复当新 PASS 记。
            if st in ('cards', 'timer') or (st == 'empty' and s == self.next_actor):
                self.pass_fresh[s] = True
            elif st == 'pass' and self.zone_disp.get(s) != 'PASS' and s != self.next_actor:
                self.pass_fresh[s] = False
        # OCR 张数恢复与模型一致后，解除该座位的“抽风读数忽略”
        for s in list(getattr(self, '_phantom', {}).keys()):
            if counts.get(s) == self.counts.get(s):
                self._phantom.pop(s, None)
        if self.next_actor is None:
            self._sync_unknown(zones, counts)
            return

        # 1) 处理张数下降（可能一帧内多人行动，按轮次顺序逐个处理）
        #    注意：OCR 的张数只用来“提示有人出牌了”，真实动作以出牌区读数为准，
        #    座位手牌数由本跟踪器自己维护（模型计数），不再盲信 OCR 数字
        guard = 0
        while guard < 5:
            guard += 1
            seat_drop = None
            for s in order_from(self.next_actor):
                pv, cu = self.counts.get(s), counts.get(s)
                if pv is not None and cu is not None and cu < pv:
                    if self._phantom.get(s) == cu:
                        continue
                    seat_drop = (s, cu)
                    break
            if seat_drop is None:
                break
            seat, cu = seat_drop
            pv = self.counts.get(seat)
            z = zones[seat]

            if seat != 'me' and z['state'] == 'pass':
                # 牌区是“放弃”时的张数下降多为 OCR 抽风（数字被挡/动画）；PASS 统一交给第 2 步按新鲜度与去抖处理
                self._phantom[seat] = cu
                continue

            if seat != 'me' and z['state'] != 'cards':
                # 牌区还没显示（动画延迟）或 OCR 把张数读岔了：先等
                if self._pend_wait < 25:
                    self.pending = seat
                    self._pend_wait += 1
                    return
                # 长时间牌区都不出来 → 判 OCR 抽风，忽略这个读数，不推进回合
                self._phantom[seat] = cu
                self.pending = None
                self._pend_wait = 0
                continue

            # ---- 拿到牌区（对手）或手牌差（我方）的候选动作 ----
            if seat == 'me':
                action = hand_diff(old_hand, my_new)
                self._advance_to(seat, zones)
            else:
                rival = self._rival_action(seat)
                zr = z['ranks'] if z['state'] == 'cards' else None
                zs = z.get('scores') or []
                conf = min(zs) if (zs and zr and len(zs) == len(zr)) else 0.0
                # conf>=0.80 直接采信；0.72~0.80 之间必须能过“合法且压得过”的校验：
                # 要么原样就合法（如三带一 4443 首张 4 只有 0.755），要么 repair_action 能改回合法
                # （如 98765 里 8 被读成 3(0.79)→修回 8）。校验不过就继续等下一帧/报识别异常
                ready = bool(zr and all(zr)) and conf >= 0.72 and len(zr) <= pv
                cand = None
                if ready:
                    raw = list(zr)
                    fixed, changed = repair_action(raw, rival, zs)
                    if is_legal_move(fixed) and beats(fixed, rival) and len(fixed) == len(raw):
                        cand = (raw, fixed, changed)
                if cand is not None:
                    key = tuple(cand[1])
                    # 防重复记录：这墩里该座位已经按当前牌区记过一次（zone_disp 在座位显示 empty/timer 时才清），
                    # 现在牌区还是同一手牌，只是因为 OCR 张数抖动又触发 seat_drop → 不是新出牌，按抽风忽略本次 OCR。
                    if self.zone_disp.get(seat) is not None and key == self.zone_disp.get(seat):
                        self._phantom[seat] = cu
                        self.pending = None
                        self._pend_cand = None
                        self._pend_cnt = 0
                        self._pend_wait = 0
                        continue
                    if key == self._pend_cand:
                        self._pend_cnt += 1
                    else:
                        self._pend_cand = key
                        self._pend_cnt = 1
                    # 同一读法连续两帧稳定，或单帧高置信（>=0.90）才提交；否则等下一帧
                    if self._pend_cnt < 2 and conf < 0.90 and self._pend_wait < 25:
                        self.pending = seat
                        self._pend_wait += 1
                        return
                    raw, fixed, changed = cand
                    if changed:
                        self.repaired.append((seat, list(raw), list(fixed)))
                    action = fixed
                elif self._pend_wait < 25:
                    # 出牌区未就绪 / 低置信 / 不合法：缓一缓，别把误读写进历史
                    self.pending = seat
                    self._pend_wait += 1
                    return
                else:
                    # 超时仍拿不到合法读法：标记异常（后续帧恢复可读会自动解除）
                    self.broken = True
                    self.broken_info = {
                        'seat': seat, 'ocr_count': cu, 'model_count': pv, 'counts_ocr': dict(counts),
                        'model_counts': dict(self.counts), 'zone': {'state': z['state'], 'ranks': list(zr or []), 'scores': list(zs)},
                        'zones': {k2: (zones[k2]['state'], list(zones[k2]['ranks']), list(zones[k2].get('scores') or [])) for k2 in SEATS},
                        'rival': list(rival) if rival else None, 'next': self.next_actor,
                        'hist_tail': [(a, (list(b) if isinstance(b, list) else b)) for a, b in self.history[-6:]],
                        'pend_wait': self._pend_wait,
                    }
                    self.pending = None
                    return
                self._advance_to(seat, zones)

            self.history.append((seat, action))
            self.last_action = (seat, action)
            self.zone_disp[seat] = tuple(action) if action else None
            self.next_actor = next_seat(seat)
            self.pass_fresh[seat] = True   # 出了真牌，旧 PASS 气泡已清除
            if pv is not None:
                nmc = max(0, pv - len(action))
                # 模型张数与真实 OCR 对齐：若 OCR 比模型算出来的还少（说明之前漏记过这一家出的牌），
                # 以 OCR 为准往下修正，避免“模型 20 / 实际 11”导致后续同一牌区被反复触发。
                if cu is not None and cu < nmc:
                    nmc = max(0, cu)
                self.counts[seat] = nmc
            self._phantom.pop(seat, None)
            self.pending = None
            self._pend_cand = None
            self._pend_cnt = 0
            self._pend_wait = 0
            if self.broken:
                self.broken = False
                self.broken_info = None
            self._check_over(self.counts)
            if self.phase == 'over':
                return

        # 2) 没有张数变化：检查“不出”。必须同时满足：
        #    当前轮到 exp + 这个 pass 不是别人回合留下的旧气泡（pass_fresh）+ 本轮内连续稳定 >=3 帧
        exp = self.next_actor
        z = zones[exp]
        tag = (exp, len(self.history))
        if tag != self._pass_turn_tag:
            self._pass_turn_tag = tag
            self._exp_pass_frames = 0
        if z['state'] == 'pass':
            self._exp_pass_frames += 1
        else:
            self._exp_pass_frames = 0
        if (z['state'] == 'pass' and self.zone_disp.get(exp) != 'PASS'
                and self.pass_fresh.get(exp, True) and self._exp_pass_frames >= 3):
            if self._append_pass(exp):
                self.next_actor = next_seat(exp)
                self._exp_pass_frames = 0
                self._check_over(self.counts)
                return
        # 3) 一墩清空：三家都清空时统一重置显示缓存和 PASS 新鲜度
        if all(zones[s]['state'] in ('empty', 'timer') for s in SEATS):
            if any(v is not None for v in self.zone_disp.values()):
                self.zone_disp = {s: None for s in SEATS}
            self.pass_fresh = {s: True for s in SEATS}
        # 4) 回合校准：界面已把倒计时画到我方出牌区（zones['me'] == 'timer'）就一定是轮到我；
        #    但跳过中间座位时，绝不把“牌区正摆着真牌”或“会凑出第3个连续PASS”的座位硬记成 PASS
        if self.phase == 'playing' and zones['me']['state'] == 'timer' and self.next_actor != 'me':
            gap_has_drop = False
            tmp = self.next_actor
            for _ in range(3):
                if tmp == 'me':
                    break
                mo, cu_o = self.counts.get(tmp), counts.get(tmp)
                if mo is not None and cu_o is not None and mo - cu_o >= 3 and self._phantom.get(tmp) != cu_o:
                    gap_has_drop = True
                    break
                tmp = next_seat(tmp)
            self._timer_block = (getattr(self, '_timer_block', 0) + 1) if gap_has_drop else 0
            if gap_has_drop and self._timer_block < 45:
                return
            g3 = 0
            while self.next_actor != 'me' and g3 < 3:
                cur = self.next_actor
                if zones[cur]['state'] == 'cards' or not self._can_append_pass():
                    break
                self._append_pass(cur)
                self.next_actor = next_seat(cur)
                g3 += 1


    # ------------------------------------------------------------------
    def sanitize_history(self):
        """历史自愈：剔除会让引擎报错或明显不合理的条目，保证：
        1) 每个非 PASS 动作都是合法牌型；
        2) 任一位置（landlord / landlord_up / landlord_down）任何点数累计不超过牌堆实际张数（王各 1、其余各 4）。
        返回是否改动了历史。改动后按剩余历史重建各座位模型张数。"""
        out = []
        pos_cnt = {p: Counter() for p in ('landlord', 'landlord_up', 'landlord_down')}
        cleaned = clean_douzero_seq(self.history, partial=self.partial)
        changed = len(cleaned) != len(self.history)
        for seat, act in cleaned:
            if act == 'PASS' or not act:
                out.append((seat, 'PASS'))
                continue
            act = list(act)
            pos = pos_of(seat, self.landlord) if self.landlord else 'landlord'
            ok = is_legal_move(act)
            if ok:
                tmp = Counter(pos_cnt[pos])
                for r, n in Counter(act).items():
                    tmp[r] += n
                for r, n in tmp.items():
                    lim = 1 if r in ('D', 'X') else 4
                    if n > lim:
                        ok = False
                        break
            if not ok:
                changed = True
                continue
            for r, n in Counter(act).items():
                pos_cnt[pos][r] += n
            out.append((seat, act))
        if changed:
            self.history = out
            cnt_seat = Counter()
            for s, a in out:
                if a != 'PASS' and a:
                    cnt_seat[s] += len(a)
            for s in SEATS:
                init = 20 if (self.landlord and s == self.landlord) else 17
                self.counts[s] = max(0, init - cnt_seat[s])
            self.counts['me'] = len(self.my_hand or [])
            non_pass = [a for _, a in out if a != 'PASS' and a]
            self.last_action = (out[-1][0], out[-1][1]) if out else None
        return changed

    def _advance_to(self, seat, zones=None):
        """把 next_actor 沿轮次推进到 seat；中间座位不是“正摆着真牌”时才补记 PASS（且不超过连续2个）。"""
        g2 = 0
        while self.next_actor != seat and g2 < 3:
            cur = self.next_actor
            if zones is not None and zones[cur]['state'] == 'cards':
                self.next_actor = next_seat(cur)   # 不乱塞假 PASS，仅推进回合指针
            else:
                self._append_pass(cur)
                self.next_actor = next_seat(cur)
            g2 += 1

    def _sync_unknown(self, zones, counts):
        if all(zones[s]['state'] in ('empty', 'timer') for s in SEATS):
            self.zone_disp = {s: None for s in SEATS}
            return
        for s in SEATS:
            if zones[s]['state'] == 'cards' and all(zones[s]['ranks']):
                if self.zone_disp.get(s) != tuple(zones[s]['ranks']):
                    self.zone_disp[s] = tuple(zones[s]['ranks'])
                    self.history.append((s, list(zones[s]['ranks'])))
                    self.last_action = (s, list(zones[s]['ranks']))
                    self.next_actor = next_seat(s)
                    return

    # ------------------------------------------------------------------
    def _expected_seat_from_history(self):
        """按过滤后的合法动作序列推导下一个该行动（或该领出）的座位：
        非 PASS 后轮到下一家；连续两个 PASS 表示上一墩结束，由本墩最后出牌者领出下一墩（非法 PASS 已剔除）。"""
        if self.landlord not in CYCLE:
            return self.next_actor
        cur = self.landlord
        last_play = self.landlord
        npass = 0
        for seat, act in clean_douzero_seq(self.history, partial=self.partial):
            if act != 'PASS' and act:
                last_play = seat
                npass = 0
                cur = next_seat(seat)
            else:
                npass += 1
                cur = last_play if npass >= 2 else next_seat(seat)
                if npass >= 2:
                    npass = 0
        return cur

    def is_my_turn(self):
        if not (self.phase == 'playing' and self.next_actor == 'me' and bool(self.my_hand)
                and not self.hand_syncing):
            return False
        # 兜底：若历史序列本身推出“下一手不该我出”（例如炸弹后已被记了连续两个 PASS、该赢家领出），不给越回合建议
        return self._expected_seat_from_history() == 'me'

    def history_for_engine(self):
        """转成引擎输入；兜底保证 DouZero 序列约定（无首出 PASS、无超过 2 个的连续 PASS）。"""
        out = []
        for seat, action in clean_douzero_seq(self.history, partial=self.partial):
            pos = pos_of(seat, self.landlord) if self.landlord else 'landlord'
            out.append((pos, 'PASS' if (action == 'PASS' or not action) else action))
        return out
