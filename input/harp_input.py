"""하프 현 튕김 판정 — 손가락이 현을 '지나갈' 때가 아니라 손가락으로 현을 '튕길' 때만 소리를 낸다.

main.py에서 매 프레임
    events = harp_input.update(hand_data, harp, frame_width)
    ...
    harp_input.draw(frame, harp, debug)      # harp.draw() 뒤에
를 부른다. 판정에 성공하면 harp.pluck()을 호출해 애니메이션·이벤트가 함께 처리된다.

인식 손가락: 엄지·검지·중지·약지 (instruments.harp.ACTIVE_FINGERS). 새끼손가락은 제외.

튕김(PLUCK) 판정 — 손끝이 현을 가로지른 순간, 최근 FLICK_WINDOW_SEC 동안의 움직임을 본다
  1) 손가락만의 움직임: 손끝 이동에서 손바닥 기준점 이동을 뺀 벡터의 길이가 손 크기의 flick배 이상
     - 방향과 상관없이 길이로 잰다 (중지·약지는 굽히면 손끝이 옆보다 아래로 많이 움직이기 때문)
     - 단, 그 벡터가 튕김 방향 쪽을 향해야 한다 (튕김 방향과 이루는 cos >= MIN_DIR_COS)
     - 손바닥 기준점에서 그 손가락의 뿌리 관절(MCP)은 뺀다 (손가락을 굽힐 때 뿌리도 따라 움직여 값이 깎이지 않게)
     → 손 전체를 옆으로 미는 동작(손가락이 펴져 있든 구부러져 있든)은 이 값이 거의 0이라 소리가 나지 않는다
  2) 손가락 몫: 손가락만의 이동 / (손가락만의 이동 + 손바닥 이동)이 share 이상
     → 손을 크게 휘두르며 손가락을 살짝 까딱이는 경우를 거른다
  3) 오므림
     - 검지·중지·약지: curl이 curl_rise 이상 늘었거나, 손끝-손바닥 2D 거리가 손 크기의 close배 이상 줄었다
       (중지·약지는 검지에 가려 curl 값이 흐려지기 쉬워서 둘 중 하나만 맞으면 된다)
     - 엄지: 엄지 끝과 검지 뿌리 사이 거리가 손 크기의 close배 이상 변했다 (모으든 벌리든)
     → 편 손을 기울이거나 손목만 돌리는 동작을 거른다 (손 모양이 그대로라 1)을 넘어도 3)에서 걸린다)
  - 손가락마다 문턱 배율 FINGER_GAIN: 검지 1.0 · 중지 0.75 · 약지 0.6 · 엄지 0.6
    (약지는 중지와 힘줄이 이어져 혼자 덜 움직이고, 엄지는 움직이는 거리가 짧다)
  - 손 크기 = 손목에서 네 손가락 뿌리까지 거리의 중앙값 (한 손가락을 굽혀도 덜 흔들린다)
  - 손 랜드마크가 없으면 판정할 수 없으므로 소리를 내지 않는다 (SENSITIVITY = "off"일 때만 예전처럼 지나가면 연주)
  - 민감도 SENSITIVITY: 잘 안 울리면 "easy", 아직도 지나가기만 해도 울리면 "strict"

튕김 방향 제한 (harp.pluck_direction)
  - 하프 오른쪽: 손끝이 오른쪽 → 왼쪽으로 지날 때만
  - 하프 왼쪽:   손끝이 왼쪽 → 오른쪽으로 지날 때만

무시하는 경우
  - 손가락이 MAX_GAP_SEC보다 오래 안 보였다가 나타남 (점프 오탐)
  - 한 프레임에 화면 너비의 MAX_JUMP_RATIO 이상 이동 (추적 오류)
  - 정해진 방향으로 MIN_DIRECTION_DX 미만 이동 / MIN_PLUCK_SPEED_PX_S 미만의 느린 이동
  - 같은 (손가락, 현)이 PLUCK_COOLDOWN_SEC 안에 다시 튕김
  - 같은 현을 STRING_COOLDOWN_SEC 안에 다른 손가락이 또 튕김

화면 표시 (기존 다크 글래스 톤)
  - 손끝: 회색 빈 원 = 이동, 청록 점 = 튕기는 중. 손끝 둘레의 옅은 호 = 튕김 판정까지 얼마나 찼는지
  - 튕기지 않고 현을 지나가면 지나간 자리에 옅은 회색 점만 잠깐 남는다
  - 튕김 순간: 소프트 블루 고리가 퍼지며 사라짐
  - 하프 제목 아래 작은 상태 알약: PLUCK n · MOVE n · 민감도, 지나가기만 하면 'flick a finger' 안내
  - debug=True(main.py의 d 키): 손끝 옆 튕김 막대(그 손가락 문턱 눈금) + 손가락 이동 r · 손가락 몫 s · 오므림 c/d
"""
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import cv2

from instruments.harp import (Harp, PluckEvent, segments_intersect, is_active_finger,
                              PLUCK_COOLDOWN_SEC, ACTIVE_FINGERS, EXCLUDED_FINGERS)
from input.finger_state import FingerStateTracker, FingerStatus
from ui import theme as T

SENSITIVITY = "normal"       # "easy" / "normal" / "strict" / "off"

PLUCK_PRESETS = {
    #          손가락만의 이동(손 크기 배)  손가락 몫   curl 증가        손끝-손바닥 거리 변화(손 크기 배)
    "easy":   {"flick": 0.10, "share": 0.35, "curl_rise": 0.03, "close": 0.05},
    "normal": {"flick": 0.15, "share": 0.50, "curl_rise": 0.05, "close": 0.08},
    "strict": {"flick": 0.22, "share": 0.65, "curl_rise": 0.08, "close": 0.12},
    "off":    None,
}
SENSITIVITY_ORDER = ("easy", "normal", "strict", "off")

FINGER_GAIN = {"thumb": 0.6, "index": 1.0, "middle": 0.75, "ring": 0.6, "pinky": 0.6}   # 손가락별 문턱 배율
MIN_DIR_COS = 0.15           # 손가락만의 움직임이 튕김 방향과 이루는 최소 cos (약 80도 이내)

FLICK_WINDOW_SEC = 0.15      # 튕김 동작을 보는 시간 (현을 지나는 순간까지)
HISTORY_SEC = 0.40
ACTION_HOLD_SEC = 0.08       # 튕김 판정 직후 이 시간 안에 현을 지나가도 튕김으로 인정
MAX_GAP_SEC = 0.20
MAX_JUMP_RATIO = 0.35
FULL_VELOCITY_PX_S = 900.0
MIN_PLUCK_SPEED_PX_S = 160.0
MIN_DIRECTION_DX = 1
STRING_COOLDOWN_SEC = 0.08
MIN_HAND_SIZE_PX = 30.0

WRIST = 0
MCP_IDS = (5, 9, 13, 17)
THUMB_ANCHOR = 5             # 엄지 판정 기준: 검지 뿌리
TIP_IDS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
# 손가락별 손바닥 기준점: 손목(2배 가중) + 그 손가락 뿌리를 뺀 나머지 뿌리 관절
PALM_REF = {
    "thumb":  (0, 0, 9, 13, 17),
    "index":  (0, 0, 9, 13, 17),
    "middle": (0, 0, 5, 13, 17),
    "ring":   (0, 0, 5, 9, 17),
    "pinky":  (0, 0, 5, 9, 13),
}

FIRE_FLASH_SEC = 0.28
GHOST_SEC = 0.35
HINT_SEC = 1.5
FLICK_BAR_H = 26

MODE_PLAY, MODE_MOVE = "play", "move"

FingerId = Tuple[str, str]
Point = Tuple[int, int]


@dataclass
class _Sample:
    t: float
    tip: Point
    palm: Optional[Tuple[float, float]]
    size: Optional[float]
    curl: Optional[float]
    dist: Optional[float]            # 엄지: 엄지 끝-검지 뿌리 / 나머지: 손끝-손바닥 기준점


@dataclass
class FlickInfo:
    rel: float = 0.0                 # 손가락만의 이동 / 손 크기 (튕김 방향 쪽이 아니면 음수)
    need: float = 0.0                # 이 손가락의 rel 문턱
    share: float = 0.0               # 손가락만의 이동 / (손가락만의 이동 + 손바닥 이동)
    curl_rise: Optional[float] = None
    close: float = 0.0               # 거리 변화 / 손 크기
    closing: bool = False
    ok: bool = False
    judged: bool = False             # 판정할 데이터가 있었는지


def _intersection(p1, p2, q1, q2) -> Point:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if d == 0:
        return int((x1 + x2) / 2), int((y1 + y2) / 2)
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / d
    return int(round(x1 + t * (x2 - x1))), int(round(y1 + t * (y2 - y1)))


def _hand_points(hand) -> Optional[list]:
    pts = hand.get("landmarks")
    if pts is not None and len(pts) >= 21:
        return pts
    return None


def _hand_size(pts) -> float:
    """손목에서 네 손가락 뿌리까지 거리의 중앙값"""
    wx, wy = float(pts[WRIST][0]), float(pts[WRIST][1])
    ds = sorted(math.hypot(float(pts[i][0]) - wx, float(pts[i][1]) - wy) for i in MCP_IDS)
    return max(MIN_HAND_SIZE_PX, (ds[1] + ds[2]) / 2.0)


def _palm_ref(pts, finger: str) -> Tuple[float, float]:
    ids = PALM_REF.get(finger, PALM_REF["index"])
    return (sum(float(pts[i][0]) for i in ids) / len(ids),
            sum(float(pts[i][1]) for i in ids) / len(ids))


class HarpInput:
    def __init__(self, cooldown: float = PLUCK_COOLDOWN_SEC, fingers=ACTIVE_FINGERS,
                 sensitivity: str = SENSITIVITY):
        self.cooldown = cooldown
        self.fingers = tuple(f for f in fingers if f not in EXCLUDED_FINGERS)
        self.finger_state = FingerStateTracker(self.fingers, "normal")   # curl 값만 쓴다
        self._sensitivity = "normal"
        self.cfg = PLUCK_PRESETS["normal"]
        self.set_sensitivity(sensitivity)

        self._hist: Dict[FingerId, Deque[_Sample]] = {}
        self._ok_t: Dict[FingerId, float] = {}
        self._last_pluck: Dict[Tuple[FingerId, int], float] = {}
        self._last_string: Dict[int, float] = {}
        self._tips: Dict[FingerId, Tuple[Point, str, Optional[FingerStatus], FlickInfo]] = {}
        self._fires: Dict[FingerId, Tuple[float, Point]] = {}
        self._ghosts: List[Tuple[Point, float]] = []
        self._last_ignored = -1e9
        self._landmarks_seen = False
        self.ignored_count = 0
        self.pluck_count = 0
        self.finger_plucks: Dict[str, int] = {f: 0 for f in self.fingers}

    # ---------- 민감도 ----------
    @property
    def sensitivity(self) -> str:
        return self._sensitivity

    @property
    def gating(self) -> bool:
        return self.cfg is not None

    def set_sensitivity(self, name: str) -> str:
        if name not in PLUCK_PRESETS:
            name = "normal"
        self._sensitivity = name
        self.cfg = PLUCK_PRESETS[name]
        return name

    def cycle_sensitivity(self) -> str:
        i = SENSITIVITY_ORDER.index(self._sensitivity) if self._sensitivity in SENSITIVITY_ORDER else 0
        return self.set_sensitivity(SENSITIVITY_ORDER[(i + 1) % len(SENSITIVITY_ORDER)])

    def reset(self) -> None:
        self._hist.clear()
        self._ok_t.clear()
        self._last_pluck.clear()
        self._last_string.clear()
        self._tips.clear()
        self._fires.clear()
        self._ghosts.clear()
        self._last_ignored = -1e9
        self._landmarks_seen = False
        self.finger_state.reset()

    def finger_modes(self) -> Dict[FingerId, str]:
        return {fid: tip[1] for fid, tip in self._tips.items()}

    # ---------- 튕김 동작 판정 ----------
    def _flick(self, hist: Deque[_Sample], direction: int, finger: str, now: float) -> FlickInfo:
        cfg = self.cfg
        if cfg is None:
            return FlickInfo(ok=True, closing=True, judged=False)
        g = FINGER_GAIN.get(finger, 1.0)
        need = cfg["flick"] * g
        cur = hist[-1]
        if cur.palm is None or cur.size is None or len(hist) < 2:
            return FlickInfo(need=need)
        window = [s for s in hist if now - s.t <= FLICK_WINDOW_SEC]
        if len(window) < 2:
            window = list(hist)[-2:]
        old = window[0]
        if old.palm is None:
            return FlickInfo(need=need)

        size = max(MIN_HAND_SIZE_PX, cur.size)
        tx, ty = cur.tip[0] - old.tip[0], cur.tip[1] - old.tip[1]          # 손끝 이동
        rx = tx - (cur.palm[0] - old.palm[0])
        ry = ty - (cur.palm[1] - old.palm[1])
        rlen = math.hypot(rx, ry)
        plen = math.hypot(tx - rx, ty - ry)          # 손바닥(손 전체)이 움직인 거리
        toward = rlen > 0 and rx * direction >= MIN_DIR_COS * rlen
        rel = (rlen / size) if toward else -(rlen / size)
        share = rlen / (rlen + plen) if toward else 0.0

        curls = [s.curl for s in window if s.curl is not None]
        curl_rise = (cur.curl - min(curls)) if (cur.curl is not None and curls) else None
        dists = [s.dist for s in window if s.dist is not None]

        if finger == "thumb":
            close = (max(abs(cur.dist - d) for d in dists) / size) if (cur.dist is not None and dists) else 0.0
            closing = close >= cfg["close"] * g
        else:
            close = ((max(dists) - cur.dist) / size) if (cur.dist is not None and dists) else 0.0
            closing = ((curl_rise is not None and curl_rise >= cfg["curl_rise"] * g)
                       or close >= cfg["close"] * g)
        share_need = cfg["share"] * (0.6 + 0.4 * g)
        ok = rel >= need and share >= share_need and closing
        return FlickInfo(rel, need, share, curl_rise, close, closing, ok, True)

    # ---------- 판정 ----------
    def update(self, hand_data, harp: Harp, frame_width: int = 640) -> List[PluckEvent]:
        now = time.perf_counter()
        events: List[PluckEvent] = []
        seen = set()
        direction = harp.pluck_direction
        statuses = self.finger_state.update(hand_data, now)
        self._tips = {}
        self._landmarks_seen = False

        hands = hand_data.get("hands", []) if hand_data and hand_data.get("detected") else []
        handed_used: Dict[str, int] = {}
        for hand in hands:
            handed = hand.get("handedness", "Unknown")
            n = handed_used.get(handed, 0)
            handed_used[handed] = n + 1
            key_h = handed if n == 0 else f"{handed}#{n + 1}"      # 같은 손 이름이 두 번 나오면 구분
            pts = _hand_points(hand)
            size = _hand_size(pts) if pts is not None else None
            if pts is not None:
                self._landmarks_seen = True
            fingers = hand.get("fingers", {})

            for finger in self.fingers:
                if not is_active_finger(finger):
                    continue
                f = fingers.get(finger)
                pix = f.get("pixel") if f else None
                if pix is None and pts is not None:
                    pix = pts[TIP_IDS[finger]]
                if pix is None:
                    continue
                cur = (int(pix[0]), int(pix[1]))
                fid = (key_h, finger)
                seen.add(fid)
                st = statuses.get((handed, finger)) if n == 0 else None

                if pts is not None:
                    palm = _palm_ref(pts, finger)
                    anchor = (float(pts[THUMB_ANCHOR][0]), float(pts[THUMB_ANCHOR][1])) if finger == "thumb" else palm
                    dist = math.hypot(cur[0] - anchor[0], cur[1] - anchor[1])
                else:
                    palm, dist = None, None

                hist = self._hist.get(fid)
                if hist is None:
                    hist = self._hist[fid] = deque()
                if hist and now - hist[-1].t > MAX_GAP_SEC:
                    hist.clear()
                hist.append(_Sample(now, cur, palm, size, st.curl if st is not None else None, dist))
                while hist and now - hist[0].t > HISTORY_SEC:
                    hist.popleft()

                info = self._flick(hist, direction, finger, now)
                if info.ok:
                    self._ok_t[fid] = now
                playing = (not self.gating) or info.ok or (now - self._ok_t.get(fid, -1e9) <= ACTION_HOLD_SEC)
                mode = MODE_PLAY if playing else MODE_MOVE
                self._tips[fid] = (cur, mode, st, info)

                if len(hist) < 2:
                    continue
                prev = hist[-2]
                px, py = prev.tip
                dt = now - prev.t
                if dt <= 0 or dt > MAX_GAP_SEC:
                    continue
                dx = cur[0] - px
                dist_move = math.hypot(dx, cur[1] - py)
                if dist_move == 0 or dist_move > frame_width * MAX_JUMP_RATIO:
                    continue
                if dx * direction < MIN_DIRECTION_DX:
                    continue
                speed = dist_move / dt
                if speed < MIN_PLUCK_SPEED_PX_S:
                    continue

                crossed = [s for s in harp.strings if segments_intersect((px, py), cur, s.top, s.bottom)]
                if not crossed:
                    continue
                crossed.sort(key=lambda s: ((s.top[0] + s.bottom[0]) / 2.0 - px) * direction)

                if not playing:
                    # 튕기지 않고 지나가기만 함: 소리 없이 자국만
                    for s in crossed:
                        self._ghosts.append((_intersection((px, py), cur, s.top, s.bottom), now))
                    self.ignored_count += len(crossed)
                    self._last_ignored = now
                    continue

                velocity = min(1.0, speed / FULL_VELOCITY_PX_S)
                fired = False
                for s in crossed:
                    key = (fid, s.index)
                    if now - self._last_pluck.get(key, 0.0) < self.cooldown:
                        continue
                    if now - self._last_string.get(s.index, 0.0) < STRING_COOLDOWN_SEC:
                        continue
                    self._last_pluck[key] = now
                    self._last_string[s.index] = now
                    events.append(harp.pluck(s.index, (handed, finger), velocity))
                    self.pluck_count += 1
                    self.finger_plucks[finger] = self.finger_plucks.get(finger, 0) + 1
                    fired = True
                if fired:
                    self._fires[fid] = (now, cur)

        for fid in list(self._hist):
            if fid not in seen:
                del self._hist[fid]
                self._ok_t.pop(fid, None)
        for fid in list(self._fires):
            if now - self._fires[fid][0] > FIRE_FLASH_SEC:
                del self._fires[fid]
        del self._ghosts[:-64]
        return events

    # ---------- 화면 표시 ----------
    def draw(self, frame, harp: Optional[Harp] = None, debug: bool = False):
        now = time.perf_counter()
        h, w = frame.shape[:2]

        self._ghosts = [(p, t) for p, t in self._ghosts if now - t < GHOST_SEC]
        for p, t in self._ghosts:
            k = (now - t) / GHOST_SEC
            cv2.circle(frame, p, 4 + int(3 * k), T.mix(T.MUTED, T.FAINT, k), 1, T.LINE)

        for fid, (pos, mode, st, info) in self._tips.items():
            self._draw_tip(frame, pos, mode, info)
            if debug:
                self._draw_flick_bar(frame, pos, fid[1], info, w, h)

        for fid, (t, pos0) in self._fires.items():
            k = (now - t) / FIRE_FLASH_SEC
            if k >= 1.0:
                continue
            pos = self._tips[fid][0] if fid in self._tips else pos0
            r = int(9 + 12 * k)
            cv2.circle(frame, pos, r, T.mix(T.SOFT_BLUE, T.FAINT, k), 2 if k < 0.5 else 1, T.LINE)

        if harp is not None:
            self._draw_status(frame, harp, now, debug)
        return frame

    def _draw_tip(self, frame, pos, mode, info: FlickInfo):
        if mode == MODE_PLAY and self.gating:
            cv2.circle(frame, pos, 6, T.TEAL, -1, T.LINE)
            cv2.circle(frame, pos, 7, T.TEAL_DARK, 1, T.LINE)
            return
        if not self.gating:
            cv2.circle(frame, pos, 5, T.TEAL, -1, T.LINE)
            return
        cv2.circle(frame, pos, 7, T.CHARCOAL, 3, T.LINE)
        cv2.circle(frame, pos, 7, T.MUTED, 1, T.LINE)
        if info.judged and info.rel > 0 and info.need > 0:
            p = max(0.0, min(1.0, info.rel / info.need))
            if p > 0.15:
                cv2.ellipse(frame, pos, (11, 11), -90, 0, int(360 * p), T.mix(T.TEAL, T.FAINT, 0.5), 1, T.LINE)

    def _draw_flick_bar(self, frame, pos, finger, info: FlickInfo, w, h):
        cfg = self.cfg
        if cfg is None or info.need <= 0:
            return
        g = FINGER_GAIN.get(finger, 1.0)
        x = min(w - 96, pos[0] + 13)
        y1 = max(0, min(h - FLICK_BAR_H - 2, pos[1] - FLICK_BAR_H // 2))
        y2 = y1 + FLICK_BAR_H
        top = info.need * 2.0

        def level_y(v):
            return y2 - int(round(FLICK_BAR_H * max(0.0, min(1.0, v / top))))

        cv2.rectangle(frame, (x, y1), (x + 4, y2), T.CHARCOAL, -1)
        fill_top = level_y(info.rel)
        if fill_top < y2:
            cv2.rectangle(frame, (x, fill_top), (x + 4, y2), T.TEAL if info.ok else T.MUTED, -1)
        cv2.rectangle(frame, (x, y1), (x + 4, y2), T.FAINT, 1)
        yo = level_y(info.need)
        cv2.line(frame, (x - 3, yo), (x + 7, yo), T.TEAL, 1)
        if finger == "thumb":
            c = f"d {info.close:.2f}"
        else:
            c = ("c --" if info.curl_rise is None else f"c {info.curl_rise:+.2f}") + f" d {info.close:+.2f}"
        share_need = cfg["share"] * (0.6 + 0.4 * g)
        T.text(frame, f"r {info.rel:.2f}  s {info.share:.1f}", (x + 9, y1 + 11), 0.32,
               T.TEXT if info.share >= share_need else T.FAINT)
        T.text(frame, c, (x + 9, y1 + 23), 0.3, T.TEAL if info.closing else T.FAINT)

    def _draw_status(self, frame, harp, now, debug):
        h, w = frame.shape[:2]
        items = []          # (아이콘 종류, 글자, 색)
        if not self.gating:
            items.append(("none", "pluck check off", T.FAINT))
        elif self._tips and not self._landmarks_seen:
            items.append(("none", "no hand landmarks", T.AMBER))
        else:
            modes = [tip[1] for tip in self._tips.values()]
            n_play = sum(1 for m in modes if m == MODE_PLAY)
            n_move = len(modes) - n_play
            items.append(("play", f"PLUCK {n_play}", T.TEAL if n_play else T.FAINT))
            items.append(("move", f"MOVE {n_move}", T.MUTED if n_move else T.FAINT))
            if now - self._last_ignored < HINT_SEC:
                items.append(("none", "flick a finger", T.AMBER))
        items.append(("none", self.sensitivity, T.FAINT))
        if debug:
            short = {"thumb": "T", "index": "I", "middle": "M", "ring": "R", "pinky": "P"}
            per = " ".join(f"{short.get(f, f[:1].upper())}{self.finger_plucks.get(f, 0)}" for f in self.fingers)
            items.append(("none", f"skip {self.ignored_count} / {per}", T.FAINT))

        scale, icon_w, gap, sep, pad, ph = 0.42, 10, 6, 14, 12, 24
        widths = []
        for kind, label, col in items:
            tw, _ = T.text_size(label, scale)
            widths.append(tw + (icon_w + gap if kind != "none" else 0))
        total = sum(widths) + sep * (len(items) - 1) + 2 * pad

        xs = [s.top[0] for s in harp.strings] + [s.bottom[0] for s in harp.strings]
        cx = (min(xs) + max(xs)) // 2
        x1 = int(max(8, min(w - 8 - total, cx - total // 2)))
        y1 = T.MAIN_TOP + 36
        T.glass(frame, (x1, y1, x1 + total, y1 + ph), radius=ph // 2, alpha=0.7)

        x = x1 + pad
        cy = y1 + ph // 2
        for (kind, label, col), wd in zip(items, widths):
            if kind == "play":
                cv2.circle(frame, (x + 5, cy), 4, col, -1, T.LINE)
                x += icon_w + gap
            elif kind == "move":
                cv2.circle(frame, (x + 5, cy), 4, col, 1, T.LINE)
                x += icon_w + gap
            tw, th = T.text_size(label, scale)
            T.text(frame, label, (x, cy + th // 2), scale, col)
            x += tw + sep
