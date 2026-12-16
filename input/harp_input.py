"""손끝 이동 선분이 하프 현을 가로지르면 '튕김'으로 판정한다.

main.py에서 매 프레임
    events = harp_input.update(hand_data, harp, frame_width)
    ...
    harp_input.draw(frame, harp, debug)      # harp.draw() 뒤에
를 부른다. 판정에 성공하면 harp.pluck()을 호출해 애니메이션·이벤트가 함께 처리된다.

인식 손가락: 엄지·검지·중지·약지 (instruments.harp.ACTIVE_FINGERS). 새끼손가락은 제외.

펴짐 / 구부림 (input/finger_state.py, 민감도 SENSITIVITY)
  - 손가락마다 '편 상태' 기준값을 따라가며, 그보다 조금 더 구부리면 연주 가능(PLAY)
  - 곧게 편 손가락으로 현을 지나가면 '단순 이동': 소리 없음, 지나간 자리에 옅은 회색 점만 잠깐 남는다
  - 구부린 직후 hold 시간 동안도 연주 가능, 이동의 시작·끝 중 한쪽만 연주 가능이어도 연주
    (현을 지나는 순간의 랜드마크 흔들림으로 놓치지 않게)
  - 랜드마크가 없거나 그 손가락 판정값이 없으면 판정 없이 연주 (막히는 쪽보다 소리 나는 쪽으로)
  - 너무 안 되면 SENSITIVITY = "easy", 펴진 손에도 소리가 나면 "strict", 판정 자체를 끄려면 "off"

튕김 방향 제한 (harp.pluck_direction)
  - 하프 오른쪽: 손가락이 오른쪽 → 왼쪽으로 지날 때만
  - 하프 왼쪽:   손가락이 왼쪽 → 오른쪽으로 지날 때만

무시하는 경우
  - 손가락이 MAX_GAP_SEC보다 오래 안 보였다가 나타남 (점프 오탐)
  - 한 프레임에 화면 너비의 MAX_JUMP_RATIO 이상 이동 (추적 오류)
  - 정해진 방향으로 MIN_DIRECTION_DX 미만 이동 / MIN_PLUCK_SPEED_PX_S 미만의 느린 이동
  - 같은 (손가락, 현)이 PLUCK_COOLDOWN_SEC 안에 다시 튕김
  - 같은 현을 STRING_COOLDOWN_SEC 안에 다른 손가락이 또 튕김

화면 표시 (기존 다크 글래스 톤)
  - 손끝: 회색 빈 원 = 이동(펴짐) / 청록 점 = 연주 가능(구부림), 바깥 청록 고리 = 구부리는 중
  - 튕김 순간: 소프트 블루 고리가 퍼지며 사라짐
  - 하프 제목 아래 작은 상태 알약: PLAY n · MOVE n · 민감도, 펴진 채 현을 지나가면 'bend a little' 안내
  - debug=True(main.py의 d 키): 손끝 옆 curl 막대(기준값·켜짐 문턱 눈금) + 수치, 무시/연주 횟수
"""
import math
import time
from typing import Dict, List, Optional, Tuple

import cv2

from instruments.harp import (Harp, PluckEvent, active_fingertips, segments_intersect,
                              PLUCK_COOLDOWN_SEC, ACTIVE_FINGERS, EXCLUDED_FINGERS)
from input.finger_state import FingerStateTracker, FingerStatus
from ui import theme as T

SENSITIVITY = "normal"       # "easy" / "normal" / "strict" / "off"

MAX_GAP_SEC = 0.20
MAX_JUMP_RATIO = 0.35
FULL_VELOCITY_PX_S = 900.0
MIN_PLUCK_SPEED_PX_S = 160.0
MIN_DIRECTION_DX = 1
STRING_COOLDOWN_SEC = 0.08

FIRE_FLASH_SEC = 0.28
GHOST_SEC = 0.35
HINT_SEC = 1.5
CURL_BAR_H = 26

MODE_PLAY, MODE_MOVE = "play", "move"

FingerId = Tuple[str, str]


def _intersection(p1, p2, q1, q2) -> Tuple[int, int]:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if d == 0:
        return int((x1 + x2) / 2), int((y1 + y2) / 2)
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / d
    return int(round(x1 + t * (x2 - x1))), int(round(y1 + t * (y2 - y1)))


class HarpInput:
    def __init__(self, cooldown: float = PLUCK_COOLDOWN_SEC, fingers=ACTIVE_FINGERS,
                 sensitivity: str = SENSITIVITY):
        self.cooldown = cooldown
        self.fingers = tuple(f for f in fingers if f not in EXCLUDED_FINGERS)
        self.finger_state = FingerStateTracker(self.fingers, sensitivity)
        self._last_pos: Dict[FingerId, Tuple[Tuple[int, int], float]] = {}
        self._last_mode: Dict[FingerId, str] = {}
        self._last_pluck: Dict[Tuple[FingerId, int], float] = {}
        self._last_string: Dict[int, float] = {}
        self._tips: Dict[FingerId, Tuple[Tuple[int, int], str, Optional[FingerStatus]]] = {}
        self._fires: Dict[FingerId, Tuple[float, Tuple[int, int]]] = {}
        self._ghosts: List[Tuple[Tuple[int, int], float]] = []
        self._last_ignored = -1e9
        self.ignored_count = 0
        self.pluck_count = 0

    # ---------- 민감도 ----------
    @property
    def sensitivity(self) -> str:
        return self.finger_state.sensitivity

    def set_sensitivity(self, name: str) -> str:
        return self.finger_state.set_sensitivity(name)

    def cycle_sensitivity(self) -> str:
        return self.finger_state.cycle_sensitivity()

    def reset(self) -> None:
        self._last_pos.clear()
        self._last_mode.clear()
        self._last_pluck.clear()
        self._last_string.clear()
        self._tips.clear()
        self._fires.clear()
        self._ghosts.clear()
        self._last_ignored = -1e9
        self.finger_state.reset()

    # ---------- 판정 ----------
    def _mode(self, st: Optional[FingerStatus], now: float) -> str:
        fs = self.finger_state
        if not fs.available or not fs.gating or st is None:
            return MODE_PLAY                     # 판정할 수 없으면 막지 않는다
        return MODE_PLAY if st.can_play(now, fs.hold) else MODE_MOVE

    def finger_modes(self) -> Dict[FingerId, str]:
        return {fid: mode for fid, (pos, mode, st) in self._tips.items()}

    def update(self, hand_data, harp: Harp, frame_width: int = 640) -> List[PluckEvent]:
        now = time.perf_counter()
        events: List[PluckEvent] = []
        seen = set()
        direction = harp.pluck_direction
        statuses = self.finger_state.update(hand_data, now)
        self._tips = {}

        for finger_id, cur in active_fingertips(hand_data):
            if finger_id[1] not in self.fingers:
                continue
            cur = (int(cur[0]), int(cur[1]))
            seen.add(finger_id)
            st = statuses.get(finger_id)
            mode = self._mode(st, now)
            self._tips[finger_id] = (cur, mode, st)

            prev = self._last_pos.get(finger_id)
            prev_mode = self._last_mode.get(finger_id, mode)
            self._last_pos[finger_id] = (cur, now)
            self._last_mode[finger_id] = mode
            if prev is None:
                continue
            (px, py), pt = prev
            dt = now - pt
            if dt <= 0 or dt > MAX_GAP_SEC:
                continue
            dx = cur[0] - px
            dist = math.hypot(dx, cur[1] - py)
            if dist == 0 or dist > frame_width * MAX_JUMP_RATIO:
                continue
            if dx * direction < MIN_DIRECTION_DX:
                continue
            speed = dist / dt
            if speed < MIN_PLUCK_SPEED_PX_S:
                continue

            crossed = [s for s in harp.strings if segments_intersect((px, py), cur, s.top, s.bottom)]
            if not crossed:
                continue
            crossed.sort(key=lambda s: ((s.top[0] + s.bottom[0]) / 2.0 - px) * direction)

            # 이번 이동의 시작 또는 끝 중 한쪽이라도 연주 가능이면 연주로 본다
            playing = mode == MODE_PLAY or prev_mode == MODE_PLAY
            if not playing:
                for s in crossed:
                    self._ghosts.append((_intersection((px, py), cur, s.top, s.bottom), now))
                self.ignored_count += len(crossed)
                self._last_ignored = now
                continue

            velocity = min(1.0, speed / FULL_VELOCITY_PX_S)
            fired = False
            for s in crossed:
                key = (finger_id, s.index)
                if now - self._last_pluck.get(key, 0.0) < self.cooldown:
                    continue
                if now - self._last_string.get(s.index, 0.0) < STRING_COOLDOWN_SEC:
                    continue
                self._last_pluck[key] = now
                self._last_string[s.index] = now
                events.append(harp.pluck(s.index, finger_id, velocity))
                self.pluck_count += 1
                fired = True
            if fired:
                self._fires[finger_id] = (now, cur)

        for fid in list(self._last_pos):
            if fid not in seen:
                del self._last_pos[fid]
                self._last_mode.pop(fid, None)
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

        for fid, (pos, mode, st) in self._tips.items():
            self._draw_tip(frame, pos, mode, st)
            if debug:
                self._draw_curl_bar(frame, pos, st, w, h)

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

    @staticmethod
    def _draw_tip(frame, pos, mode, st):
        if mode == MODE_MOVE:
            cv2.circle(frame, pos, 7, T.CHARCOAL, 3, T.LINE)
            cv2.circle(frame, pos, 7, T.MUTED, 1, T.LINE)
            return
        cv2.circle(frame, pos, 6, T.TEAL, -1, T.LINE)
        cv2.circle(frame, pos, 7, T.TEAL_DARK, 1, T.LINE)
        if st is not None and st.curling:
            cv2.circle(frame, pos, 11, T.TEAL, 1, T.LINE)

    def _draw_curl_bar(self, frame, pos, st, w, h):
        if st is None:
            return
        fs = self.finger_state
        x = min(w - 70, pos[0] + 13)
        y1 = max(0, min(h - CURL_BAR_H - 2, pos[1] - CURL_BAR_H // 2))
        y2 = y1 + CURL_BAR_H

        def level_y(v):
            return y2 - int(round(CURL_BAR_H * max(0.0, min(1.0, v))))

        cv2.rectangle(frame, (x, y1), (x + 4, y2), T.CHARCOAL, -1)
        fill_top = level_y(st.curl)
        if fill_top < y2:
            cv2.rectangle(frame, (x, fill_top), (x + 4, y2), T.TEAL if st.bent else T.MUTED, -1)
        cv2.rectangle(frame, (x, y1), (x + 4, y2), T.FAINT, 1)
        cv2.line(frame, (x - 2, level_y(st.baseline)), (x + 6, level_y(st.baseline)), T.FAINT, 1)
        if fs.gating:
            yo = level_y(fs.on_level(st))
            cv2.line(frame, (x - 3, yo), (x + 7, yo), T.TEAL, 1)
        label = f"{st.curl:.2f}" + (" ^" if st.curling else "")
        T.text(frame, label, (x + 9, y1 + 11), 0.32, T.TEXT)
        T.text(frame, f"b {st.baseline:.2f}", (x + 9, y1 + 23), 0.3, T.FAINT)

    def _draw_status(self, frame, harp, now, debug):
        h, w = frame.shape[:2]
        fs = self.finger_state
        items = []          # (아이콘 종류, 글자, 색)
        if (not fs.available or not fs.gating) and self._tips:
            items.append(("none", "bend check off", T.FAINT))
        else:
            modes = [m for (_, m, _) in self._tips.values()]
            n_play = sum(1 for m in modes if m == MODE_PLAY)
            n_move = len(modes) - n_play
            items.append(("play", f"PLAY {n_play}", T.TEAL if n_play else T.FAINT))
            items.append(("move", f"MOVE {n_move}", T.MUTED if n_move else T.FAINT))
            if n_play == 0 and now - self._last_ignored < HINT_SEC:
                items.append(("none", "bend a little", T.AMBER))
        items.append(("none", fs.sensitivity, T.FAINT))
        if debug:
            items.append(("none", f"skip {self.ignored_count} / pluck {self.pluck_count}", T.FAINT))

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
