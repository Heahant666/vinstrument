"""12현 하프 화면 UI — 여러 옥타브 (C1 ~ G7, 실제 그랜드 하프 음역).

소리는 내지 않는다. 손가락이 현을 가로지르면 PluckEvent를 만들어 애니메이션·리스너·큐로 넘긴다.
좌표계: "left/right"는 화면 기준 (camera.py가 거울 반전하므로 화면 오른쪽 = 사용자 오른손 쪽).

옥타브 창
  - 현은 항상 STRING_COUNT(12)개, 간격도 그대로. 보이는 음역(창)만 옮긴다 (기본 C4 ~ G5)
  - 하프 양쪽 끝의 반투명 동그라미 화살표를 클릭하면 한 옥타브씩 이동
    · 긴 현(낮은 음) 쪽 화살표 = 한 옥타브 아래 / 짧은 현(높은 음) 쪽 화살표 = 한 옥타브 위
    · 화살표 아래 작은 글자 = 이동하면 맨 아래 현이 될 음
  - 반음(C#, F# 등)은 페달 없이 바로 아래 자연음 현에 붙인다 (C# → C, F# → F)

창보다 넓은 구간 (재생 중)
  - follow_humming_note(): 피아노처럼 지금 음과 다음 음들을 보고 창을 자동으로 옮긴다
    (지금 음/화음이 최대한 많이 보이고, 뒤따르는 음이 연속으로 많이 보이고, 덜 움직이는 위치)
  - 화음·멜로디가 12현보다 넓으면 창 밖 음은 소리만 나고, 그쪽 화살표가 소프트 블루로 켜지며
    화살표 위에 창 밖 음 이름이 뜬다. 곧 나올 음이 창 밖이면 화살표 위에 작은 점
  - 직접 화살표를 누르면 MANUAL_HOLD_SEC 동안 자동 이동을 멈춘다

배치
  - 오른쪽 배치: 현이 화면 오른쪽, 바깥(긴 저음 현)이 오른쪽 끝. 손가락이 오른쪽→왼쪽으로 지날 때만 튕김
  - 왼쪽 배치: 거울 반전. 왼쪽→오른쪽으로 지날 때만 튕김 (판정은 input/harp_input.py, pluck_direction 사용)
  - 위치전환·고정 버튼은 main.py가 음표 생성 패널(하프 반대편)에 넣는다

손가락: 엄지·검지·중지·약지(ACTIVE_FINGERS)만 현을 튕긴다. 새끼손가락(EXCLUDED_FINGERS)은 뺀다.
현 색은 ui/theme.py의 음이름 색(NOTE_PC_COLORS) — 피아노 건반 음이름 칩과 같은 색.
"""
import math
import time
from collections import deque
from dataclasses import dataclass
from numbers import Integral
from typing import Callable, Deque, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from humming.model import NOTE_NAMES, midi_to_name
from ui import theme as T

HARP_LOWEST = "C1"           # 전체 음역 (그랜드 하프 47현: C1 ~ G7)
HARP_HIGHEST = "G7"
STRING_COUNT = 12            # 화면에 보이는 현 개수
START_NOTE = "C4"            # 처음 창의 맨 아래 현
OCTAVE_STEP = 7              # 화살표 한 번 = 자연음 7개 = 한 옥타브
HARP_NOTES = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5", "D5", "E5", "F5", "G5"]   # 기본 창 (호환용)

WHITE_PCS = (0, 2, 4, 5, 7, 9, 11)

HARP_SIDE = "auto"
MIRROR_MODE = True
SIDE_DEADZONE = 0.08
SIDE_HOLD_SEC = 0.6
SIDE_MIN_INTERVAL_SEC = 1.0
SIDE_MODES = ("auto", "left", "right")

PLUCK_COOLDOWN_SEC = 0.25
VIBRATE_SEC = 0.45
ACTIVE_FINGERS = ("thumb", "index", "middle", "ring")   # 현을 튕기는 손가락
EXCLUDED_FINGERS = ("pinky",)                           # 하프에서 인식하지 않는 손가락

EDGE_PAD = 36               # 가장 바깥 현(기울어진 위 끝 포함)과 화면 끝 사이 최소 여백
REGION_RATIO = 0.46         # 현 영역 가로 폭 (화면 너비 비율)
LEAN_RATIO = 0.12           # 바깥 현이 위에서 바깥으로 기울어지는 폭

ARROW_R = 20                # 옥타브 화살표 반지름
ARROW_GAP = 14              # 화살표와 가장자리 현 사이
ARROW_ALPHA = 0.45          # 반투명 정도 (평소)
ARROW_HOVER_ALPHA = 0.72
SHIFT_FLASH_SEC = 1.0       # 창이 바뀐 뒤 음역 글자를 강조하는 시간
MANUAL_HOLD_SEC = 3.0       # 직접 옮긴 뒤 자동 이동을 멈추는 시간
HINT_LOOKAHEAD = 3          # 곧 나올 음 중 몇 개까지 창 밖 힌트를 볼지

COLOR_C = T.NOTE_PC_COLORS[0]
COLOR_F = T.NOTE_PC_COLORS[5]
COLOR_BY_PC = {pc: c for pc, c in T.NOTE_PC_COLORS.items() if pc not in (0, 5)}
HUMMING_COLOR = T.SOFT_BLUE
PRESSED_COLOR = T.TEAL
FRAME_COLOR = (70, 95, 130)


# ---------- 음 계산 ----------
def note_name_to_midi(name: str) -> int:
    pc = name[:-1]
    return (int(name[-1]) + 1) * 12 + NOTE_NAMES.index(pc)


def snap_natural(midi: int) -> int:
    """반음은 바로 아래 자연음으로 (페달 없음): C# → C, F# → F"""
    m = int(midi)
    return m if m % 12 in WHITE_PCS else m - 1


def white_index(midi: int) -> int:
    """자연음 절대 번호 (C4 = 28). 반음은 아래 자연음 번호."""
    m = snap_natural(midi)
    return (m // 12 - 1) * 7 + WHITE_PCS.index(m % 12)


def white_to_midi(idx: int) -> int:
    octave, k = divmod(int(idx), 7)
    return 12 * (octave + 1) + WHITE_PCS[k]


def string_color(midi: int) -> Tuple[int, int, int]:
    return T.note_color(midi)


def is_active_finger(finger_name: str) -> bool:
    return finger_name in ACTIVE_FINGERS and finger_name not in EXCLUDED_FINGERS


def _as_group(x) -> List[int]:
    if x is None:
        return []
    if isinstance(x, Integral):
        return [int(x)]
    return [int(m) for m in x]


@dataclass
class HarpString:
    index: int
    midi: int
    name: str
    color: Tuple[int, int, int]
    top: Tuple[int, int] = (0, 0)
    bottom: Tuple[int, int] = (0, 0)
    vibrate_until: float = 0.0
    vibrate_amp: float = 0.0
    pressed_until: float = 0.0

    def is_vibrating(self, now: float) -> bool:
        return now < self.vibrate_until


@dataclass
class PluckEvent:
    string_index: int
    midi: int
    note_name: str
    finger_id: Tuple[str, str]
    timestamp: float
    velocity: float = 1.0

    def to_dict(self) -> dict:
        return {"string_index": self.string_index, "midi": self.midi, "note_name": self.note_name,
                "finger_id": list(self.finger_id), "timestamp": self.timestamp, "velocity": self.velocity}


def active_fingertips(hand_data) -> List[Tuple[Tuple[str, str], Tuple[int, int]]]:
    """하프에서 쓰는 손가락 끝만: [((손, 손가락), (x, y)), ...]  — 새끼손가락 제외"""
    out = []
    if not hand_data or not hand_data.get("detected"):
        return out
    for hand in hand_data.get("hands", []):
        handed = hand.get("handedness", "Unknown")
        fingers = hand.get("fingers", {})
        for finger_name in ACTIVE_FINGERS:
            if not is_active_finger(finger_name):
                continue
            f = fingers.get(finger_name)
            if not f or f.get("pixel") is None:
                continue
            out.append(((handed, finger_name), tuple(f["pixel"])))
    return out


class Harp:
    def __init__(self, notes: List[str] = None, side: str = HARP_SIDE,
                 lowest: str = HARP_LOWEST, highest: str = HARP_HIGHEST):
        names = list(notes) if notes else None
        self.string_count = len(names) if names else STRING_COUNT
        self.lowest_midi = snap_natural(note_name_to_midi(lowest))
        self.highest_midi = snap_natural(note_name_to_midi(highest))
        self._lo_idx = white_index(self.lowest_midi)
        self._hi_idx = white_index(self.highest_midi)

        self.strings: List[HarpString] = [HarpString(i, 0, "", (0, 0, 0)) for i in range(self.string_count)]
        self._midi_to_string: Dict[int, HarpString] = {}
        self.window_start = self._lo_idx
        start_midi = note_name_to_midi(names[0]) if names else note_name_to_midi(START_NOTE)
        self._apply_window(white_index(start_midi))

        self._shift_t = -1e9
        self._manual_t = -1e9
        self._out_low: List[int] = []
        self._out_high: List[int] = []
        self._hint_low = False
        self._hint_high = False
        self.mouse = (-1, -1)
        self.low_arrow = (0, 0)       # 긴 현(낮은 음) 쪽 화살표 중심
        self.high_arrow = (0, 0)      # 짧은 현(높은 음) 쪽 화살표 중심
        self._harp_mid_x = 0

        self.side_mode = side
        self.screen_side = "right" if side == "auto" else side
        self._side_changed_at = time.perf_counter()
        self._side_vote = None
        self._side_vote_t0 = self._side_changed_at
        self.is_position_locked = False
        self.side_button = None
        self.lock_button = None

        self.humming_highlighted_key: Optional[int] = None
        self._humming_strings: Set[int] = set()

        self._listeners: List[Callable[[PluckEvent], None]] = []
        self.events: Deque[PluckEvent] = deque(maxlen=256)

        self.animation = _NoAnimation()

    # ---------- 옥타브 창 ----------
    def _window_limits(self) -> Tuple[int, int]:
        lo = self._lo_idx
        return lo, max(lo, self._hi_idx - (self.string_count - 1))

    def _apply_window(self, start: int) -> None:
        lo, hi = self._window_limits()
        start = max(lo, min(hi, int(start)))
        self.window_start = start
        self._midi_to_string = {}
        for i, s in enumerate(self.strings):
            m = white_to_midi(start + i)
            s.midi, s.name, s.color = m, midi_to_name(m), string_color(m)
            self._midi_to_string[m] = s

    def set_window_start(self, start: int, manual: bool = False) -> bool:
        lo, hi = self._window_limits()
        start = max(lo, min(hi, int(start)))
        if start == self.window_start:
            return False
        self._apply_window(start)
        now = time.perf_counter()
        self._shift_t = now
        if manual:
            self._manual_t = now
        return True

    def shift_octave(self, direction: int, manual: bool = True) -> bool:
        """direction +1 = 한 옥타브 위, -1 = 한 옥타브 아래"""
        return self.set_window_start(self.window_start + OCTAVE_STEP * (1 if direction > 0 else -1), manual)

    def can_shift(self, direction: int) -> bool:
        lo, hi = self._window_limits()
        return self.window_start < hi if direction > 0 else self.window_start > lo

    def _white_of(self, midi: int) -> int:
        m = max(self.lowest_midi, min(self.highest_midi, snap_natural(midi)))
        return white_index(m)

    def _in_window(self, w: int, start: Optional[int] = None) -> bool:
        s = self.window_start if start is None else start
        return s <= w <= s + self.string_count - 1

    # ---------- 가용 음역 / 현 목록 ----------
    @property
    def string_midis(self) -> List[int]:
        """지금 창의 현 MIDI 목록 (낮은 음부터)"""
        return [s.midi for s in self.strings]

    @property
    def midis(self) -> List[int]:
        return self.string_midis

    @property
    def window_range(self) -> Tuple[int, int]:
        return self.strings[0].midi, self.strings[-1].midi

    @property
    def min_midi(self) -> int:
        return self.lowest_midi

    @property
    def max_midi(self) -> int:
        return self.highest_midi

    @property
    def note_range(self) -> Tuple[int, int]:
        """하프 전체 음역 (옥타브 이동으로 닿는 범위)"""
        return self.lowest_midi, self.highest_midi

    @property
    def scale_midis(self) -> List[int]:
        """전체 음역의 자연음 목록 (연주 녹음·연주 삽입의 후보/스냅 기준)"""
        return [white_to_midi(i) for i in range(self._lo_idx, self._hi_idx + 1)]

    def has_string(self, midi: Optional[int]) -> bool:
        return midi is not None and int(midi) in self._midi_to_string

    def range_info(self) -> dict:
        return {
            "strings": self.string_midis,
            "names": [s.name for s in self.strings],
            "window": self.window_range,
            "min_midi": self.min_midi,
            "max_midi": self.max_midi,
        }

    # ---------- 공통 인터페이스 ----------
    @property
    def pluck_direction(self) -> int:
        """하프 오른쪽 → -1(오른쪽→왼쪽), 왼쪽 → +1(왼쪽→오른쪽)"""
        return -1 if self.screen_side == "right" else +1

    @property
    def side_label(self) -> str:
        return {"auto": "AUTO", "left": "L", "right": "R"}[self.side_mode]

    def string_for_midi(self, midi: Optional[int]) -> Optional[HarpString]:
        return None if midi is None else self._midi_to_string.get(int(midi))

    def nearest_string(self, midi: Optional[int]) -> Optional[HarpString]:
        """지금 창에서 그 음을 낼 현 (반음은 아래 자연음). 창 밖이면 None."""
        if midi is None:
            return None
        return self._midi_to_string.get(snap_natural(midi))

    def snap_midi(self, midi: int) -> int:
        return max(self.lowest_midi, min(self.highest_midi, snap_natural(midi)))

    def highlight_notes(self, midis) -> None:
        now = time.perf_counter()
        for m in midis:
            s = self.string_for_midi(m)
            if s:
                s.pressed_until = now + 0.12

    def highlight_humming_note(self, midi) -> None:
        """재생 중인 음(정수) 또는 화음(음 목록)의 현을 함께 표시·진동. 창 밖 음은 화살표 쪽에 모은다."""
        group = _as_group(midi)
        strings: Set[int] = set()
        low: List[int] = []
        high: List[int] = []
        for m in group:
            w = self._white_of(m)
            if self._in_window(w):
                strings.add(w - self.window_start)
            elif w < self.window_start:
                low.append(m)
            else:
                high.append(m)

        if strings and strings != self._humming_strings:
            now = time.perf_counter()
            for i in strings:
                st = self.strings[i]
                st.vibrate_until = now + VIBRATE_SEC
                st.vibrate_amp = 6.0

        self._humming_strings = strings
        self._out_low, self._out_high = sorted(low), sorted(high)
        self.humming_highlighted_key = group[0] if group else None

    def _update_hints(self, ups: List[List[int]]) -> None:
        low = high = False
        for g in ups[:HINT_LOOKAHEAD]:
            for m in g:
                w = self._white_of(m)
                if w < self.window_start:
                    low = True
                elif w > self.window_start + self.string_count - 1:
                    high = True
        self._hint_low, self._hint_high = low, high

    def follow_humming_note(self, midi, upcoming=()) -> None:
        """재생 중 창 자동 이동. 지금 음/화음이 최대한 많이 보이고, 다음 음들이 연속으로 많이 보이는 곳으로."""
        cur = _as_group(midi)
        ups = [g for g in (_as_group(u) for u in upcoming) if g]
        if not cur:
            self._hint_low = self._hint_high = False
            return
        if time.perf_counter() - self._manual_t < MANUAL_HOLD_SEC:
            self._update_hints(ups)
            return

        n = self.string_count
        lo, hi = self._window_limits()
        start = self.window_start
        cw = [self._white_of(m) for m in cur]
        uw = [[self._white_of(m) for m in g] for g in ups]

        def all_in(ws, s):
            return all(s <= w <= s + n - 1 for w in ws)

        def covering(ws):
            return [s for s in range(max(ws) - (n - 1), min(ws) + 1) if lo <= s <= hi]

        if all_in(cw, start):
            if not uw or all_in(uw[0], start):
                self._update_hints(ups)
                return
            cands = covering(cw + uw[0])
            if not cands:
                self._update_hints(ups)
                return
        else:
            cands = covering(cw) or list(range(lo, hi + 1))

        def score(s):
            seen_now = sum(1 for w in cw if s <= w <= s + n - 1)
            shown = 0
            for ws in uw:
                if all_in(ws, s):
                    shown += 1
                else:
                    break
            return (seen_now, shown, -abs(s - start), 1 if (s - self._lo_idx) % 7 == 0 else 0)

        best = max(cands, key=score)
        if best != start:
            self.set_window_start(best)
        self._update_hints(ups)

    # ---------- 마우스: 옥타브 화살표 ----------
    def _arrow_hit(self, x, y) -> int:
        r2 = (ARROW_R + 4) ** 2
        if (x - self.low_arrow[0]) ** 2 + (y - self.low_arrow[1]) ** 2 <= r2:
            return -1
        if (x - self.high_arrow[0]) ** 2 + (y - self.high_arrow[1]) ** 2 <= r2:
            return +1
        return 0

    def handle_mouse(self, event, x, y, flags, param) -> None:
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            d = self._arrow_hit(x, y)
            if d and self.can_shift(d):
                self.shift_octave(d, manual=True)

    def get_key_at(self, x, y) -> Optional[int]:
        best, best_d = None, 12.0
        for s in self.strings:
            d = _point_segment_distance((x, y), s.top, s.bottom)
            if d < best_d:
                best, best_d = s.midi, d
        return best

    # ---------- 이벤트 ----------
    def add_listener(self, fn: Callable[[PluckEvent], None]) -> None:
        self._listeners.append(fn)

    def pop_events(self) -> List[PluckEvent]:
        out = list(self.events)
        self.events.clear()
        return out

    def pluck(self, string_index: int, finger_id=("Unknown", "index"), velocity: float = 1.0) -> PluckEvent:
        s = self.strings[string_index]
        now = time.perf_counter()
        s.vibrate_until = now + VIBRATE_SEC
        s.vibrate_amp = 4.0 + 6.0 * max(0.0, min(1.0, velocity))
        s.pressed_until = now + 0.12
        ev = PluckEvent(string_index, s.midi, s.name, tuple(finger_id), now, float(velocity))
        self.events.append(ev)
        for fn in self._listeners:
            fn(ev)
        return ev

    # ---------- 좌/우 배치 ----------
    def _set_side(self, side: str) -> None:
        if side != self.screen_side:
            self.screen_side = side
            self._side_changed_at = time.perf_counter()

    def cycle_side_mode(self) -> None:
        """위치전환 버튼: auto → left → right → auto"""
        self.side_mode = SIDE_MODES[(SIDE_MODES.index(self.side_mode) + 1) % len(SIDE_MODES)]
        if self.side_mode != "auto":
            self._set_side(self.side_mode)
        self._side_vote = None

    def toggle_position_lock(self):
        """고정 버튼"""
        self.is_position_locked = not self.is_position_locked
        self._side_vote = None

    def update_side(self, user_x, frame_width: Optional[int] = None) -> None:
        now = time.perf_counter()
        if self.is_position_locked:
            return

        if not isinstance(user_x, (int, float)):
            hand_data = user_x
            if not isinstance(frame_width, (int, float)) or frame_width <= 0:
                return
            if not hand_data or not hand_data.get("detected"):
                normalized_x = None
            else:
                centers = []
                for hand in hand_data.get("hands", []):
                    palm = hand.get("palm_center")
                    if palm is not None and len(palm) >= 2:
                        x = float(palm[0])
                    else:
                        fingers = hand.get("fingers", {})
                        xs = [float(f["pixel"][0]) for name, f in fingers.items()
                              if is_active_finger(name) and f and f.get("pixel") is not None
                              and len(f["pixel"]) >= 2]
                        if not xs:
                            continue
                        x = sum(xs) / len(xs)
                    if 0 <= x < frame_width:
                        centers.append(x)
                if centers:
                    normalized_x = (sum(centers) / len(centers)) / float(frame_width)
                else:
                    tips = active_fingertips(hand_data)
                    xs = [float(p[0]) for _, p in tips
                          if p is not None and len(p) >= 2 and 0 <= float(p[0]) < frame_width]
                    normalized_x = sum(xs) / len(xs) / float(frame_width) if xs else None
        else:
            normalized_x = float(user_x)

        if self.side_mode != "auto":
            self._set_side(self.side_mode)
            return
        if normalized_x is None:
            self._side_vote = None
            return
        rel = normalized_x - 0.5
        if abs(rel) < SIDE_DEADZONE:
            self._side_vote = None
            return
        want = "left" if rel > 0 else "right"
        if want == self.screen_side:
            self._side_vote = None
            return
        if self._side_vote != want:
            self._side_vote = want
            self._side_vote_t0 = now
            return
        if (now - self._side_vote_t0 >= SIDE_HOLD_SEC
                and now - self._side_changed_at >= SIDE_MIN_INTERVAL_SEC):
            self._set_side(want)
            self._side_vote = None

    # ---------- 배치 ----------
    @staticmethod
    def _x_at(s: HarpString, y: float) -> float:
        (bx, by), (tx, ty) = s.bottom, s.top
        if by == ty:
            return float(bx)
        t = max(0.0, min(1.0, (by - y) / float(by - ty)))
        return bx + (tx - bx) * t

    def layout(self, w: int, h: int) -> None:
        """현 좌표 + 옥타브 화살표 위치. 가장 바깥 현의 기울어진 위 끝까지 화면 안(EDGE_PAD)에 들어온다."""
        n = len(self.strings)
        region_w = int(w * REGION_RATIO)
        y_top = T.MAIN_TOP + 44
        y_bot = h - T.STATUS_H - 40
        full_len = max(80, y_bot - y_top)
        short_len = int(full_len * 0.45)
        lean = int(region_w * LEAN_RATIO)
        region_w = min(region_w, max(40, w - 2 * EDGE_PAD - lean))

        if self.screen_side == "right":
            x_outer = w - EDGE_PAD - lean
            x_inner = x_outer - region_w
            out_sign = +1
        else:
            x_outer = EDGE_PAD + lean
            x_inner = x_outer + region_w
            out_sign = -1

        lo_x, hi_x = EDGE_PAD, w - EDGE_PAD
        for i, s in enumerate(self.strings):
            t = i / (n - 1) if n > 1 else 0.0
            bx = int(round(x_outer + (x_inner - x_outer) * t))
            length = int(full_len - (full_len - short_len) * t)
            tx = int(round(bx + out_sign * lean * (1 - t)))
            s.bottom = (max(lo_x, min(hi_x, bx)), y_bot)
            s.top = (max(lo_x, min(hi_x, tx)), y_bot - length)

        # 옥타브 화살표: 긴 현 바깥 / 짧은 현 안쪽, 현 아래쪽 1/3 높이
        ya = y_bot - max(46, int(short_len * 0.32))
        off = ARROW_R + ARROW_GAP
        lx = self._x_at(self.strings[0], ya) + out_sign * off
        hx = self._x_at(self.strings[-1], ya) - out_sign * off
        lim_lo, lim_hi = ARROW_R + 6, w - ARROW_R - 6
        self.low_arrow = (int(max(lim_lo, min(lim_hi, lx))), int(ya))
        self.high_arrow = (int(max(lim_lo, min(lim_hi, hx))), int(ya))
        self._harp_mid_x = (x_outer + x_inner) // 2

    # ---------- 그리기 ----------
    def draw(self, frame):
        h, w = frame.shape[:2]
        self.layout(w, h)
        now = time.perf_counter()

        tops = np.array([s.top for s in self.strings], dtype=np.int32)
        bots = np.array([s.bottom for s in self.strings], dtype=np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [np.concatenate([tops, bots[::-1]])], T.CHARCOAL)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        cv2.polylines(frame, [tops], False, FRAME_COLOR, 8, cv2.LINE_AA)
        cv2.line(frame, tuple(bots[0]), tuple(bots[-1]), FRAME_COLOR, 12, cv2.LINE_AA)

        for s in self.strings:
            color, thick = s.color, 2
            if s.index in self._humming_strings:
                color, thick = HUMMING_COLOR, 4
            elif now < s.pressed_until:
                color, thick = PRESSED_COLOR, 4
            if s.is_vibrating(now):
                self._draw_vibrating(frame, s, color, thick, now)
            else:
                cv2.line(frame, s.top, s.bottom, color, thick, cv2.LINE_AA)
            tw, _ = T.text_size(s.name, 0.42)
            lx = max(2, min(w - tw - 2, s.bottom[0] - tw // 2))
            T.text(frame, s.name, (lx, s.bottom[1] + 22), 0.42, s.color)

        # 지금 음역 + 튕김 방향 (창이 바뀐 직후 음역 글자 강조)
        lo_name, hi_name = self.strings[0].name, self.strings[-1].name
        rng = f"{lo_name} - {hi_name}"
        arrow = "R -> L" if self.pluck_direction < 0 else "L -> R"
        title = f"Pluck  {arrow}"
        gap = 18
        tw1, _ = T.text_size(rng, 0.5)
        tw2, _ = T.text_size(title, 0.5)
        xs = [s.top[0] for s in self.strings] + [s.bottom[0] for s in self.strings]
        total = tw1 + gap + tw2
        tx = max(10, min(w - total - 10, (min(xs) + max(xs)) // 2 - total // 2))
        flash = now - self._shift_t < SHIFT_FLASH_SEC
        T.text(frame, rng, (tx, T.MAIN_TOP + 26), 0.5, T.SOFT_BLUE if flash else T.TEXT)
        T.text(frame, title, (tx + tw1 + gap, T.MAIN_TOP + 26), 0.5, T.MUTED)

        self._draw_arrows(frame, w, h)
        return frame

    def _draw_arrows(self, frame, w, h):
        mx, my = self.mouse
        hit = self._arrow_hit(mx, my)
        lo_lim, hi_lim = self._window_limits()
        for d, center, out_notes, hint in ((-1, self.low_arrow, self._out_low, self._hint_low),
                                           (+1, self.high_arrow, self._out_high, self._hint_high)):
            enabled = self.can_shift(d)
            target = self.window_start + OCTAVE_STEP * d
            caption = midi_to_name(white_to_midi(max(lo_lim, min(hi_lim, target)))) if enabled else ""
            kind = "chev_right" if center[0] > self._harp_mid_x else "chev_left"
            self._draw_arrow(frame, center, kind, enabled, hit == d, bool(out_notes), hint and not out_notes,
                             caption, out_notes, w)

    @staticmethod
    def _draw_arrow(frame, center, kind, enabled, hovered, active, hint, caption, out_notes, w):
        cx, cy = center
        r = ARROW_R
        T.glass_circle(frame, center, r, ARROW_HOVER_ALPHA if (hovered and enabled) else ARROW_ALPHA)
        if active:
            cv2.circle(frame, center, r, T.SOFT_BLUE, 2, T.LINE)
            if T.blink(0.8):
                cv2.circle(frame, center, r + 4, T.mix(T.SOFT_BLUE, T.CHARCOAL, 0.4), 1, T.LINE)
        elif hovered and enabled:
            cv2.circle(frame, center, r, T.SOFT_BLUE, 1, T.LINE)
        else:
            cv2.circle(frame, center, r, T.PANEL_BORDER, 1, T.LINE)
        color = T.SOFT_BLUE if active else (T.TEXT if enabled else T.FAINT)
        T.draw_icon(frame, kind, center, 8, color)

        if hint:
            cv2.circle(frame, (cx, cy - r - 7), 3, T.SOFT_BLUE, -1, T.LINE)

        if caption:
            tw, _ = T.text_size(caption, 0.36)
            T.text(frame, caption, (max(2, min(w - tw - 2, cx - tw // 2)), cy + r + 15), 0.36, T.MUTED)

        if out_notes:
            names = [midi_to_name(m) for m in out_notes]
            if len(names) > 3:
                names = names[:2] + [f"+{len(out_notes) - 2}"]
            label = " ".join(names)
            tw, th = T.text_size(label, 0.4)
            pw, ph = tw + 16, 20
            px = int(max(4, min(w - pw - 4, cx - pw // 2)))
            py = cy - r - 12 - ph
            T.glass(frame, (px, py, px + pw, py + ph), radius=ph // 2, alpha=0.78, border=T.SOFT_BLUE)
            T.text(frame, label, (px + 8, py + (ph + th) // 2), 0.4, T.SOFT_BLUE)

    @staticmethod
    def _draw_vibrating(frame, s: HarpString, color, thick, now: float) -> None:
        remain = (s.vibrate_until - now) / VIBRATE_SEC
        amp = s.vibrate_amp * remain
        phase = now * 60.0
        pts = []
        steps = 24
        for k in range(steps + 1):
            t = k / steps
            x = s.top[0] + (s.bottom[0] - s.top[0]) * t
            y = s.top[1] + (s.bottom[1] - s.top[1]) * t
            x += amp * math.sin(math.pi * t) * math.sin(phase)
            pts.append((int(x), int(y)))
        cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, color, thick, cv2.LINE_AA)


class _NoAnimation:
    is_sliding = False

    def update(self):
        return False

    def remaining(self):
        return 0.0


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def segments_intersect(p1, p2, q1, q2) -> bool:
    d1, d2 = _cross(q1, q2, p1), _cross(q1, q2, p2)
    d3, d4 = _cross(p1, p2, q1), _cross(p1, p2, q2)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and d1 != 0 and d2 != 0 and d3 != 0 and d4 != 0:
        return True

    def on_seg(a, b, c):
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    return (d1 == 0 and on_seg(q1, q2, p1)) or (d2 == 0 and on_seg(q1, q2, p2)) or \
           (d3 == 0 and on_seg(p1, p2, q1)) or (d4 == 0 and on_seg(p1, p2, q2))


def _point_segment_distance(p, a, b) -> float:
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


if __name__ == "__main__":
    from input.harp_input import HarpInput

    harp = Harp()
    print("HARP RANGE", harp.range_info())
    harp.add_listener(lambda ev: print(f"PLUCK {ev.note_name:3s} midi={ev.midi} "
                                       f"finger={ev.finger_id[1]} vel={ev.velocity:.2f}"))
    inp = HarpInput()
    cv2.namedWindow("harp test")
    cv2.setMouseCallback("harp test", harp.handle_mouse)
    t0 = time.perf_counter()
    while True:
        frame = np.zeros((720, 1280, 3), np.uint8)
        t = time.perf_counter() - t0
        harp.layout(1280, 720)
        x0, x1 = harp.strings[0].bottom[0], harp.strings[-1].bottom[0]
        x = int(x0 + (x1 - x0) * (0.5 + 0.5 * math.sin(t * 1.2)))
        y = (harp.strings[-1].top[1] + harp.strings[0].bottom[1]) // 2
        fake = {"detected": True, "hands": [{"handedness": "Right", "fingers": {
            "index": {"pixel": (x, y)},
            "pinky": {"pixel": (x + 40, y + 30)},        # 새끼손가락: 무시되어야 함
        }}]}
        inp.update(fake, harp, 1280)
        harp.draw(frame)
        inp.draw(frame, harp)
        cv2.circle(frame, (x, y), 8, (60, 60, 200), -1)
        cv2.circle(frame, (x + 40, y + 30), 6, (130, 130, 130), -1)
        cv2.imshow("harp test", frame)
        if cv2.waitKey(15) & 0xFF == 27:
            break
    cv2.destroyAllWindows()
