"""가상 피아노: 표준 88건반(A0 ~ C8) 전체 음역.

  - 하단 메인 영역에 가로로 꽉 차는 건반(한 화면에 흰 건반 VISIBLE_KEYS개) + 양쪽 둥근 [←][→] 옥타브 이동
  - 건반 위 오른쪽 88건반 미니맵: 현재 보이는 구간 표시, 클릭/드래그로 원하는 음역으로 바로 이동
  - 음이름 칩(하프 현과 같은 색) + 건반 아래 옥타브 색 띠 + C 건반 옥타브 경계선
  - 이동은 모두 PianoAnimation으로 부드럽게 미끄러지고, 움직이는 중 새 이동이 와도 끊기지 않는다
"""
import math
from numbers import Integral

import cv2

from humming.model import midi_to_name
from instruments.piano_animation import PianoAnimation
from ui import theme as T

WHITE_NOTES = [0, 2, 4, 5, 7, 9, 11]
BLACK_NOTES = {0: 1, 1: 3, 3: 6, 4: 8, 5: 10}

MIN_MIDI, MAX_MIDI = 21, 108     # A0 ~ C8 (표준 88건반)
START_MIDI = 60                  # 처음 화면 왼쪽 끝 건반 (C4)
VISIBLE_KEYS = 10                # 한 번에 보이는 흰 건반 수
OCTAVE_KEYS = 7                  # [←][→] 버튼 한 번 = 한 옥타브

PRESSED_COLOR = T.TEAL           # 손가락으로 누른 건반
HUMMING_COLOR = T.SOFT_BLUE      # 음 띠 재생 중인 건반 (화음이면 여러 개)
KEY_WHITE = (245, 245, 245)
KEY_BLACK = (28, 28, 28)
KEY_LINE = (80, 80, 80)

KEYS_TOP_RATIO = 0.52
ARROW_R = 24
ARROW_GAP = 14
SIDE_PAD = 16

OCTAVE_BAND_H = 6                # 흰 건반 맨 아래 옥타브 색 띠
CHIP_H = 20                      # 흰 건반 음이름 칩 높이
BLACK_CHIP_H = 17                # 검은 건반 음이름 칩 높이
MINIMAP_SEG = 5                  # 미니맵 흰 건반 1개 너비(px, 최대)
MINIMAP_H = 12


def _as_group(x):
    if x is None:
        return []
    if isinstance(x, Integral):
        return [int(x)]
    return [int(m) for m in x]


def in_range(midi) -> bool:
    return midi is not None and MIN_MIDI <= midi <= MAX_MIDI


class Piano:
    def __init__(self):
        self.x = 82
        self.y = 360
        self.width = 800
        self.height = 300

        self.octave = 4
        self.start_note = 0

        self.white_key_count = VISIBLE_KEYS
        self.white_key_width = self.width / VISIBLE_KEYS
        self.black_key_width = self.white_key_width * 0.6
        self.black_key_height = self.height * 0.6

        self.arrow_r = ARROW_R
        self.prev_center = (0, 0)
        self.next_center = (0, 0)
        self.prev_button = (0, 0, 0, 0)
        self.next_button = (0, 0, 0, 0)
        self.minimap_rect = (0, 0, 0, 0)
        self._mm_seg = MINIMAP_SEG
        self._mm_drag = False
        self.mouse = (-1, -1)

        self.highlighted_keys = {}
        self.humming_highlighted_key = None
        self.humming_highlighted_keys = set()

        self.animation = PianoAnimation()
        start_idx, _ = self.midi_to_white_index(START_MIDI)
        self.set_window_start(start_idx)

    # --------------------------------------------------
    # 흰 건반 번호 ↔ MIDI
    # --------------------------------------------------

    @staticmethod
    def midi_to_white_index(midi):
        """(절대 흰 건반 번호, 검은 건반 여부). 검은 건반은 왼쪽 흰 건반 번호."""
        octave = midi // 12 - 1
        pc = midi % 12
        left = max(i for i, p in enumerate(WHITE_NOTES) if p <= pc)
        return octave * 7 + left, pc not in WHITE_NOTES

    @staticmethod
    def white_index_to_midi(idx):
        octave, note = divmod(int(idx), 7)
        return 12 * (octave + 1) + WHITE_NOTES[note]

    @staticmethod
    def black_after_white(idx):
        """흰 건반 idx 바로 오른쪽 검은 건반 MIDI (없으면 None)"""
        octave, note = divmod(int(idx), 7)
        if note not in BLACK_NOTES:
            return None
        return 12 * (octave + 1) + BLACK_NOTES[note]

    def _white_bounds(self):
        lo, lo_black = self.midi_to_white_index(MIN_MIDI)
        hi, _ = self.midi_to_white_index(MAX_MIDI)
        if lo_black:
            lo += 1
        return lo, hi

    # --------------------------------------------------
    # 화면 배치
    # --------------------------------------------------

    @staticmethod
    def keys_top(h: int) -> int:
        return int(h * KEYS_TOP_RATIO)

    def layout(self, w: int, h: int) -> None:
        self.y = self.keys_top(h)
        bottom = h - T.STATUS_H - 14
        self.height = max(60, bottom - self.y)
        self.x = SIDE_PAD + 2 * ARROW_R + ARROW_GAP
        self.width = max(100, w - 2 * self.x)
        self.white_key_width = self.width / VISIBLE_KEYS
        self.black_key_width = self.white_key_width * 0.6
        self.black_key_height = self.height * 0.6
        cy = self.y + self.height // 2
        self.prev_center = (SIDE_PAD + ARROW_R, cy)
        self.next_center = (w - SIDE_PAD - ARROW_R, cy)
        r = ARROW_R
        self.prev_button = (self.prev_center[0] - r, cy - r, self.prev_center[0] + r, cy + r)
        self.next_button = (self.next_center[0] - r, cy - r, self.next_center[0] + r, cy + r)

        lo, hi = self._white_bounds()
        n = hi - lo + 1
        seg = max(3, min(MINIMAP_SEG, int(self.width * 0.45) // n))
        self._mm_seg = seg
        mm_w = seg * n
        self.minimap_rect = (self.x + self.width - mm_w, self.y - 16 - MINIMAP_H, mm_w, MINIMAP_H)

    # --------------------------------------------------
    # 창 위치 계산
    # --------------------------------------------------

    def _span(self, midi):
        idx, is_black = self.midi_to_white_index(midi)
        return idx, (idx + 1 if is_black else idx)

    def _limits(self):
        lo, hi = self._white_bounds()
        return lo, max(lo, hi - (VISIBLE_KEYS - 1))

    def window_start(self):
        return self.octave * 7 + self.start_note

    def _visual_start(self) -> float:
        """애니메이션 중 실제로 화면에 보이는 창 시작 위치(실수)."""
        return self.window_start() - self.animation.remaining()

    def _is_visible(self, midi, start=None):
        start = self.window_start() if start is None else start
        first, last = self._span(midi)
        return start <= first and last <= start + VISIBLE_KEYS - 1

    def _group_visible(self, group, start=None):
        return all(self._is_visible(m, start) for m in group)

    def set_window_start(self, idx):
        lo, hi = self._limits()
        idx = max(lo, min(hi, int(idx)))
        self.octave, self.start_note = divmod(idx, 7)

    def _slide_to(self, idx):
        """창을 idx로 옮기고 부드럽게 미끄러진다. 움직이는 중이어도 그 자리에서 이어서 간다."""
        lo, hi = self._limits()
        idx = max(lo, min(hi, int(idx)))
        steps = idx - self.window_start()
        if steps == 0:
            return 0
        self.octave, self.start_note = divmod(idx, 7)
        self.animation.start(steps)
        return steps

    def _white_midi(self, i):
        return self.white_index_to_midi(self.window_start() + i)

    def _black_midi(self, i):
        return self.black_after_white(self.window_start() + i)

    # --------------------------------------------------
    # 하이라이트
    # --------------------------------------------------

    def highlight_notes(self, pressed_notes):
        for midi in pressed_notes:
            self.highlighted_keys[midi] = 3

    def highlight_humming_note(self, midi):
        """재생 중인 음(정수) 또는 화음(음 목록). None/빈 목록이면 해제."""
        group = _as_group(midi)
        self.humming_highlighted_keys = set(group)
        self.humming_highlighted_key = group[0] if group else None

    def get_key_color(self, midi, default_color):
        if midi in self.highlighted_keys:
            return PRESSED_COLOR
        if midi in self.humming_highlighted_keys:
            return HUMMING_COLOR
        return default_color

    # --------------------------------------------------
    # 자동 슬라이드 (88건반 전체에서 동작)
    # --------------------------------------------------

    def _starts_showing(self, midis):
        lo, hi = self._limits()
        first = min(self._span(m)[0] for m in midis)
        last = max(self._span(m)[1] for m in midis)
        return [s for s in range(last - (VISIBLE_KEYS - 1), first + 1) if lo <= s <= hi]

    def follow_humming_note(self, midi, upcoming=()):
        cur = [m for m in _as_group(midi) if in_range(m)]
        if not cur or self.animation.is_sliding:
            return
        ups = [g for g in ([m for m in _as_group(u) if in_range(m)] for u in upcoming) if g]

        if self._group_visible(cur):
            if not ups or self._group_visible(ups[0]):
                return
            cands = self._starts_showing(cur + ups[0])
            if not cands:
                return
        else:
            cands = self._starts_showing(cur)
            if not cands:
                lo, hi = self._limits()
                cands = [max(lo, min(hi, self._span(min(cur))[0]))]

        start = self.window_start()

        def score(s):
            shown = 0
            for g in ups:
                if self._group_visible(g, s):
                    shown += 1
                else:
                    break
            return (shown, -abs(s - start))

        self._slide_to(max(cands, key=score))

    # --------------------------------------------------
    # 수동 이동
    # --------------------------------------------------

    def change_octave(self, direction):
        self._slide_to(self.window_start() + OCTAVE_KEYS * direction)

    def start_slide(self, direction):
        self._slide_to(self.window_start() + direction)

    def move_keyboard(self, direction):
        self.set_window_start(self.window_start() + direction)

    def jump_to_midi(self, midi):
        """midi가 화면 가운데 오도록 이동"""
        idx, _ = self.midi_to_white_index(max(MIN_MIDI, min(MAX_MIDI, int(midi))))
        self._slide_to(idx - VISIBLE_KEYS // 2)

    def jump_to_lowest(self):
        self._slide_to(self._limits()[0])

    def jump_to_highest(self):
        self._slide_to(self._limits()[1])

    def update_animation(self):
        self.animation.update()

    @staticmethod
    def _hit_circle(center, r, x, y):
        return (x - center[0]) ** 2 + (y - center[1]) ** 2 <= r * r

    def _minimap_hit(self, x, y):
        mx, my, mw, mh = self.minimap_rect
        return mw > 0 and mx - 4 <= x <= mx + mw + 4 and my - 6 <= y <= my + mh + 6

    def _minimap_seek(self, x):
        mx, my, mw, mh = self.minimap_rect
        lo, hi = self._white_bounds()
        k = lo + int((max(mx, min(mx + mw - 1, x)) - mx) / max(1, self._mm_seg))
        target = k - VISIBLE_KEYS // 2
        lo_lim, hi_lim = self._limits()
        target = max(lo_lim, min(hi_lim, target))
        if target != self.window_start():
            self._slide_to(target)

    def handle_mouse(self, event, x, y, flags, param):
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            if self._hit_circle(self.prev_center, ARROW_R, x, y):
                self.change_octave(-1)
            elif self._hit_circle(self.next_center, ARROW_R, x, y):
                self.change_octave(1)
            elif self._minimap_hit(x, y):
                self._mm_drag = True
                self._minimap_seek(x)
        elif event == cv2.EVENT_MOUSEMOVE:
            if self._mm_drag and (flags & cv2.EVENT_FLAG_LBUTTON):
                self._minimap_seek(x)
        elif event == cv2.EVENT_LBUTTONUP:
            self._mm_drag = False

    # --------------------------------------------------
    # 그리기
    # --------------------------------------------------

    @staticmethod
    def _paint_strong(frame, rects, alpha):
        if not rects:
            return
        overlay = frame.copy()
        for x1, x2, y1, y2, color in rects:
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
        for x1, x2, y1, y2, color in rects:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    @staticmethod
    def _draw_chip(frame, cx, y2, label, color, max_w, chip_h, scale, highlighted, lims):
        """음이름 칩 (음이름 색 바탕 + 대비 글자). 자리가 모자라면 그리지 않는다."""
        tw, th = T.text_size(label, scale)
        cw = int(min(max_w, tw + 12))
        if cw < tw + 4:
            return False
        x1 = int(cx - cw / 2)
        x2 = x1 + cw
        if x1 < lims[0] or x2 > lims[1]:
            return False
        y1 = int(y2 - chip_h)
        r = chip_h // 2
        T.rounded_rect(frame, (x1, y1), (x2, y2), r, color, -1)
        if highlighted:
            T.rounded_rect(frame, (x1, y1), (x2, y2), r, (250, 250, 250), 2)
        else:
            T.rounded_rect(frame, (x1, y1), (x2, y2), r, T.mix(color, (0, 0, 0), 0.4), 1)
        T.text(frame, label, (int(cx - tw / 2), y1 + (chip_h + th) // 2), scale, T.contrast_text(color))
        return True

    def _draw_minimap(self, frame):
        mx, my, mw, mh = self.minimap_rect
        if mw <= 0:
            return
        seg = self._mm_seg
        lo, hi = self._white_bounds()
        T.glass(frame, (mx - 5, my - 5, mx + mw + 5, my + mh + 5), radius=7, alpha=0.75)

        lit = {}
        for m in self.humming_highlighted_keys:
            if in_range(m):
                lit[self.midi_to_white_index(m)[0]] = HUMMING_COLOR
        for m in self.highlighted_keys:
            if in_range(m):
                lit[self.midi_to_white_index(m)[0]] = PRESSED_COLOR

        for k in range(lo, hi + 1):
            midi = self.white_index_to_midi(k)
            x1 = mx + (k - lo) * seg
            x2 = x1 + max(1, seg - 2) if seg > 3 else x1 + seg - 1
            col = lit.get(k, T.mix(T.octave_color(midi), T.CHARCOAL, 0.25))
            cv2.rectangle(frame, (x1, my), (x2, my + mh), col, -1)
            if midi % 12 == 0 and k != lo:
                cv2.line(frame, (x1 - 1, my - 2), (x1 - 1, my + mh + 2), T.MUTED, 1)

        vs = self._visual_start()
        wx1 = int(round(mx + (vs - lo) * seg)) - 2
        wx2 = int(round(mx + (vs - lo + VISIBLE_KEYS) * seg)) + 1
        T.rounded_rect(frame, (wx1, my - 3), (wx2, my + mh + 3), 3, T.SOFT_BLUE, 2 if self._mm_drag else 1)

        ends = (midi_to_name(MIN_MIDI), midi_to_name(MAX_MIDI))
        T.text(frame, ends[0], (mx, my - 8), 0.32, T.FAINT)
        tw, _ = T.text_size(ends[1], 0.32)
        T.text(frame, ends[1], (mx + mw - tw, my - 8), 0.32, T.FAINT)

    def draw(self, frame):
        h, w, _ = frame.shape
        self.animation.update()
        self.layout(w, h)

        kw = self.white_key_width
        offset = self.animation.get_offset(kw)
        i_min = int(math.floor(-offset / kw)) - 1
        i_max = int(math.ceil((self.width - offset) / kw)) + 1
        key_range = range(i_min, i_max)
        left_lim, right_lim = self.x, self.x + self.width
        lims = (left_lim, right_lim)
        y_top, y_bot = self.y, self.y + self.height
        y_black = int(self.y + self.black_key_height)

        T.glass(frame, (self.x - 8, self.y - 8, self.x + self.width + 8, self.y + self.height + 8),
                radius=12, alpha=0.35)

        def clip(x1, x2):
            x1, x2 = max(x1, left_lim), min(x2, right_lim)
            return (x1, x2) if x2 > x1 else None

        # ---- 흰 건반 ----
        whites = []
        white_overlay = frame.copy()
        strong = []
        for i in key_range:
            midi = self._white_midi(i)
            if not in_range(midi):
                continue
            x1 = int(self.x + i * kw + offset)
            x2 = int(self.x + (i + 1) * kw + offset)
            c = clip(x1, x2)
            if c is None:
                continue
            color = self.get_key_color(midi, KEY_WHITE)
            cv2.rectangle(white_overlay, (c[0], y_top), (c[1], y_bot), KEY_WHITE, -1)
            if color != KEY_WHITE:
                strong.append((c[0], c[1], y_top, y_bot, color))
            whites.append((i, x1, c, midi, color != KEY_WHITE))
        cv2.addWeighted(white_overlay, 0.42, frame, 0.58, 0, frame)
        self._paint_strong(frame, strong, 0.7)

        for i, x1, c, midi, lit in whites:
            cv2.rectangle(frame, (c[0], y_top), (c[1], y_bot), KEY_LINE, 1)

        # 옥타브 색 띠 + C 건반 옥타브 경계선
        for i, x1, c, midi, lit in whites:
            oc = T.octave_color(midi)
            if c[1] - 1 > c[0] + 1:
                cv2.rectangle(frame, (c[0] + 1, y_bot - OCTAVE_BAND_H), (c[1] - 1, y_bot - 1), oc, -1)
            if midi % 12 == 0 and left_lim <= x1 <= right_lim:
                cv2.line(frame, (x1, y_top + 2), (x1, y_bot - 1), oc, 2, T.LINE)

        # 음이름 칩 (하프 현과 같은 색)
        chip_bottom = y_bot - OCTAVE_BAND_H - 6
        for i, x1, c, midi, lit in whites:
            cx = self.x + (i + 0.5) * kw + offset
            self._draw_chip(frame, cx, chip_bottom, midi_to_name(midi), T.note_color(midi),
                            kw - 10, CHIP_H, 0.45, lit, lims)

        # ---- 검은 건반 ----
        blacks = []
        black_overlay = frame.copy()
        strong = []
        for i in key_range:
            midi = self._black_midi(i)
            if midi is None or not in_range(midi):
                continue
            center_x = self.x + (i + 1) * kw + offset
            c = clip(int(center_x - self.black_key_width / 2), int(center_x + self.black_key_width / 2))
            if c is None:
                continue
            color = self.get_key_color(midi, KEY_BLACK)
            cv2.rectangle(black_overlay, (c[0], y_top), (c[1], y_black), KEY_BLACK, -1)
            if color != KEY_BLACK:
                strong.append((c[0], c[1], y_top, y_black, color))
            blacks.append((center_x, midi, color != KEY_BLACK))
        cv2.addWeighted(black_overlay, 0.8, frame, 0.2, 0, frame)
        self._paint_strong(frame, strong, 0.8)

        for center_x, midi, lit in blacks:
            col = T.note_color(midi)
            drawn = self._draw_chip(frame, center_x, y_black - 6, midi_to_name(midi), col,
                                    self.black_key_width - 6, BLACK_CHIP_H, 0.34, lit, lims)
            if not drawn and left_lim + 5 <= center_x <= right_lim - 5:
                cv2.circle(frame, (int(center_x), y_black - 10), 4, col, -1, T.LINE)
                if lit:
                    cv2.circle(frame, (int(center_x), y_black - 10), 5, (250, 250, 250), 1, T.LINE)

        # ---- 둥근 [←] [→] ----
        lo, hi = self._limits()
        start = self.window_start()
        mx, my = self.mouse
        T.circle_button(frame, self.prev_center, ARROW_R, "chev_left",
                        hovered=self._hit_circle(self.prev_center, ARROW_R, mx, my), disabled=start <= lo)
        T.circle_button(frame, self.next_center, ARROW_R, "chev_right",
                        hovered=self._hit_circle(self.next_center, ARROW_R, mx, my), disabled=start >= hi)

        # ---- 88건반 미니맵 + 현재 범위 ----
        self._draw_minimap(frame)
        rng = f"{midi_to_name(self._white_midi(0))} - {midi_to_name(self._white_midi(VISIBLE_KEYS - 1))}"
        tw, _ = T.text_size(rng, 0.45)
        mmx, mmy, mmw, mmh = self.minimap_rect
        T.text(frame, rng, (mmx - 14 - tw, mmy + mmh), 0.45, T.MUTED)

        for midi in list(self.highlighted_keys.keys()):
            self.highlighted_keys[midi] -= 1
            if self.highlighted_keys[midi] <= 0:
                del self.highlighted_keys[midi]

        return frame

    # --------------------------------------------------
    # 손끝 좌표 → 건반
    # --------------------------------------------------

    def get_key_at(self, x, y):
        detection_top = self.y - 100
        if not (self.x <= x <= self.x + self.width and detection_top <= y <= self.y + self.height):
            return None
        for i in range(VISIBLE_KEYS):
            midi = self._black_midi(i)
            if midi is None or not in_range(midi):
                continue
            center_x = self.x + (i + 1) * self.white_key_width
            x1 = center_x - self.black_key_width / 2
            x2 = center_x + self.black_key_width / 2
            if x1 <= x <= x2 and detection_top <= y <= self.y + self.black_key_height:
                return midi
        index = min(int((x - self.x) / self.white_key_width), VISIBLE_KEYS - 1)
        midi = self._white_midi(index)
        return midi if in_range(midi) else None
