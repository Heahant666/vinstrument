"""허밍/편집 UI (와이어프레임 레이아웃).

화면 구성
  - 상단 고정 음 띠 바(다크 글래스): 왼쪽 = 음 띠, 오른쪽 = [전체삭제][되돌리기][가리기] | [≡ 메뉴]
    · 가리기 상태에서는 오른쪽 위에 [눈][≡]만 있는 얇은 바만 남는다
    · ≡ 클릭 → 반투명 드롭다운 (· Piano / · Harp / · Exit) → on_menu("piano"/"harp"/"exit")
  - 음표 생성 패널(둥근 글래스): main.py가 set_panel()로 버튼 목록·위치(좌/우)를 매 프레임 넘긴다
    (REC · 허밍 · 텍스트 [+ 하프: 위치전환 · 고정])
  - 하단 상태 한 줄: engine.message 가 바뀐 뒤 MESSAGE_SHOW_SEC 동안만 표시 (녹음 중엔 계속)

음 띠 편집 (호버 툴팁, 마우스가 벗어나면 바로 사라짐)
  - 음 박스 호버 → 바로 뒤 작은 '+' , 그 아래 휴지통, 바 아래로 음높이 후보 드롭다운
  - '+' 메뉴: [마이크] 허밍 삽입 · [T] 텍스트 삽입 · [건반] 연주 삽입
  - 연주 삽입: 연주를 PLAY_INSERT_IDLE_SEC 동안 멈추거나 ESC·편집·재생 시 자동 종료(청록 막대 사라짐)

띠 표시 규칙 (재생 타이밍 start_ms/duration_ms 는 그대로, 화면 표시만 다름)
  - 일반 음: 길이 비례, 최소 NOTE_MIN_W / 화음: 최소 CHORD_MIN_W, 구성음 이름을 세로로 쌓음
  - 쉼(rest): REST_W 고정
"""
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2

from .engine import HummingEngine, RECORDING, READY
from .model import midi_to_name
from ui import theme as T

Rect = Tuple[int, int, int, int]

NOTE_MIN_W = 48
CHORD_MIN_W = 56
REST_W = 20
BOX_GAP = 2
TRAIL_PAD = 30
BOX_H = 40
OPT_H = 30

HOVER_PAD = 10            # 현재 음 + 팝업 묶음 바깥 이만큼까지는 '팝업으로 이동 중'으로 본다
POPUP_PAD = 6
HOVER_SWITCH_SEC = 0.35   # 팝업 쪽으로 이동 중 다른 음으로 넘어가려면 이만큼 머물러야 함

PLAY_INSERT_IDLE_SEC = 2.5
PLAY_INSERT_WAIT_SEC = 20.0
MESSAGE_SHOW_SEC = 5.0

ICON_BOX = 32
ICON_GAP = 8
SMALL_BTN = 22

PANEL_BTN_R = 17
PANEL_STEP = 42
PANEL_GROUP_GAP = 14
PANEL_PAD_X = 12
PANEL_PAD_Y = 9
PANEL_H = 2 * PANEL_BTN_R + 2 * PANEL_PAD_Y

MENU_ITEMS = (
    ("piano", "Piano"),
    ("harp", "Harp"),
    ("game", "Game Mode"),
    ("exit", "Exit"),
)
MENU_W = 150
MENU_ITEM_H = 34

NOTE_FILL = (58, 58, 58)
NOTE_BORDER = (92, 92, 92)
REST_FILL = (30, 30, 30)
REST_BORDER = (70, 70, 70)
REST_MARK = (120, 120, 120)


def _grow(r: Rect, pad: int) -> Rect:
    return (r[0] - pad, r[1] - pad, r[2] + pad * 2, r[3] + pad * 2)


def _inside(r: Rect, x: int, y: int) -> bool:
    return T.inside(r, x, y)


def _is_rest(n) -> bool:
    return bool(getattr(n, "rest", False))


def _is_chord(n) -> bool:
    return bool(getattr(n, "is_chord", False))


def _note_midis(n) -> List[int]:
    ms = getattr(n, "chord_midis", None)
    return list(ms) if ms else [n.final_midi]


class HummingView:
    def __init__(
        self,
        engine: HummingEngine,
        on_add_pick: Optional[Callable[[int], None]] = None,
        on_text_input: Optional[Callable[[str], None]] = None,
        on_delete: Optional[Callable[[int], None]] = None,
        on_undo: Optional[Callable[[], None]] = None,
        on_hum_insert: Optional[Callable[[int], None]] = None,
        on_text_insert: Optional[Callable[[int, str], None]] = None,
        on_clear_all: Optional[Callable[[], None]] = None,
        on_menu: Optional[Callable[[str], None]] = None,
    ):
        self.engine = engine
        self.on_add_pick = on_add_pick
        self.on_text_input = on_text_input
        self.on_delete = on_delete
        self.on_undo = on_undo
        self.on_hum_insert = on_hum_insert
        self.on_text_insert = on_text_insert
        self.on_clear_all = on_clear_all
        self.on_menu = on_menu

        # 게임 결과 패널
        self.game_result = None
        self.game_accuracy = 0.0
        self.game_level = 1

        self.on_game_next = None
        self.on_game_retry = None
        self.on_game_exit = None

        self.game_button_rects = []

        self.current_instrument = "piano"

        # 상단 바
        self.visible = True
        self.bar_rect: Rect = (0, 0, 0, 0)
        self._compact_rect: Rect = (0, 0, 0, 0)
        self._divider_x = 0
        self._bar_bottom = T.BAR_BOTTOM
        self.clear_all_rect: Rect = (0, 0, 0, 0)
        self.undo_rect: Rect = (0, 0, 0, 0)
        self.eye_rect: Rect = (0, 0, 0, 0)
        self.menu_icon_rect: Rect = (0, 0, 0, 0)

        # ≡ 드롭다운
        self.menu_open = False
        self.menu_rect: Rect = (0, 0, 0, 0)
        self.menu_item_rects: List[Tuple[Rect, str]] = []

        # 음표 생성 패널 (main.py가 set_panel로 채움)
        self.panel_buttons: List[Dict] = []
        self.panel_side = "left"
        self.panel_y = 0
        self.panel_rect: Rect = (0, 0, 0, 0)
        self._panel_hits: List[Tuple[Rect, Dict]] = []

        # '+' 메뉴
        self.plus_menu_pos: Optional[int] = None
        self.menu_hum_rect: Rect = (0, 0, 0, 0)
        self.menu_text_rect: Rect = (0, 0, 0, 0)
        self.menu_play_rect: Rect = (0, 0, 0, 0)

        # 연주 삽입
        self.play_insert_pos: Optional[int] = None
        self.play_insert_last_idx: Optional[int] = None
        self.play_insert_last_time: float = 0.0
        self._play_insert_started: float = 0.0
        self._play_insert_activity: float = 0.0
        self._play_insert_count: int = 0
        self._reveal_insert = False

        # hover
        self.hover: Optional[int] = None
        self._hover_zone: Optional[Rect] = None
        self._popup_rects: List[Rect] = []
        self._switch_cand: Optional[int] = None
        self._switch_since: float = 0.0

        # 마우스
        self.mouse = (-1, -1)
        self._click: Optional[Tuple[int, int]] = None
        self._pending_click: Optional[Tuple[int, int]] = None
        self._dragging_strip = False
        self._drag_moved = False
        self._drag_last_x = 0

        # 띠 배치
        self._visible_indices: List[int] = []
        self._note_rects: List[Rect] = []
        self._layout: List[Tuple[int, int]] = []
        self._content_total = 0
        self._option_rects: List[Tuple[Rect, int, int]] = []
        self.add_after_rect: Rect = (0, 0, 0, 0)
        self.delete_rect: Rect = (0, 0, 0, 0)
        self.left_arrow_rect: Rect = (0, 0, 0, 0)
        self.right_arrow_rect: Rect = (0, 0, 0, 0)

        self.box_h = BOX_H
        self.strip_y = T.TOP_MARGIN + (T.TOP_BAR_H - BOX_H) // 2
        self.pixels_per_ms = 0.20
        self.min_box_w = NOTE_MIN_W
        self.scroll_offset = 0.0
        self.max_scroll = 0.0
        self._tl_x1 = 20
        self._tl_x2 = 600
        self._content_left = 20
        self._content_right = 600
        self._viewport_width = 1

        # 상태 줄
        self._msg_text = ""
        self._msg_time = 0.0

    # --------------------------------------------------
    # 외부 연결
    # --------------------------------------------------

    def attach(self, window_name: str) -> None:
        cv2.setMouseCallback(window_name, self._on_mouse)

    def set_panel(self, buttons: List[Dict], side: str, y: int) -> None:
        """음표 생성 패널 구성. buttons: [{id, kind, on_click, active, group, caption, caption_color, badge, accent}, ...]
        side: "left"/"right" (패널이 붙을 화면 쪽), y: 패널 위쪽 y"""
        self.panel_buttons = list(buttons)
        self.panel_side = side
        self.panel_y = int(y)

    def set_game_result(
        self,
        result=None,
        accuracy=0.0,
        level=1,
        on_next=None,
        on_retry=None,
        on_exit=None,
    ):
        """게임 결과 패널 상태 설정"""

        self.game_result = result
        self.game_accuracy = accuracy
        self.game_level = level

        self.on_game_next = on_next
        self.on_game_retry = on_retry
        self.on_game_exit = on_exit

    # --------------------------------------------------
    # 마우스
    # --------------------------------------------------

    def _on_mouse(self, event, x, y, flags, param):
        self.mouse = (x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            self._pending_click = (x, y)
            self._click = None
            self._drag_moved = False

            in_strip = (
                self.visible
                and self.strip_y - 8 <= y <= self.strip_y + BOX_H + 8
                and self._tl_x1 <= x <= self._tl_x2
            )
            in_button = any(
                _inside(r, x, y) for r in (
                    self.left_arrow_rect, self.right_arrow_rect, self.add_after_rect,
                    self.delete_rect, self.menu_hum_rect, self.menu_text_rect, self.menu_play_rect,
                )
            )
            self._dragging_strip = in_strip and not in_button and not self.menu_open
            self._drag_last_x = x

        elif event == cv2.EVENT_MOUSEMOVE:
            if self._dragging_strip and flags & cv2.EVENT_FLAG_LBUTTON:
                dx = x - self._drag_last_x
                if dx:
                    self.scroll_offset = max(0.0, min(self.scroll_offset - dx, self.max_scroll))
                    if abs(x - (self._pending_click[0] if self._pending_click else x)) > 8:
                        self._drag_moved = True
                        self._pending_click = None
                self._drag_last_x = x

        elif event == cv2.EVENT_LBUTTONUP:
            if not (self._dragging_strip and self._drag_moved):
                self._click = self._pending_click
            self._pending_click = None
            self._dragging_strip = False

    # --------------------------------------------------
    # 전체 그리기
    # --------------------------------------------------

    def draw(self, frame, **_ignored):
        h, w = frame.shape[:2]

        self.engine.update()
        self._layout_bar(w)
        self._handle_click()
        self._update_play_insert()
        self._layout_bar(w)

        self._draw_bar(frame)
        if self.visible:
            self._draw_notes(frame)
            self._draw_play_insert(frame)
        else:
            self._clear_timeline_state()
        self._draw_bar_icons(frame)
        if self.visible:
            self._draw_hover_tools(frame)
            self._draw_plus_menu(frame, w)
        self._draw_panel(frame)
        self._draw_menu(frame)
        self._draw_status(frame, w, h)

        # 게임 결과 패널은 모든 UI 위에 표시
        self._draw_game_result(frame)

        self._hover_zone = self._build_hover_zone() if self.visible else None
        return frame

    def _clear_timeline_state(self):
        self.hover = None
        self._hover_zone = None
        self._popup_rects = []
        self._option_rects = []
        self._visible_indices, self._note_rects = [], []
        self.add_after_rect = self.delete_rect = (0, 0, 0, 0)
        self.left_arrow_rect = self.right_arrow_rect = (0, 0, 0, 0)
        self.close_plus_menu()

    # --------------------------------------------------
    # 상단 바
    # --------------------------------------------------

    def _layout_bar(self, w):
        x1, y1 = T.SIDE_MARGIN, T.TOP_MARGIN
        x2 = w - T.SIDE_MARGIN
        menu_x = x2 - 12 - ICON_BOX
        self._divider_x = menu_x - 10
        eye_x = self._divider_x - 10 - ICON_BOX
        undo_x = eye_x - ICON_GAP - ICON_BOX
        trash_x = undo_x - ICON_GAP - ICON_BOX

        if self.visible:
            iy = y1 + (T.TOP_BAR_H - ICON_BOX) // 2
            self.bar_rect = (x1, y1, x2 - x1, T.TOP_BAR_H)
            self.menu_icon_rect = (menu_x, iy, ICON_BOX, ICON_BOX)
            self.eye_rect = (eye_x, iy, ICON_BOX, ICON_BOX)
            self.undo_rect = (undo_x, iy, ICON_BOX, ICON_BOX)
            self.clear_all_rect = (trash_x, iy, ICON_BOX, ICON_BOX)
            self._tl_x1 = x1 + 14
            self._tl_x2 = trash_x - 16
            self.strip_y = y1 + (T.TOP_BAR_H - BOX_H) // 2
            self._bar_bottom = y1 + T.TOP_BAR_H
        else:
            iy = y1 + 6
            self._compact_rect = (eye_x - 12, y1, x2 - (eye_x - 12), ICON_BOX + 12)
            self.menu_icon_rect = (menu_x, iy, ICON_BOX, ICON_BOX)
            self.eye_rect = (eye_x, iy, ICON_BOX, ICON_BOX)
            self.undo_rect = self.clear_all_rect = (0, 0, 0, 0)
            self._bar_bottom = y1 + ICON_BOX + 12

    def _draw_bar(self, frame):
        if self.visible:
            x, y, bw, bh = self.bar_rect
            T.glass(frame, (x, y, x + bw, y + bh), radius=14)
            cv2.line(frame, (self._divider_x, y + 18), (self._divider_x, y + bh - 18), T.PANEL_BORDER, 1, T.LINE)
        else:
            x, y, bw, bh = self._compact_rect
            T.glass(frame, (x, y, x + bw, y + bh), radius=14)
            cv2.line(frame, (self._divider_x, y + 9), (self._divider_x, y + bh - 9), T.PANEL_BORDER, 1, T.LINE)

    def _draw_bar_icons(self, frame):
        mx, my = self.mouse
        if self.visible:
            has_notes = bool(self.engine.notes)
            T.square_button(frame, self.clear_all_rect, "trash",
                            hovered=_inside(self.clear_all_rect, mx, my), disabled=not has_notes)
            T.square_button(frame, self.undo_rect, "undo", hovered=_inside(self.undo_rect, mx, my))
        T.square_button(frame, self.eye_rect, "eye", hovered=_inside(self.eye_rect, mx, my),
                        slash=not self.visible)
        T.square_button(frame, self.menu_icon_rect, "menu", hovered=_inside(self.menu_icon_rect, mx, my),
                        active=self.menu_open)

    # --------------------------------------------------
    # 음표 너비 / 배치
    # --------------------------------------------------

    def _calc_note_width(self, note) -> int:
        if _is_rest(note):
            return REST_W
        scaled = int(round(note.duration_ms * self.pixels_per_ms))
        if _is_chord(note):
            return max(CHORD_MIN_W, scaled)
        return max(self.min_box_w, scaled)

    def _compute_layout(self, notes) -> Tuple[List[Tuple[int, int]], int]:
        layout: List[Tuple[int, int]] = []
        x = 0
        for n in notes:
            bw = self._calc_note_width(n)
            layout.append((x, bw))
            x += bw + BOX_GAP
        return layout, (x - BOX_GAP if layout else 0)

    # --------------------------------------------------
    # 음 띠
    # --------------------------------------------------

    def _draw_notes(self, frame):
        notes = self.engine.notes
        playing = self.engine.playing_index()

        self._note_rects, self._option_rects, self._visible_indices = [], [], []
        self.add_after_rect = self.delete_rect = (0, 0, 0, 0)
        self.left_arrow_rect = self.right_arrow_rect = (0, 0, 0, 0)
        self._layout, self._content_total = self._compute_layout(notes)

        left, right = self._tl_x1, self._tl_x2

        if not notes:
            self.scroll_offset = self.max_scroll = 0.0
            self.hover = None
            self._content_left, self._content_right = left, right
            T.rounded_rect(frame, (left, self.strip_y), (right, self.strip_y + BOX_H), 8, (70, 70, 70), 1)
            T.text(frame, T.fit_text("Notes appear here  -  REC / Hum / Text", right - left - 24, 0.45),
                   (left + 14, self.strip_y + 25), 0.45, T.FAINT)
            return

        arrow_w, arrow_gap = 24, 4
        content_width = self._content_total + TRAIL_PAD
        scrollable = content_width > (right - left)
        if scrollable:
            self._content_left = left + arrow_w + arrow_gap
            self._content_right = right - arrow_w - arrow_gap
        else:
            self._content_left, self._content_right = left, right

        self._viewport_width = max(1, self._content_right - self._content_left)
        self.max_scroll = max(0.0, content_width - self._viewport_width)
        self.scroll_offset = max(0.0, min(self.scroll_offset, self.max_scroll))

        # 연주 삽입 위치가 화면 밖이면 보이게
        if self._reveal_insert and self.play_insert_pos is not None:
            self._reveal_insert = False
            px = self._insert_x()
            if px - self.scroll_offset > self._viewport_width - 60:
                self.scroll_offset = px - self._viewport_width + 60
            elif px - self.scroll_offset < 0:
                self.scroll_offset = px - 60
            self.scroll_offset = max(0.0, min(self.scroll_offset, self.max_scroll))

        # 재생 위치 따라가기
        if playing is not None and 0 <= playing < len(self._layout):
            lx, lw = self._layout[playing]
            target = max(0.0, min(lx + lw / 2 - self._viewport_width * 0.55, self.max_scroll))
            self.scroll_offset += (target - self.scroll_offset) * 0.18
            if abs(target - self.scroll_offset) < 0.5:
                self.scroll_offset = target

        strip_zone = (left, self.strip_y - 8, right - left, BOX_H + 16)
        show_nav = scrollable and (_inside(strip_zone, *self.mouse) or self._dragging_strip)

        editable = self.engine.state == READY and not self.menu_open
        over_idx = None
        for idx, (lx, bw) in enumerate(self._layout):
            x1 = int(round(self._content_left + lx - self.scroll_offset))
            vx1, vx2 = max(self._content_left, x1), min(self._content_right, x1 + bw)
            if vx2 <= vx1:
                continue
            r = (vx1, self.strip_y, vx2 - vx1, BOX_H)
            self._visible_indices.append(idx)
            self._note_rects.append(r)
            if editable and _inside(r, *self.mouse):
                over_idx = idx

        self.hover = self._update_hover(over_idx) if editable else None

        for idx, r in zip(self._visible_indices, self._note_rects):
            n = notes[idx]
            rest, chord = _is_rest(n), _is_chord(n)
            hovered = idx == self.hover

            if rest:
                fill, border = (T.TEAL_DARK if idx == playing else REST_FILL), REST_BORDER
            elif idx == playing:
                fill, border = T.TEAL_DARK, T.TEAL
            elif n.selected is not None:
                fill, border = T.SOFT_BLUE_DARK, T.SOFT_BLUE
            else:
                fill = NOTE_FILL
                border = T.LAVENDER if chord else (T.AMBER if n.uncertain else NOTE_BORDER)
            if hovered and idx != playing:
                border = T.SOFT_BLUE

            x1, y1, x2, y2 = r[0], r[1], r[0] + r[2] - 1, r[1] + r[3] - 1
            T.rounded_rect(frame, (x1, y1), (x2, y2), 6, fill, -1)
            T.rounded_rect(frame, (x1, y1), (x2, y2), 6, border, 2 if (hovered or chord) else 1)

            if rest:
                if r[2] >= 10:
                    cx, cy = r[0] + r[2] // 2, r[1] + r[3] // 2
                    cv2.rectangle(frame, (cx - 4, cy - 2), (cx + 4, cy + 2), REST_MARK, -1)
            elif chord:
                if r[2] >= 30:
                    self._draw_chord_label(frame, n, r)
            elif r[2] >= 34:
                T.text_center(frame, n.name, r, 0.48 if r[2] >= 40 else 0.4, T.TEXT)

        if show_nav:
            if self.scroll_offset > 0:
                self.left_arrow_rect = (left, self.strip_y, arrow_w, BOX_H)
                self._draw_nav_arrow(frame, self.left_arrow_rect, "chev_left")
            if self.scroll_offset < self.max_scroll:
                self.right_arrow_rect = (right - arrow_w, self.strip_y, arrow_w, BOX_H)
                self._draw_nav_arrow(frame, self.right_arrow_rect, "chev_right")

    def _draw_nav_arrow(self, frame, r: Rect, kind: str):
        hovered = _inside(r, *self.mouse)
        T.glass(frame, (r[0], r[1], r[0] + r[2], r[1] + r[3]), radius=6,
                alpha=0.85 if hovered else 0.6, border=T.SOFT_BLUE if hovered else None)
        T.draw_icon(frame, kind, (r[0] + r[2] // 2, r[1] + r[3] // 2), 7, T.TEXT if hovered else T.MUTED)

    def _draw_chord_label(self, frame, n, r: Rect):
        ms = sorted(_note_midis(n), reverse=True)
        names = [midi_to_name(m) for m in ms]
        if len(names) > 3:
            names = names[:2] + [f"+{len(ms) - 2}"]
        scale, line_h = 0.33, 12
        y0 = r[1] + (r[3] - line_h * len(names)) // 2 + 10
        for k, s in enumerate(names):
            tw, _ = T.text_size(s, scale)
            T.text(frame, s, (r[0] + (r[2] - tw) // 2, y0 + k * line_h), scale, T.TEXT)

    # --------------------------------------------------
    # 호버 툴팁: '+' · 휴지통 · 음높이 후보
    # --------------------------------------------------

    def _vis_pos(self, idx: int) -> int:
        return self._visible_indices.index(idx)

    def _calc_after_rect(self, i: int) -> Rect:
        if i not in self._visible_indices:
            return (0, 0, 0, 0)
        r = self._note_rects[self._vis_pos(i)]
        return (r[0] + r[2] + 2, r[1], SMALL_BTN, SMALL_BTN)

    def _draw_small_button(self, frame, rect: Rect, kind: str):
        x, y, bw, bh = rect
        hovered = _inside(rect, *self.mouse)
        T.rounded_rect(frame, (x, y), (x + bw - 1, y + bh - 1), 5, T.HOVER_FILL if hovered else (54, 54, 54), -1)
        T.rounded_rect(frame, (x, y), (x + bw - 1, y + bh - 1), 5, T.SOFT_BLUE if hovered else T.PANEL_BORDER, 1)
        T.draw_icon(frame, kind, (x + bw // 2, y + bh // 2), 6, T.TEXT)

    def _draw_hover_tools(self, frame):
        self.add_after_rect = self.delete_rect = (0, 0, 0, 0)
        self._option_rects = []
        if self.hover is None or self.hover not in self._visible_indices:
            return
        cand = self._calc_after_rect(self.hover)
        if cand[2] > 0 and cand[0] + cand[2] <= self._tl_x2 + 12:
            self.add_after_rect = cand
            self._draw_small_button(frame, cand, "plus")
            self.delete_rect = (cand[0], cand[1] + cand[3] + 3, SMALL_BTN, SMALL_BTN)
            self._draw_small_button(frame, self.delete_rect, "trash")
        self._draw_options(frame, self.hover)

    def _option_rects_for(self, i: int) -> List[Tuple[Rect, int, int]]:
        if i not in self._visible_indices:
            return []
        r = self._note_rects[self._vis_pos(i)]
        opts = sorted(self.engine.options(i), reverse=True)
        y0 = self._bar_bottom + 10
        wbox = max(r[2] + 14, 64)
        return [((r[0], y0 + k * (OPT_H + 4), wbox, OPT_H), i, m) for k, m in enumerate(opts)]

    def _draw_options(self, frame, i: int):
        self._option_rects = self._option_rects_for(i)
        if not self._option_rects:
            return
        n = self.engine.notes[i]
        first, last = self._option_rects[0][0], self._option_rects[-1][0]
        T.glass(frame, (first[0] - 5, first[1] - 5, first[0] + first[2] + 5, last[1] + last[3] + 5),
                radius=10, alpha=0.82)
        for rr, _, midi in self._option_rects:
            chosen = midi == n.final_midi
            hovered = _inside(rr, *self.mouse)
            x1, y1, x2, y2 = rr[0], rr[1], rr[0] + rr[2] - 1, rr[1] + rr[3] - 1
            T.rounded_rect(frame, (x1, y1), (x2, y2), 6,
                           T.SOFT_BLUE_DARK if chosen else (T.HOVER_FILL if hovered else (50, 50, 50)), -1)
            T.rounded_rect(frame, (x1, y1), (x2, y2), 6, T.SOFT_BLUE if hovered else T.PANEL_BORDER, 1)
            T.text_center(frame, midi_to_name(midi) + ("*" if midi == n.midi else ""), rr, 0.45, T.TEXT)

    # --------------------------------------------------
    # 미리듣기
    # --------------------------------------------------

    def _preview_note(self, note) -> None:
        midis = _note_midis(note)
        player = getattr(self.engine, "player", None)
        if len(midis) > 1 and player is not None and hasattr(player, "play_chord"):
            player.play_chord(midis, note.duration_ms)
        else:
            self.engine.play_note(midis[0], note.duration_ms)

    # --------------------------------------------------
    # 음표 생성 패널
    # --------------------------------------------------

    def _draw_panel(self, frame):
        self._panel_hits = []
        self.panel_rect = (0, 0, 0, 0)
        btns = list(self.panel_buttons)
        if not btns:
            return
        h, w = frame.shape[:2]
        if self.panel_side == "right":
            btns = btns[::-1]

        R = PANEL_BTN_R
        offsets, gaps = [], []
        cx, prev_group = 0, None
        for b in btns:
            g = b.get("group", 0)
            if offsets:
                if g != prev_group:
                    cx += PANEL_GROUP_GAP
                    gaps.append(cx - PANEL_GROUP_GAP // 2 + (PANEL_STEP - 2 * R) // 2 + 2 * R - PANEL_STEP // 2)
                cx += PANEL_STEP
            offsets.append(cx)
            prev_group = g
        width = offsets[-1] + 2 * R + 2 * PANEL_PAD_X
        x1 = 16 if self.panel_side == "left" else w - 16 - width
        y1 = self.panel_y
        self.panel_rect = (x1, y1, width, PANEL_H)
        T.glass(frame, (x1, y1, x1 + width, y1 + PANEL_H), radius=PANEL_H // 2)

        centers = []
        for b, off in zip(btns, offsets):
            centers.append((b, (x1 + PANEL_PAD_X + R + off, y1 + PANEL_H // 2)))

        # 그룹 구분선
        for (b0, c0), (b1, c1) in zip(centers, centers[1:]):
            if b0.get("group", 0) != b1.get("group", 0):
                gx = (c0[0] + c1[0]) // 2
                cv2.line(frame, (gx, y1 + 12), (gx, y1 + PANEL_H - 12), T.PANEL_BORDER, 1, T.LINE)

        for b, c in centers:
            rect = (c[0] - R, c[1] - R, 2 * R, 2 * R)
            hovered = _inside(rect, *self.mouse)
            kind = b.get("kind", "")
            if kind == "rec":
                T.rec_button(frame, c, R, hovered=hovered, recording=bool(b.get("active")))
            else:
                T.circle_button(frame, c, R, kind, hovered=hovered, active=bool(b.get("active")),
                                accent=b.get("accent", T.SOFT_BLUE), badge=b.get("badge"),
                                filled_icon=bool(b.get("filled")))
            self._panel_hits.append((rect, b))

            cap = b.get("caption")
            if cap:
                tw, _ = T.text_size(cap, 0.42)
                tx = max(8, min(w - tw - 8, c[0] - R))
                T.text(frame, cap, (tx, y1 - 7), 0.42, b.get("caption_color", T.MUTED))

    # --------------------------------------------------
    # ≡ 드롭다운 메뉴
    # --------------------------------------------------

    def _draw_menu(self, frame):
        self.menu_item_rects = []
        self.menu_rect = (0, 0, 0, 0)
        if not self.menu_open:
            return
        mx, my, mw, mh = self.menu_icon_rect
        x2 = mx + mw
        x1 = x2 - MENU_W
        y1 = self._bar_bottom + 6
        hgt = MENU_ITEM_H * len(MENU_ITEMS) + 12
        self.menu_rect = (x1, y1, MENU_W, hgt)
        T.glass(frame, (x1, y1, x2, y1 + hgt), radius=12, alpha=0.82)
        for i, (key, label) in enumerate(MENU_ITEMS):
            r = (x1 + 6, y1 + 6 + i * MENU_ITEM_H, MENU_W - 12, MENU_ITEM_H)
            hovered = _inside(r, *self.mouse)
            if hovered:
                T.rounded_rect(frame, (r[0], r[1] + 2), (r[0] + r[2] - 1, r[1] + r[3] - 3), 6, T.HOVER_FILL, -1)
            if key == "exit":
                cv2.line(frame, (r[0] + 8, r[1]), (r[0] + r[2] - 8, r[1]), T.PANEL_BORDER, 1, T.LINE)
            current = key == self.current_instrument
            dot = T.SOFT_BLUE if current else (T.DEEP_RED if key == "exit" else T.MUTED)
            cy = r[1] + r[3] // 2
            cv2.circle(frame, (r[0] + 14, cy), 4 if current else 3, dot, -1 if current else 1, T.LINE)
            T.text(frame, label, (r[0] + 28, cy + 5), 0.5, T.TEXT if (hovered or current) else T.MUTED)
            self.menu_item_rects.append((r, key))

    # --------------------------------------------------
    # 하단 상태 줄
    # --------------------------------------------------

    def _draw_status(self, frame, w, h):
        msg = self.engine.message or ""
        now = time.perf_counter()
        if msg != self._msg_text:
            self._msg_text, self._msg_time = msg, now
        if not msg:
            return
        if now - self._msg_time > MESSAGE_SHOW_SEC and self.engine.state != RECORDING:
            return
        y1 = h - T.STATUS_H - 4
        T.glass(frame, (T.SIDE_MARGIN, y1, w - T.SIDE_MARGIN, h - 4), radius=8, alpha=0.6, border=None)
        T.text(frame, T.fit_text(msg, w - 2 * T.SIDE_MARGIN - 24, 0.45),
               (T.SIDE_MARGIN + 12, h - 11), 0.45, T.MUTED)
        
    # --------------------------------------------------
    # 게임 결과 표시
    # --------------------------------------------------

    def _draw_game_result(self, frame):
        self.game_button_rects = []

        if self.game_result is None:
            return

        h, w = frame.shape[:2]

        # 화면 전체 어둡게 처리
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        # 중앙 패널
        pw, ph = 460, 260
        x1 = (w - pw) // 2
        y1 = (h - ph) // 2
        x2, y2 = x1 + pw, y1 + ph

        T.glass(frame, (x1, y1, x2, y2), radius=22, alpha=0.96)

        if self.game_result == "success":
            title = f"LEVEL {self.game_level} CLEAR!"
            color = T.TEAL
            buttons = [
                ("QUIT", "exit"),
                ("NEXT LEVEL", "next"),
            ]

        elif self.game_result == "fail":
            title = "FAILED!"
            color = T.DEEP_RED_BRIGHT
            buttons = [
                ("QUIT", "exit"),
                ("RETRY", "retry"),
            ]

        else:
            title = "ALL LEVELS CLEARED!"
            color = T.TEAL
            buttons = [
                ("QUIT", "exit"),
            ]

        T.text_center(
            frame, title,
            (x1 + 20, y1 + 35, pw - 40, 55),
            0.9, color
        )

        accuracy_text = f"Accuracy: {self.game_accuracy:.1f}%"

        T.text_center(
            frame, accuracy_text,
            (x1 + 20, y1 + 105, pw - 40, 35),
            0.55, T.TEXT
        )

        # 버튼 배치
        bw, bh = 160, 48
        gap = 20
        total = len(buttons) * bw + (len(buttons) - 1) * gap
        bx = (w - total) // 2
        by = y1 + 180

        for i, (label, action) in enumerate(buttons):
            rect = (bx + i * (bw + gap), by, bw, bh)
            hovered = _inside(rect, *self.mouse)

            fill = T.SOFT_BLUE_DARK if action != "exit" else (55, 55, 55)

            T.rounded_rect(
                frame,
                (rect[0], rect[1]),
                (rect[0] + bw - 1, rect[1] + bh - 1),
                10,
                fill,
                -1
            )

            T.rounded_rect(
                frame,
                (rect[0], rect[1]),
                (rect[0] + bw - 1, rect[1] + bh - 1),
                10,
                T.SOFT_BLUE if hovered else T.PANEL_BORDER,
                1
            )

            T.text_center(frame, label, rect, 0.5, T.TEXT)

            self.game_button_rects.append((rect, action))

    # --------------------------------------------------
    # 클릭 처리
    # --------------------------------------------------

    def _handle_click(self):
        if self._click is None:
            return
        x, y = self._click
        self._click = None

        # 게임 결과 패널이 표시 중이면 다른 UI 클릭 차단
        if self.game_result is not None:
            for rect, action in self.game_button_rects:
                if _inside(rect, x, y):
                    if action == "next" and callable(self.on_game_next):
                        self.on_game_next()
                    elif action == "retry" and callable(self.on_game_retry):
                        self.on_game_retry()
                    elif action == "exit" and callable(self.on_game_exit):
                        self.on_game_exit()
                    return

            return

        # 1) ≡ 드롭다운
        if self.menu_open:
            for r, key in self.menu_item_rects:
                if _inside(r, x, y):
                    self.menu_open = False
                    if callable(self.on_menu):
                        self.on_menu(key)
                    return
            self.menu_open = False
            return                                   # 메뉴 밖 클릭은 닫기만
        if _inside(self.menu_icon_rect, x, y):
            self.menu_open = True
            self.close_plus_menu()
            self._reset_hover()
            return

        # 2) '+' 메뉴
        if self.plus_menu_pos is not None:
            pos = self.plus_menu_pos
            if _inside(self.menu_hum_rect, x, y):
                self.close_plus_menu()
                if callable(self.on_hum_insert):
                    self.stop_play_insert(silent=True)
                    self.on_hum_insert(pos)
                return
            if _inside(self.menu_text_rect, x, y):
                self.close_plus_menu()
                self.stop_play_insert(silent=True)
                text = self.prompt_text_dialog()
                if text and text.strip() and callable(self.on_text_insert):
                    self.on_text_insert(pos, text.strip())
                return
            if _inside(self.menu_play_rect, x, y):
                self.close_plus_menu()
                if self.play_insert_pos == pos:
                    self.stop_play_insert()
                else:
                    self.start_play_insert(pos)
                return
            if not _inside(self.add_after_rect, x, y):
                self.close_plus_menu()

        # 3) 음 띠 가리기/보이기
        if _inside(self.eye_rect, x, y):
            self.visible = not self.visible
            self.close_plus_menu()
            if not self.visible:
                self.stop_play_insert(silent=True)
                self._reset_hover()
            return

        # 4) 음표 생성 패널 (항상 동작)
        for rect, b in self._panel_hits:
            if _inside(rect, x, y):
                cb = b.get("on_click")
                if callable(cb):
                    cb()
                return

        if not self.visible or self.engine.state != READY:
            return

        # 5) 바 아이콘
        if _inside(self.clear_all_rect, x, y):
            self.clear_all()
            return
        if _inside(self.undo_rect, x, y):
            if callable(self.on_undo):
                self.stop_play_insert(silent=True)
                self.on_undo()
                self._reset_hover()
            return

        # 6) 음 띠 편집
        if _inside(self.delete_rect, x, y):
            if self.hover is not None and callable(self.on_delete):
                idx = self.hover
                self._reset_hover()
                self.stop_play_insert(silent=True)
                self.on_delete(idx)
            return
        if _inside(self.left_arrow_rect, x, y):
            self.scroll_offset = max(0.0, self.scroll_offset - self._viewport_width * 0.8)
            self._reset_hover()
            return
        if _inside(self.right_arrow_rect, x, y):
            self.scroll_offset = min(self.max_scroll, self.scroll_offset + self._viewport_width * 0.8)
            self._reset_hover()
            return
        if self.hover is not None and _inside(self.add_after_rect, x, y):
            pos = self.hover + 1
            if self.plus_menu_pos == pos:
                self.close_plus_menu()
            else:
                self.open_plus_menu(pos)
            return
        for rr, idx, midi in self._option_rects:
            if _inside(rr, x, y):
                self.engine.select(idx, midi)
                return
        for idx, r in zip(self._visible_indices, self._note_rects):
            if _inside(r, x, y):
                note = self.engine.notes[idx]
                if not _is_rest(note):
                    self._preview_note(note)
                return

    # --------------------------------------------------
    # 패널 동작 (main.py에서 on_click으로 연결)
    # --------------------------------------------------

    def toggle_hum(self) -> None:
        """허밍 녹음 시작/종료"""
        self.stop_play_insert(silent=True)
        self.close_plus_menu()
        self.engine.toggle_record()

    def open_text_input(self) -> None:
        """텍스트 음계 입력"""
        self.stop_play_insert(silent=True)
        self.close_plus_menu()
        text = self.prompt_text_dialog()
        if text and text.strip():
            if callable(self.on_text_input):
                self.on_text_input(text.strip())
            elif hasattr(self.engine, "set_notes_from_text"):
                self.engine.set_notes_from_text(text.strip(), auto_play=True)

    @staticmethod
    def prompt_text_dialog() -> Optional[str]:
        import tkinter as tk
        from tkinter import simpledialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            value = simpledialog.askstring(
                "텍스트 음계 입력",
                "음계를 입력하세요 (예: 도,레,미 / 4도,도4 / C4,D4,E4)\n옥타브 생략 시 기본 4옥타브로 생성됩니다:",
                parent=root,
            )
        finally:
            root.destroy()
        return value

    # --------------------------------------------------
    # 전체 삭제
    # --------------------------------------------------

    def clear_all(self) -> None:
        if not self.engine.notes:
            return
        self.close_plus_menu()
        self.stop_play_insert(silent=True)
        self._reset_hover()
        self._option_rects = []
        self.add_after_rect = self.delete_rect = (0, 0, 0, 0)
        self.scroll_offset = 0.0
        if callable(self.on_clear_all):
            self.on_clear_all()
        else:
            self.engine.stop()
            self.engine.notes.clear()

    def _reset_hover(self) -> None:
        self.hover = None
        self._hover_zone = None
        self._popup_rects = []
        self._switch_cand = None

    # --------------------------------------------------
    # 연주 삽입
    # --------------------------------------------------

    def start_play_insert(self, pos: int) -> None:
        now = time.perf_counter()
        self.play_insert_pos = max(0, min(pos, len(self.engine.notes)))
        self.play_insert_last_idx = None
        self.play_insert_last_time = 0.0
        self._play_insert_started = now
        self._play_insert_activity = now
        self._play_insert_count = 0
        self._reveal_insert = True
        self._reset_hover()
        self.engine.message = f"Play to insert at #{self.play_insert_pos + 1}  (ESC: stop)"

    def on_play_inserted(self, idx: int, chord_merge: bool = False) -> None:
        now = time.perf_counter()
        self.play_insert_pos = idx + 1
        self.play_insert_last_idx = idx
        if not chord_merge:
            self.play_insert_last_time = now
            self._play_insert_count += 1
        self._play_insert_activity = now
        self._reveal_insert = True

    def stop_play_insert(self, silent: bool = False) -> None:
        if self.play_insert_pos is None:
            return
        count = self._play_insert_count
        self.play_insert_pos = None
        self.play_insert_last_idx = None
        self.play_insert_last_time = 0.0
        self._play_insert_count = 0
        self._reveal_insert = False
        if not silent:
            self.engine.message = f"Play insert done ({count} added)" if count else "Play insert off"

    def _update_play_insert(self) -> None:
        if self.play_insert_pos is None:
            return
        if self.engine.state != READY or not self.visible or self.engine.is_playing():
            self.stop_play_insert(silent=True)
            return
        now = time.perf_counter()
        if self._play_insert_count > 0:
            if now - self._play_insert_activity > PLAY_INSERT_IDLE_SEC:
                self.stop_play_insert()
        elif now - self._play_insert_started > PLAY_INSERT_WAIT_SEC:
            self.stop_play_insert(silent=True)
            self.engine.message = "Play insert timed out"

    def reveal_play_insert(self) -> None:
        self._reveal_insert = True

    def _insert_x(self) -> float:
        if not self._layout:
            return 0.0
        pos = max(0, min(self.play_insert_pos or 0, len(self._layout)))
        if pos < len(self._layout):
            return self._layout[pos][0] - BOX_GAP / 2
        return self._content_total + BOX_GAP / 2

    def _draw_play_insert(self, frame):
        if self.play_insert_pos is None or self.engine.is_playing():
            return
        notes = self.engine.notes
        self.play_insert_pos = max(0, min(self.play_insert_pos, len(notes)))
        if notes and self._layout:
            x = int(round(self._content_left + self._insert_x() - self.scroll_offset))
            if x < self._content_left - 2 or x > self._content_right + 2:
                return
        else:
            x = self._content_left
        y0, y1 = self.strip_y, self.strip_y + BOX_H
        cv2.line(frame, (x, y0 - 3), (x, y1 + 3), T.TEAL, 2, T.LINE)
        cv2.circle(frame, (x, y0 - 5), 3, T.TEAL, -1, T.LINE)

    # --------------------------------------------------
    # hover: 팝업 위·팝업으로 이동 중에만 유지, 벗어나면 바로 사라짐
    # --------------------------------------------------

    def _over_popup(self) -> bool:
        return any(_inside(_grow(r, POPUP_PAD), *self.mouse) for r in self._popup_rects)

    def _near_popup(self) -> bool:
        return bool(self._hover_zone) and _inside(_grow(self._hover_zone, HOVER_PAD), *self.mouse)

    def _update_hover(self, new_hover: Optional[int]) -> Optional[int]:
        now = time.perf_counter()
        cur = self.hover
        cur_valid = cur is not None and cur in self._visible_indices

        if self.plus_menu_pos is not None and cur_valid:
            self._switch_cand = None
            return cur
        if cur_valid and self._popup_rects and self._over_popup():
            self._switch_cand = None
            return cur
        if new_hover is not None:
            if not cur_valid or new_hover == cur:
                self._switch_cand = None
                return new_hover
            if self._near_popup():
                if self._switch_cand != new_hover:
                    self._switch_cand, self._switch_since = new_hover, now
                if now - self._switch_since >= HOVER_SWITCH_SEC:
                    self._switch_cand = None
                    return new_hover
                return cur
            self._switch_cand = None
            return new_hover
        self._switch_cand = None
        if cur_valid and self._near_popup():
            return cur
        return None

    def _build_hover_zone(self) -> Optional[Rect]:
        popups: List[Rect] = [r for r, _, _ in self._option_rects]
        popups += [self.add_after_rect, self.delete_rect,
                   self.menu_hum_rect, self.menu_text_rect, self.menu_play_rect]
        popups = [r for r in popups if r[2] > 0 and r[3] > 0]
        if self.hover is None or self.hover not in self._visible_indices:
            self._popup_rects = []
            return None
        self._popup_rects = popups
        rects = [self._note_rects[self._vis_pos(self.hover)]] + popups
        x1 = min(r[0] for r in rects)
        y1 = min(r[1] for r in rects)
        x2 = max(r[0] + r[2] for r in rects)
        y2 = max(r[1] + r[3] for r in rects)
        return (x1, y1, x2 - x1, y2 - y1)

    # --------------------------------------------------
    # '+' 메뉴: [마이크] [T] [건반]
    # --------------------------------------------------

    def open_plus_menu(self, pos: int, kind: str = "after") -> None:
        self.plus_menu_pos = pos

    def close_plus_menu(self) -> None:
        self.plus_menu_pos = None
        self.menu_hum_rect = self.menu_text_rect = self.menu_play_rect = (0, 0, 0, 0)

    def _draw_plus_menu(self, frame, w):
        if self.plus_menu_pos is None or self.engine.state != READY or self.add_after_rect[2] <= 0:
            self.menu_hum_rect = self.menu_text_rect = self.menu_play_rect = (0, 0, 0, 0)
            return
        ax, ay, aw, ah = self.add_after_rect
        size, gap = ICON_BOX, 4
        total = size * 3 + gap * 2
        x = ax + aw + 6
        y = self.strip_y + (BOX_H - size) // 2
        bar_right = self.bar_rect[0] + self.bar_rect[2] - 12
        if x + total > bar_right:
            x = ax - 6 - total
        T.glass(frame, (x - 5, y - 5, x + total + 5, y + size + 5), radius=10, alpha=0.88)
        self.menu_hum_rect = (x, y, size, size)
        self.menu_text_rect = (x + size + gap, y, size, size)
        self.menu_play_rect = (x + (size + gap) * 2, y, size, size)
        mx, my = self.mouse
        T.square_button(frame, self.menu_hum_rect, "mic", hovered=_inside(self.menu_hum_rect, mx, my))
        T.square_button(frame, self.menu_text_rect, "text", hovered=_inside(self.menu_text_rect, mx, my))
        T.square_button(frame, self.menu_play_rect, "keys", hovered=_inside(self.menu_play_rect, mx, my),
                        active=(self.play_insert_pos is not None and self.play_insert_pos == self.plus_menu_pos),
                        accent=T.TEAL)
