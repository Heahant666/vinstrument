"""OpenCV 프레임 위에 허밍 UI를 그린다: 마이크/텍스트 아이콘, 진행 바, 음 띠, 후보 팝업, '+' 삽입 버튼.

main.py의 웹캠 루프에서 매 프레임 view.draw(frame)을 부르고,
창을 만든 뒤 view.attach(창이름) 한 번만 부르면 마우스가 연결된다.

'+' 버튼: 음 박스에 커서를 올리면 그 음 바로 뒤에 작은 '+'가 뜬다 (맨 뒤에 따로 두는 '+' 박스는 없음).
'+' 메뉴: [마이크] 허밍 삽입 · [T] 텍스트 삽입 · [건반] 연주 삽입
  [건반]을 누르면 play_insert_pos 가 그 '+' 위치로 잡히고, 이후 건반/현 연주가 그 자리에 차례로 들어간다.

띠 표시 규칙 (재생 타이밍 start_ms/duration_ms 는 그대로, 화면 표시만 다름):
  - 일반 음: 길이에 비례하되 최소 NOTE_MIN_W 픽셀 (짧은 음도 클릭·식별 쉽게)
  - 쉼(rest): 길이와 무관하게 REST_W 픽셀 고정
  - 박스 사이에 BOX_GAP 픽셀 간격

hover 유지: 현재 음의 '+'·휴지통·후보·메뉴 위에 있거나 그쪽으로 이동 중이면
  다음 음 박스 위를 지나가도 hover를 넘기지 않는다 (같은 음 위에 HOVER_SWITCH_SEC 이상 머물러야 넘어감).
"""
import time
from typing import Callable, List, Optional, Tuple

import cv2

from .engine import HummingEngine, RECORDING, READY
from .model import midi_to_name


Rect = Tuple[int, int, int, int]

WHITE, GRAY, DARK = (255, 255, 255), (160, 160, 160), (40, 40, 40)
RED, GREEN, YELLOW, BLUE = (
    (60, 60, 230),
    (80, 200, 80),
    (0, 200, 255),
    (255, 170, 60),
)

ORANGE = (0, 140, 255)
REST_FILL = (24, 24, 24)          # 쉼 칸 배경
REST_PLAYING = (40, 90, 40)       # 재생 중인 쉼 칸
REST_BORDER = (110, 110, 110)
REST_TEXT = (150, 150, 150)

NOTE_MIN_W = 48         # 일반 음 박스의 화면 최소 너비(px). 실제 재생 길이와 무관
REST_W = 20             # 쉼 박스의 화면 고정 너비(px)
BOX_GAP = 2             # 박스 사이 간격(px)
TRAIL_PAD = 30          # 띠 끝 여유(px): 마지막 음의 작은 '+'가 잘리지 않게

HOVER_PAD = 16          # 팝업 묶음 영역 바깥 이만큼까지는 '이동 중'으로 보고 hover 유지
POPUP_PAD = 8           # 팝업 항목('+'·휴지통·후보·메뉴) 하나하나의 여유 영역
HOVER_GRACE_SEC = 0.4   # 완전히 벗어난 뒤에도 이 시간은 팝업 유지
HOVER_SWITCH_SEC = 0.35 # 팝업 근처에서 다른 음 박스로 hover를 넘기려면 이만큼 머물러야 함


def _grow(r: Rect, pad: int) -> Rect:
    return (r[0] - pad, r[1] - pad, r[2] + pad * 2, r[3] + pad * 2)


def _inside(r: Rect, x: int, y: int) -> bool:
    return (
        r[0] <= x < r[0] + r[2]
        and r[1] <= y < r[1] + r[3]
    )


def _is_rest(n) -> bool:
    return bool(getattr(n, "rest", False))


class HummingView:
    def __init__(
        self,
        engine: HummingEngine,
        on_add_pick: Optional[Callable[[int], None]] = None,
        on_text_input: Optional[Callable[[str], None]] = None,
        on_delete: Optional[Callable[[int], None]] = None,
        on_undo: Optional[Callable[[], None]] = None,
        on_hum_insert: Optional[Callable[[int], None]] = None,        # '+' 메뉴 [마이크] → 허밍으로 삽입
        on_text_insert: Optional[Callable[[int, str], None]] = None,  # '+' 메뉴 [T] → 텍스트로 삽입
        on_clear_all: Optional[Callable[[], None]] = None,            # 전체 삭제 버튼
    ):
        self.engine = engine
        self.on_add_pick = on_add_pick
        self.on_text_input = on_text_input
        self.on_delete = on_delete
        self.on_undo = on_undo
        self.on_hum_insert = on_hum_insert
        self.on_text_insert = on_text_insert
        self.on_clear_all = on_clear_all

        self.show_humming_ui = True

        # '+' 메뉴: [마이크] [T] [건반] + "Enter: C4"  (호버 음 뒤 작은 '+'에서 열림)
        self.plus_menu_pos: Optional[int] = None     # 열려 있으면 삽입 위치
        self.menu_hum_rect: Rect = (0, 0, 0, 0)
        self.menu_text_rect: Rect = (0, 0, 0, 0)
        self.menu_play_rect: Rect = (0, 0, 0, 0)

        # 연주 삽입: None이 아니면 건반/현 연주가 이 인덱스 앞에 들어간다
        self.play_insert_pos: Optional[int] = None
        self._reveal_insert = False                  # 다음 프레임에 삽입 위치가 보이도록 스크롤

        # 끈끈한 hover (팝업으로 마우스를 옮기는 동안 사라지거나 뺏기지 않게)
        self._hover_zone: Optional[Rect] = None      # 지난 프레임의 팝업 묶음 영역(음 박스 포함)
        self._popup_rects: List[Rect] = []           # 지난 프레임의 팝업 항목들
        self._hover_left_at: Optional[float] = None
        self._switch_cand: Optional[int] = None      # 넘어가려는 다른 음
        self._switch_since: float = 0.0

        self.mouse = (-1, -1)

        # 클릭 및 드래그 상태
        self._click: Optional[Tuple[int, int]] = None
        self._pending_click: Optional[Tuple[int, int]] = None
        self._dragging_strip = False
        self._drag_moved = False
        self._drag_last_x = 0

        self.hover: Optional[int] = None

        # 화면에 보이는 음표의 실제 인덱스
        self._visible_indices: List[int] = []
        self._note_rects: List[Rect] = []

        # 띠 전체 배치 (콘텐츠 좌표): 음표마다 (x, width)
        self._layout: List[Tuple[int, int]] = []
        self._content_total = 0

        # (rect, note_index, midi)
        self._option_rects: List[Tuple[Rect, int, int]] = []

        self.mic_rect: Rect = (0, 0, 0, 0)
        # 띠 보이기/숨기기 (눈 아이콘)
        self.visible: bool = True
        self.eye_rect: Rect = (0, 0, 0, 0)
        self.text_icon_rect: Rect = (0, 0, 0, 0)
        self.add_after_rect: Rect = (0, 0, 0, 0)
        self.delete_rect: Rect = (0, 0, 0, 0)
        self.undo_rect: Rect = (0, 0, 0, 0)
        self.clear_all_rect: Rect = (0, 0, 0, 0)

        self.left_arrow_rect: Rect = (0, 0, 0, 0)
        self.right_arrow_rect: Rect = (0, 0, 0, 0)

        self.box_w = 56
        self.box_h = 40
        self.strip_y = 24

        # 1ms당 화면 픽셀 수 (1000ms 음표는 약 200px)
        self.pixels_per_ms = 0.20

        # 짧은 일반 음도 클릭할 수 있도록 최소 너비 지정
        self.min_box_w = NOTE_MIN_W

        # 실제 픽셀 단위 가로 스크롤
        self.scroll_offset = 0.0
        self.max_scroll = 0.0

        self._content_left = 20
        self._content_right = 0
        self._viewport_width = 1

    # --------------------------------------------------
    # 마우스
    # --------------------------------------------------

    def attach(self, window_name: str) -> None:
        cv2.setMouseCallback(window_name, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        self.mouse = (x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            self._pending_click = (x, y)
            self._click = None
            self._drag_moved = False

            strip_top = self.strip_y - 8
            strip_bottom = self.strip_y + self.box_h + 8

            in_strip = strip_top <= y <= strip_bottom

            # 화살표와 '+'·휴지통·메뉴 버튼은 드래그 시작 영역에서 제외
            in_arrow = (
                _inside(self.left_arrow_rect, x, y)
                or _inside(self.right_arrow_rect, x, y)
            )

            in_button = (
                _inside(self.add_after_rect, x, y)
                or _inside(self.delete_rect, x, y)
                or _inside(self.menu_hum_rect, x, y)
                or _inside(self.menu_text_rect, x, y)
                or _inside(self.menu_play_rect, x, y)
            )

            self._dragging_strip = in_strip and not in_arrow and not in_button

            self._drag_last_x = x

        elif event == cv2.EVENT_MOUSEMOVE:
            if self._dragging_strip and flags & cv2.EVENT_FLAG_LBUTTON:
                dx = x - self._drag_last_x

                if abs(dx) > 0:
                    self.scroll_offset -= dx
                    self.scroll_offset = max(0.0, min(self.scroll_offset, self.max_scroll))

                    if abs(x - (self._pending_click[0] if self._pending_click else x)) > 8:
                        # 8px 이상 끌어야 드래그(그 전엔 클릭으로 인정)
                        self._drag_moved = True
                        self._pending_click = None

                self._drag_last_x = x

        elif event == cv2.EVENT_LBUTTONUP:
            if self._dragging_strip and not self._drag_moved:
                self._click = self._pending_click

            elif not self._dragging_strip:
                self._click = self._pending_click

            self._pending_click = None
            self._dragging_strip = False

    # --------------------------------------------------
    # 전체 화면 그리기
    # --------------------------------------------------

    def draw(self, frame, show_humming_ui=True):
        h, w = frame.shape[:2]

        self.engine.update()
        # 현재 모드 저장
        self.show_humming_ui = show_humming_ui

        self._handle_click()

        # 허밍 모드에서만 마이크와 텍스트 입력 UI 표시
        if show_humming_ui:
            self._draw_mic(frame, h)
            self._draw_text_icon(frame, h)

            if self.engine.state == RECORDING:
                self._draw_progress(frame, w, h)
        else:
            self.mic_rect = (0, 0, 0, 0)
            self.text_icon_rect = (0, 0, 0, 0)

        if self.engine.state == READY and self.visible:
            self._draw_notes(frame, w)
            self._draw_play_insert(frame)
            # 음표와 '+' 버튼을 모두 그린 뒤 편집 버튼을 가장 위에 그린다.
            self._draw_edit_buttons(frame, w, h)
            self._draw_plus_menu(frame, w)
            self._hover_zone = self._build_hover_zone()   # 다음 프레임의 hover 판정에 쓴다
        else:
            self.hover = None
            self._hover_zone = None
            self._popup_rects = []
            self._option_rects = []
            self._visible_indices, self._note_rects = [], []
            self.add_after_rect = (0, 0, 0, 0)
            self.clear_all_rect = (0, 0, 0, 0)
            self.undo_rect = (0, 0, 0, 0)
            self.delete_rect = (0, 0, 0, 0)
        self._draw_eye(frame, h)

        msg_x = 215 if self.engine.state != RECORDING else 260
        cv2.putText(frame, self.engine.message, (msg_x, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)

        return frame

    # --------------------------------------------------
    # 마이크 & 텍스트 입력 아이콘
    # --------------------------------------------------

    def _draw_mic(self, frame, h):
        cx, cy, r = 90, h - 36, 22

        self.mic_rect = (cx - r, cy - r, 2 * r, 2 * r)

        color = RED if self.engine.state == RECORDING else WHITE

        cv2.circle(frame, (cx, cy), r, color, 2, cv2.LINE_AA)
        cv2.rectangle(frame, (cx - 6, cy - 14), (cx + 6, cy + 2), color, -1)
        cv2.line(frame, (cx, cy + 4), (cx, cy + 12), color, 2)

        if self.engine.state == RECORDING:
            lvl = int(self.engine.recorder.level() * 40)
            cv2.rectangle(frame, (cx + r + 6, cy + 12), (cx + r + 12, cy + 12 - lvl), GREEN, -1)

    def _draw_text_icon(self, frame, h):
        # 녹음 중에는 진행 바와 겹치지 않게 숨김
        if self.engine.state == RECORDING:
            self.text_icon_rect = (0, 0, 0, 0)
            return

        x, y, bw, bh = 125, h - 54, 36, 36
        self.text_icon_rect = (x, y, bw, bh)

        hovered = _inside(self.text_icon_rect, *self.mouse)
        fill = (85, 85, 85) if hovered else DARK
        border = WHITE if hovered else GRAY

        cv2.rectangle(frame, (x, y), (x + bw - 1, y + bh - 1), fill, -1)
        cv2.rectangle(frame, (x, y), (x + bw - 1, y + bh - 1), border, 1)

        # 텍스트(T + 줄) 아이콘 모양
        cv2.line(frame, (x + 8, y + 10), (x + 20, y + 10), WHITE, 2, cv2.LINE_AA)
        cv2.line(frame, (x + 14, y + 10), (x + 14, y + 26), WHITE, 2, cv2.LINE_AA)
        cv2.line(frame, (x + 22, y + 16), (x + 28, y + 16), GRAY, 1, cv2.LINE_AA)
        cv2.line(frame, (x + 22, y + 22), (x + 28, y + 22), GRAY, 1, cv2.LINE_AA)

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
    # 녹음 진행 바
    # --------------------------------------------------

    def _draw_progress(self, frame, w, h):
        rec = self.engine.recorder

        frac = min(1.0, rec.elapsed() / rec.max_sec)

        x0, x1, y = 120, w - 20, h - 36

        cv2.rectangle(frame, (x0, y - 6), (x1, y + 6), DARK, -1)
        cv2.rectangle(frame, (x0, y - 6), (x0 + int((x1 - x0) * frac), y + 6), RED, -1)

        xm = x0 + int((x1 - x0) * rec.min_sec / rec.max_sec)
        cv2.line(frame, (xm, y - 10), (xm, y + 10), YELLOW, 2)

        cv2.putText(frame, f"{rec.elapsed():.1f} / {rec.max_sec:.0f} s", (x1 - 90, y - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)

    # --------------------------------------------------
    # 음표 너비 / 배치 계산 (화면 표시 전용, 재생 타이밍은 그대로)
    # --------------------------------------------------

    def _calc_note_width(self, note) -> int:
        """일반 음: 길이 비례 + 최소 NOTE_MIN_W. 쉼: REST_W 고정."""
        if _is_rest(note):
            return REST_W
        scaled = int(round(note.duration_ms * self.pixels_per_ms))
        return max(self.min_box_w, scaled)

    def _compute_layout(self, notes) -> Tuple[List[Tuple[int, int]], int]:
        """음표들을 왼쪽부터 화면 너비대로 차례로 배치한다. (x, width) 목록과 전체 너비."""
        layout: List[Tuple[int, int]] = []
        x = 0
        for n in notes:
            bw = self._calc_note_width(n)
            layout.append((x, bw))
            x += bw + BOX_GAP
        total = x - BOX_GAP if layout else 0
        return layout, total

    # --------------------------------------------------
    # '+' 버튼
    # --------------------------------------------------

    def _draw_plus_box(self, frame, r: Rect, label: str = "+"):
        if r[2] <= 0 or r[3] <= 0:
            return

        hovered = _inside(r, *self.mouse)
        fill = BLUE if hovered else (70, 70, 70)

        cv2.rectangle(frame, (r[0], r[1]), (r[0] + r[2] - 1, r[1] + r[3] - 1), fill, -1)
        cv2.rectangle(frame, (r[0], r[1]), (r[0] + r[2] - 1, r[1] + r[3] - 1),
                      WHITE if hovered else GRAY, 1)

        self._label(frame, label, r)

    # --------------------------------------------------
    # 반투명 좌우 화살표
    # --------------------------------------------------

    def _draw_translucent_arrow(self, frame, r: Rect, direction: str, hovered: bool):
        if r[2] <= 0 or r[3] <= 0:
            return

        overlay = frame.copy()
        fill = (110, 110, 110) if hovered else (45, 45, 45)

        cv2.rectangle(overlay, (r[0], r[1]), (r[0] + r[2] - 1, r[1] + r[3] - 1), fill, -1)

        alpha = 0.65 if hovered else 0.35
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

        color = WHITE if hovered else GRAY

        cx = r[0] + r[2] // 2
        cy = r[1] + r[3] // 2

        # 화살표를 선으로 그림
        if direction == "left":
            pts = [(cx + 5, cy - 9), (cx - 5, cy), (cx + 5, cy + 9)]
        else:
            pts = [(cx - 5, cy - 9), (cx + 5, cy), (cx - 5, cy + 9)]

        cv2.polylines(frame, [__import__("numpy").array(pts, dtype="int32")], False, color, 2, cv2.LINE_AA)

    # --------------------------------------------------
    # 음표 띠
    # --------------------------------------------------

    def _draw_notes(self, frame, w):
        notes = self.engine.notes
        playing = self.engine.playing_index()

        self._note_rects = []
        self._option_rects = []
        self._visible_indices = []

        self.add_after_rect = (0, 0, 0, 0)

        self.left_arrow_rect = (0, 0, 0, 0)
        self.right_arrow_rect = (0, 0, 0, 0)

        self._layout, self._content_total = self._compute_layout(notes)

        if not notes:
            # 음이 없으면 띠도 '+'도 그리지 않는다 (마이크·텍스트·REC로 새로 만든다)
            self.scroll_offset = 0.0
            self.max_scroll = 0.0
            self.hover = None
            self._content_left = 20
            self._content_right = w - 20
            return

        margin = 20
        arrow_w = 28
        arrow_gap = 4

        # 띠 전체가 차지하는 화면 너비 (마지막 음의 작은 '+' 자리 포함)
        content_width = self._content_total + TRAIL_PAD
        full_width = w - margin * 2
        scrollable = content_width > full_width

        if scrollable:
            self._content_left = margin + arrow_w + arrow_gap
            self._content_right = w - margin - arrow_w - arrow_gap
        else:
            self._content_left = margin
            self._content_right = w - margin

        self._viewport_width = max(1, self._content_right - self._content_left)
        self.max_scroll = max(0.0, content_width - self._viewport_width)
        self.scroll_offset = max(0.0, min(self.scroll_offset, self.max_scroll))

        # ----------------------------------------
        # 연주 삽입 위치가 화면 밖이면 보이도록 스크롤
        # ----------------------------------------
        if self._reveal_insert and self.play_insert_pos is not None:
            self._reveal_insert = False
            px = self._insert_x()
            if px - self.scroll_offset > self._viewport_width - 60:
                self.scroll_offset = px - self._viewport_width + 60
            elif px - self.scroll_offset < 0:
                self.scroll_offset = px - 60
            self.scroll_offset = max(0.0, min(self.scroll_offset, self.max_scroll))

        # ----------------------------------------
        # 재생 중인 음표를 따라가는 자동 타임라인
        # ----------------------------------------
        if playing is not None and 0 <= playing < len(self._layout):
            lx, lw = self._layout[playing]

            # 현재 재생 음표의 화면상 중심 위치
            note_center = lx + lw / 2

            # 현재 음표를 화면 너비의 약 55% 지점에 배치
            target_scroll = note_center - self._viewport_width * 0.55
            target_scroll = max(0.0, min(target_scroll, self.max_scroll))

            # 한 번에 튀지 않도록 부드럽게 이동
            smooth_speed = 0.18
            self.scroll_offset += (target_scroll - self.scroll_offset) * smooth_speed

            # 아주 작은 오차는 제거
            if abs(target_scroll - self.scroll_offset) < 0.5:
                self.scroll_offset = target_scroll

        # 화살표를 보여줄 조건
        strip_zone = (margin, self.strip_y - 8, w - margin * 2, self.box_h + 16)
        near_strip = _inside(strip_zone, *self.mouse)
        show_nav = scrollable and (near_strip or self._dragging_strip)

        # 화면에 표시할 음표 계산
        over_idx = None

        for idx, (lx, bw) in enumerate(self._layout):
            x1 = int(round(self._content_left + lx - self.scroll_offset))
            x2 = x1 + bw

            # 화면 밖 음표 제외
            visible_x1 = max(self._content_left, x1)
            visible_x2 = min(self._content_right, x2)

            if visible_x2 <= visible_x1:
                continue

            r = (visible_x1, self.strip_y, visible_x2 - visible_x1, self.box_h)

            self._visible_indices.append(idx)
            self._note_rects.append(r)

            if _inside(r, *self.mouse):
                over_idx = idx

        # 끈끈한 hover: 팝업 위·이동 중에는 다음 음으로 뺏기지 않게
        self.hover = self._update_hover(over_idx)

        # 음표 그리기
        for idx, r in zip(self._visible_indices, self._note_rects):
            n = notes[idx]
            rest = _is_rest(n)

            if rest:
                fill = REST_PLAYING if idx == playing else REST_FILL
            elif idx == playing:
                fill = GREEN
            elif n.selected is not None:
                fill = BLUE
            else:
                fill = DARK

            cv2.rectangle(frame, (r[0], r[1]), (r[0] + r[2] - 1, r[1] + r[3] - 1), fill, -1)

            if rest:
                border = REST_BORDER
            else:
                border = YELLOW if n.uncertain else GRAY

            cv2.rectangle(frame, (r[0], r[1]), (r[0] + r[2] - 1, r[1] + r[3] - 1),
                          border, 2 if idx == self.hover else 1)

            if rest:
                # 좁은 쉼 칸: 글자 대신 작은 쉼표 막대
                if r[2] >= 10:
                    cx = r[0] + r[2] // 2
                    cy = r[1] + r[3] // 2
                    cv2.rectangle(frame, (cx - 4, cy - 2), (cx + 4, cy + 2), REST_TEXT, -1)
            elif r[2] >= 34:
                # 너무 좁게 잘린(화면 가장자리) 박스에는 글자를 표시하지 않음
                self._label(frame, n.name, r)

        # 좌우 화살표
        if show_nav:
            if self.scroll_offset > 0:
                self.left_arrow_rect = (margin, self.strip_y, arrow_w, self.box_h)
                self._draw_translucent_arrow(frame, self.left_arrow_rect, "left",
                                             _inside(self.left_arrow_rect, *self.mouse))

            if self.scroll_offset < self.max_scroll:
                self.right_arrow_rect = (w - margin - arrow_w, self.strip_y, arrow_w, self.box_h)
                self._draw_translucent_arrow(frame, self.right_arrow_rect, "right",
                                             _inside(self.right_arrow_rect, *self.mouse))

        # 호버한 음표 바로 뒤에 작은 '+' 및 후보 팝업 (마지막 음이면 맨 뒤 추가)
        if self.hover is not None and self.hover in self._visible_indices:
            candidate = self._calc_after_rect(self.hover)

            if candidate[2] > 0 and candidate[0] + candidate[2] <= self._content_right + TRAIL_PAD:
                self.add_after_rect = candidate
                self._draw_plus_box(frame, self.add_after_rect)
                self._draw_options(frame, self.hover)

    # --------------------------------------------------
    # 음표 위치 계산
    # --------------------------------------------------

    def _vis_pos(self, idx: int) -> int:
        return self._visible_indices.index(idx)

    def _calc_after_rect(self, i: int) -> Rect:
        if i not in self._visible_indices:
            return (0, 0, 0, 0)

        r = self._note_rects[self._vis_pos(i)]
        sw = 22
        sh = 22
        return (r[0] + r[2] + 2, r[1], sw, sh)

    # --------------------------------------------------
    # 후보 음표 위치
    # --------------------------------------------------

    def _option_rects_for(self, i: int) -> List[Tuple[Rect, int, int]]:
        if i not in self._visible_indices:
            return []

        r = self._note_rects[self._vis_pos(i)]
        opts = sorted(self.engine.options(i), reverse=True)    # 쉼 음표는 빈 목록

        out = []
        for k, midi in enumerate(opts):
            rr = (
                r[0],
                r[1] + r[3] + 8 + k * (self.box_h + 4),
                max(r[2] + 14, 54),
                self.box_h,
            )
            out.append((rr, i, midi))

        return out

    def _draw_options(self, frame, i: int):
        self._option_rects = self._option_rects_for(i)

        n = self.engine.notes[i]

        for rr, _, midi in self._option_rects:
            chosen = midi == n.final_midi
            fill = BLUE if chosen else (70, 70, 70)

            cv2.rectangle(frame, (rr[0], rr[1]), (rr[0] + rr[2] - 1, rr[1] + rr[3] - 1), fill, -1)
            cv2.rectangle(frame, (rr[0], rr[1]), (rr[0] + rr[2] - 1, rr[1] + rr[3] - 1),
                          WHITE if _inside(rr, *self.mouse) else GRAY, 1)

            tag = midi_to_name(midi) + ("*" if midi == n.midi else "")
            self._label(frame, tag, rr)

    # --------------------------------------------------
    # 글자
    # --------------------------------------------------

    def _label(self, frame, text: str, r: Rect, color=WHITE):
        scale = 0.5 if r[2] >= 40 else 0.4

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)

        cv2.putText(frame, text, (r[0] + (r[2] - tw) // 2, r[1] + (r[3] + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    # --------------------------------------------------
    # 클릭 처리
    # --------------------------------------------------

    def _handle_click(self):
        if self._click is None:
            return

        x, y = self._click
        self._click = None

        # '+' 메뉴가 열려 있으면 메뉴 항목부터
        if self.plus_menu_pos is not None:
            pos = self.plus_menu_pos

            # 허밍 모드에서만 허밍 삽입
            if _inside(self.menu_hum_rect, x, y):
                self.close_plus_menu()
                if self.show_humming_ui and callable(self.on_hum_insert):
                    self.on_hum_insert(pos)
                return

            # 허밍 모드에서만 텍스트 삽입
            if _inside(self.menu_text_rect, x, y):
                self.close_plus_menu()
                if self.show_humming_ui:
                    text = self.prompt_text_dialog()
                    if text and text.strip() and callable(self.on_text_insert):
                        self.on_text_insert(pos, text.strip())
                return

            # 악기 연주 삽입: 켜면 이 '+' 위치에 연주한 음이 들어간다. 같은 자리에서 다시 누르면 끔
            if _inside(self.menu_play_rect, x, y):
                self.close_plus_menu()
                if self.play_insert_pos == pos:
                    self.stop_play_insert()
                else:
                    self.start_play_insert(pos)
                return

            if not _inside(self.add_after_rect, x, y):
                self.close_plus_menu()

        # 눈 아이콘: 띠 보이기/숨기기
        if _inside(self.eye_rect, x, y):
            self.visible = not self.visible
            self.close_plus_menu()
            return
        if not self.visible and self.engine.state == READY:
            return                               # 숨긴 동안엔 마이크·텍스트 외 클릭 무시
        # 마이크 클릭
        if self.show_humming_ui and _inside(self.mic_rect, x, y):
            self.engine.toggle_record()
            return

        # 텍스트 모드 아이콘 클릭
        if self.show_humming_ui and _inside(self.text_icon_rect, x, y):
            text = self.prompt_text_dialog()
            if text and text.strip():
                if callable(self.on_text_input):
                    self.on_text_input(text.strip())
                elif hasattr(self.engine, "set_notes_from_text"):
                    self.engine.set_notes_from_text(text.strip(), auto_play=True)
            return

        if self.engine.state != READY:
            return

        # 전체 삭제 버튼 클릭
        if _inside(self.clear_all_rect, x, y):
            self.clear_all()
            return

        # 휴지통 아이콘 클릭
        if _inside(self.delete_rect, x, y):
            if self.hover is not None and callable(self.on_delete):
                delete_index = self.hover
                self._reset_hover()
                self.on_delete(delete_index)
            return

        # 실행 취소 아이콘 클릭
        if _inside(self.undo_rect, x, y):
            if self.on_undo:
                self.on_undo()
                self._reset_hover()
            return

        # 왼쪽 화살표
        if _inside(self.left_arrow_rect, x, y):
            self.scroll_offset = max(0.0, self.scroll_offset - self._viewport_width * 0.8)
            self._reset_hover()
            return

        # 오른쪽 화살표
        if _inside(self.right_arrow_rect, x, y):
            self.scroll_offset = min(self.max_scroll, self.scroll_offset + self._viewport_width * 0.8)
            self._reset_hover()
            return

        # 호버한 음표 바로 뒤 작은 '+' 클릭 (마지막 음이면 맨 뒤에 추가)
        if self.hover is not None and _inside(self.add_after_rect, x, y):
            pos = self.hover + 1
            if self.plus_menu_pos == pos:
                self.close_plus_menu()          # 같은 '+' 다시 클릭 → 닫기
            else:
                self.open_plus_menu(pos)
            return

        # 후보 음표 선택
        for rr, idx, midi in self._option_rects:
            if _inside(rr, x, y):
                self.engine.select(idx, midi)
                return

        # 음표 클릭 → 해당 음표 미리듣기만 (쉼은 소리 없음)
        for idx, r in zip(self._visible_indices, self._note_rects):
            if _inside(r, x, y):
                note = self.engine.notes[idx]
                if not _is_rest(note):
                    self.engine.play_note(note.final_midi, note.duration_ms)
                return

    # --------------------------------------------------
    # 전체 삭제
    # --------------------------------------------------

    def clear_all(self) -> None:
        """띠의 음을 모두 비운다. 재생·hover·'+' 메뉴·연주 삽입 상태도 함께 초기화."""
        if not self.engine.notes:
            return
        self.close_plus_menu()
        self.play_insert_pos = None
        self._reveal_insert = False
        self._reset_hover()
        self._option_rects = []
        self.add_after_rect = (0, 0, 0, 0)
        self.delete_rect = (0, 0, 0, 0)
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
        self._hover_left_at = None
        self._switch_cand = None

    # --------------------------------------------------
    # 연주 삽입 ('+' 메뉴 → [건반])
    # --------------------------------------------------

    def start_play_insert(self, pos: int) -> None:
        self.play_insert_pos = max(0, min(pos, len(self.engine.notes)))
        self._reveal_insert = True
        self._reset_hover()
        self.engine.message = (
            f"Play the instrument -> notes go in at #{self.play_insert_pos + 1}  (ESC: stop)"
        )

    def stop_play_insert(self) -> None:
        if self.play_insert_pos is None:
            return
        self.play_insert_pos = None
        self._reveal_insert = False
        self.engine.message = "Play insert off"

    def reveal_play_insert(self) -> None:
        """다음 프레임에 삽입 위치가 화면에 보이도록 스크롤한다 (연주로 음이 들어간 뒤 호출)."""
        self._reveal_insert = True

    def _insert_x(self) -> float:
        """연주 삽입 위치의 콘텐츠 x 좌표 (화면 배치 기준)."""
        if not self._layout:
            return 0.0
        pos = max(0, min(self.play_insert_pos or 0, len(self._layout)))
        if pos < len(self._layout):
            return self._layout[pos][0] - BOX_GAP / 2
        return self._content_total + BOX_GAP / 2

    def _draw_play_insert(self, frame):
        if self.play_insert_pos is None:
            return
        notes = self.engine.notes
        self.play_insert_pos = max(0, min(self.play_insert_pos, len(notes)))
        if notes and self._layout:
            x = int(round(self._content_left + self._insert_x() - self.scroll_offset))
            if x < self._content_left - 2 or x > self._content_right + 2:
                return
        else:
            x = self._content_left
        y0, y1 = self.strip_y, self.strip_y + self.box_h
        cv2.line(frame, (x, y0 - 4), (x, y1 + 4), ORANGE, 3, cv2.LINE_AA)
        cv2.putText(frame, "PLAY", (x - 14, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, ORANGE, 1, cv2.LINE_AA)

    # --------------------------------------------------
    # 눈 아이콘(띠 보이기/숨기기)
    # --------------------------------------------------

    def _draw_eye(self, frame, h):
        if self.engine.state == RECORDING:
                    self.text_icon_rect = (0, 0, 0, 0)
                    return
        tx, ty, tw, th = self.text_icon_rect
        size = th if th > 0 else 36
        x, y = (tx + tw + 8) if tw > 0 else 70, ty if th > 0 else h - 54
        self.eye_rect = (x, y, size, size)
        hovered = _inside(self.eye_rect, *self.mouse)
        cv2.rectangle(frame, (x, y), (x + size - 1, y + size - 1), (70, 70, 70) if self.visible else (40, 40, 40), -1)
        cv2.rectangle(frame, (x, y), (x + size - 1, y + size - 1), WHITE if hovered else GRAY, 1)
        cx, cy = x + size // 2, y + size // 2
        cv2.ellipse(frame, (cx, cy), (11, 6), 0, 0, 360, WHITE, 1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 3, WHITE, -1, cv2.LINE_AA)
        if not self.visible:                     # 감은 눈: 사선
            cv2.line(frame, (cx - 12, cy + 9), (cx + 12, cy - 9), (60, 60, 230), 2, cv2.LINE_AA)

    # --------------------------------------------------
    # 끈끈한 hover: 팝업 위·이동 중에는 유지, 다음 음으로 쉽게 뺏기지 않게
    # --------------------------------------------------

    def _over_popup(self) -> bool:
        """마우스가 현재 음의 팝업 항목('+'·휴지통·후보·메뉴) 위(여유 포함)인지."""
        return any(_inside(_grow(r, POPUP_PAD), *self.mouse) for r in self._popup_rects)

    def _near_popup(self) -> bool:
        """마우스가 현재 음 + 팝업 묶음 영역 근처(이동 경로)인지."""
        return bool(self._hover_zone) and _inside(_grow(self._hover_zone, HOVER_PAD), *self.mouse)

    def _update_hover(self, new_hover: Optional[int]) -> Optional[int]:
        now = time.perf_counter()
        cur = self.hover
        cur_valid = cur is not None and cur in self._visible_indices

        # 1) '+' 메뉴가 열려 있으면 고정
        if self.plus_menu_pos is not None and cur_valid:
            self._switch_cand = None
            self._hover_left_at = None
            return cur

        # 2) 현재 음의 '+'·휴지통·후보·메뉴 위에 있으면 고정 (다음 음 박스와 겹쳐도)
        if cur_valid and self._popup_rects and self._over_popup():
            self._switch_cand = None
            self._hover_left_at = None
            return cur

        # 3) 어떤 음 박스 위
        if new_hover is not None:
            self._hover_left_at = None
            if not cur_valid or new_hover == cur:
                self._switch_cand = None
                return new_hover
            # 팝업 쪽으로 이동 중(묶음 영역 근처)이면 잠깐 머물러야 넘어감
            if self._near_popup():
                if self._switch_cand != new_hover:
                    self._switch_cand = new_hover
                    self._switch_since = now
                if now - self._switch_since >= HOVER_SWITCH_SEC:
                    self._switch_cand = None
                    return new_hover
                return cur
            self._switch_cand = None
            return new_hover

        # 4) 음 박스 밖
        self._switch_cand = None
        if not cur_valid:
            self._hover_left_at = None
            return None
        if self._near_popup():
            self._hover_left_at = None              # 팝업 근처 → 유지
            return cur
        if self._hover_left_at is None:
            self._hover_left_at = now
        if now - self._hover_left_at < HOVER_GRACE_SEC:
            return cur                              # 잠깐 벗어남 → 유지
        self._hover_left_at = None
        return None

    def _build_hover_zone(self) -> Optional[Rect]:
        """현재 hover 음의 팝업 항목 목록과 묶음 영역을 만든다 (다음 프레임 판정용)."""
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
    # '+' 메뉴: [마이크] [T] [건반]  + "Enter: C4"
    # --------------------------------------------------

    def open_plus_menu(self, pos: int, kind: str = "after") -> None:
        self.plus_menu_pos = pos

    def close_plus_menu(self) -> None:
        self.plus_menu_pos = None
        self.menu_hum_rect = self.menu_text_rect = self.menu_play_rect = (0, 0, 0, 0)

    def enter_pressed(self) -> bool:
        """메뉴가 열린 채 Enter → 기본 도(C4) 삽입 후 방향키로 조절. 처리했으면 True."""
        if self.plus_menu_pos is None:
            return False
        pos = self.plus_menu_pos
        self.close_plus_menu()
        self._reset_hover()
        if callable(self.on_add_pick):
            self.on_add_pick(pos)
        return True

    def _draw_plus_menu(self, frame, w):
        if self.plus_menu_pos is None or self.engine.state != READY:
            self.menu_hum_rect = self.menu_text_rect = self.menu_play_rect = (0, 0, 0, 0)
            return
        anchor = self.add_after_rect
        if anchor[2] <= 0:                          # 스크롤로 '+'가 안 보이면 메뉴도 숨김
            self.menu_hum_rect = self.menu_text_rect = self.menu_play_rect = (0, 0, 0, 0)
            return
        ax, ay, aw, ah = anchor
        size, gap = self.box_h, 4
        total = size * 3 + gap * 2
        x = ax + aw + gap                           # '+' 오른쪽에 가로로 [마이크][T][건반]
        if x + total > w - 10:
            x = ax - gap - total
        self.menu_hum_rect = (x, ay, size, size)
        self.menu_text_rect = (x + size + gap, ay, size, size)
        self.menu_play_rect = (x + (size + gap) * 2, ay, size, size)
        self._draw_icon_box(frame, self.menu_hum_rect, "mic")
        self._draw_icon_box(frame, self.menu_text_rect, "text")
        self._draw_icon_box(frame, self.menu_play_rect, "play",
                            active=(self.play_insert_pos is not None
                                    and self.play_insert_pos == self.plus_menu_pos))
        cv2.putText(frame, "Enter: C4", (x, ay + size + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, YELLOW, 1, cv2.LINE_AA)

    def _draw_icon_box(self, frame, r: Rect, kind: str, active: bool = False):
        hovered = _inside(r, *self.mouse)
        x, y, bw, bh = r
        cv2.rectangle(frame, (x, y), (x + bw - 1, y + bh - 1), BLUE if hovered else (70, 70, 70), -1)
        if active:
            cv2.rectangle(frame, (x, y), (x + bw - 1, y + bh - 1), ORANGE, 2)
        else:
            cv2.rectangle(frame, (x, y), (x + bw - 1, y + bh - 1), WHITE if hovered else GRAY, 1)
        cx, cy = x + bw // 2, y + bh // 2
        if kind == "mic":
            cv2.rectangle(frame, (cx - 4, cy - 10), (cx + 4, cy + 2), WHITE, -1, cv2.LINE_AA)
            cv2.ellipse(frame, (cx, cy + 2), (7, 7), 0, 0, 180, WHITE, 1, cv2.LINE_AA)
            cv2.line(frame, (cx, cy + 9), (cx, cy + 13), WHITE, 1, cv2.LINE_AA)
        elif kind == "play":
            # 작은 건반 모양: 흰건반 3개 + 검은건반 2개
            kx0, kx1, ky0, ky1 = cx - 12, cx + 12, cy - 10, cy + 10
            cv2.rectangle(frame, (kx0, ky0), (kx1, ky1), WHITE, -1)
            for kx in (cx - 4, cx + 4):
                cv2.line(frame, (kx, ky0), (kx, ky1), (70, 70, 70), 1)
            for bx in (cx - 4, cx + 4):
                cv2.rectangle(frame, (bx - 2, ky0), (bx + 2, cy + 1), (20, 20, 20), -1)
        else:
            cv2.line(frame, (cx - 7, cy - 8), (cx + 7, cy - 8), WHITE, 2, cv2.LINE_AA)
            cv2.line(frame, (cx, cy - 8), (cx, cy + 10), WHITE, 2, cv2.LINE_AA)

    def _draw_trash_icon(self, frame, x, y, size_w, size_h, color=WHITE):
        cx = x + size_w // 2
        top = y + 5
        left = cx - 4
        right = cx + 4
        cv2.line(frame, (left - 2, top + 1), (right + 2, top + 1), color, 1, cv2.LINE_AA)
        cv2.line(frame, (cx - 2, top - 1), (cx + 2, top - 1), color, 1, cv2.LINE_AA)
        cv2.line(frame, (left, top + 3), (left + 1, y + size_h - 5), color, 1, cv2.LINE_AA)
        cv2.line(frame, (right, top + 3), (right - 1, y + size_h - 5), color, 1, cv2.LINE_AA)
        cv2.line(frame, (left + 1, y + size_h - 5), (right - 1, y + size_h - 5), color, 1, cv2.LINE_AA)

    def _draw_edit_buttons(self, frame, w, h):
        # --------------------------------
        # 휴지통: 호버한 음표의 '+' 버튼 바로 아래 (기존 '+' 버튼과 같은 크기와 색상)
        # --------------------------------
        self.delete_rect = (0, 0, 0, 0)

        if (
            self.engine.state == READY
            and self.hover is not None
            and self.hover in self._visible_indices
            and self.add_after_rect[2] > 0
        ):
            plus = self.add_after_rect

            # '+' 버튼과 같은 22x22 크기, 바로 아래에 배치
            size_w = plus[2]
            size_h = plus[3]
            x = plus[0]
            y = plus[1] + plus[3] + 3

            self.delete_rect = (x, y, size_w, size_h)

            hovered = _inside(self.delete_rect, *self.mouse)

            # _draw_plus_box()와 동일한 배경색/테두리 규칙
            fill = BLUE if hovered else (70, 70, 70)
            border = WHITE if hovered else GRAY

            cv2.rectangle(frame, (x, y), (x + size_w - 1, y + size_h - 1), fill, -1)
            cv2.rectangle(frame, (x, y), (x + size_w - 1, y + size_h - 1), border, 1)

            self._draw_trash_icon(frame, x, y, size_w, size_h)

        # --------------------------------
        # 되돌리기: 화면 오른쪽 아래 고정
        # --------------------------------
        size = 36
        x = w - 20 - size
        y = h - 54

        self.undo_rect = (x, y, size, size)

        hovered = _inside(self.undo_rect, *self.mouse)
        fill = (85, 85, 85) if hovered else DARK
        border = WHITE if hovered else GRAY

        cv2.rectangle(frame, (x, y), (x + size - 1, y + size - 1), fill, -1)
        cv2.rectangle(frame, (x, y), (x + size - 1, y + size - 1), border, 1)

        # 되돌리기 화살표
        cv2.putText(frame, "↶", (x + 5, y + 27), cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2, cv2.LINE_AA)

        # --------------------------------
        # 전체 삭제: 되돌리기 버튼 왼쪽 (음이 있을 때만)
        # --------------------------------
        self.clear_all_rect = (0, 0, 0, 0)
        if self.engine.notes:
            cx0 = x - 8 - size
            self.clear_all_rect = (cx0, y, size, size)

            hovered = _inside(self.clear_all_rect, *self.mouse)
            fill = (50, 50, 160) if hovered else DARK
            border = WHITE if hovered else GRAY

            cv2.rectangle(frame, (cx0, y), (cx0 + size - 1, y + size - 1), fill, -1)
            cv2.rectangle(frame, (cx0, y), (cx0 + size - 1, y + size - 1), border, 1)

            # 위: 작은 휴지통, 아래: "ALL"
            self._draw_trash_icon(frame, cx0 + 7, y + 1, 22, 20)
            (tw, th), _ = cv2.getTextSize("ALL", cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            cv2.putText(frame, "ALL", (cx0 + (size - tw) // 2, y + size - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, WHITE, 1, cv2.LINE_AA)
