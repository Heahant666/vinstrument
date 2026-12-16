"""OpenCV 프레임 위에 허밍 UI를 그린다: 마이크/텍스트 아이콘, 진행 바, 음 띠, 후보 팝업, '+' 삽입 버튼.

main.py의 웹캠 루프에서 매 프레임 view.draw(frame)을 부르고,
창을 만든 뒤 view.attach(창이름) 한 번만 부르면 마우스가 연결된다.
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
HOVER_PAD = 16          # 팝업(후보·+·휴지통·메뉴) 영역 바깥 이만큼까지는 hover 유지
HOVER_GRACE_SEC = 0.4   # 완전히 벗어난 뒤에도 이 시간은 팝업 유지


def _grow(r: Rect, pad: int) -> Rect:
    return (r[0] - pad, r[1] - pad, r[2] + pad * 2, r[3] + pad * 2)


def _inside(r: Rect, x: int, y: int) -> bool:
    return (
        r[0] <= x < r[0] + r[2]
        and r[1] <= y < r[1] + r[3]
    )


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
    ):
        self.engine = engine
        self.on_add_pick = on_add_pick
        self.on_text_input = on_text_input
        self.on_delete = on_delete
        self.on_undo = on_undo
        self.on_hum_insert = on_hum_insert
        self.on_text_insert = on_text_insert

        # '+' 메뉴: [마이크] [T] + "Enter: C4"
        self.plus_menu_pos: Optional[int] = None     # 열려 있으면 삽입 위치
        self._plus_menu_kind = "end"                 # "end" = 맨 뒤 '+', "after" = 호버 음 뒤 '+'
        self.menu_hum_rect: Rect = (0, 0, 0, 0)
        self.menu_text_rect: Rect = (0, 0, 0, 0)

        # 끈끈한 hover (팝업으로 마우스를 옮기는 동안 사라지지 않게)
        self._hover_zone: Optional[Rect] = None      # 지난 프레임의 팝업 전체 영역
        self._hover_left_at: Optional[float] = None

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

        # (rect, note_index, midi)
        self._option_rects: List[
            Tuple[Rect, int, int]
        ] = []

        self.mic_rect: Rect = (0, 0, 0, 0)
        # 띠 보이기/숨기기 (눈 아이콘) · 연주 삽입 커서 (음표 클릭으로 설정, 다시 클릭하면 해제)
        self.visible: bool = True
        self.eye_rect: Rect = (0, 0, 0, 0)
        self.cursor: Optional[int] = None
        self.text_icon_rect: Rect = (0, 0, 0, 0)
        self.add_end_rect: Rect = (0, 0, 0, 0)
        self.add_after_rect: Rect = (0, 0, 0, 0)
        self.delete_rect: Rect = (0, 0, 0, 0)
        self.undo_rect: Rect = (0, 0, 0, 0)

        self.left_arrow_rect: Rect = (0, 0, 0, 0)
        self.right_arrow_rect: Rect = (0, 0, 0, 0)

        self.box_w = 56
        self.box_h = 40
        self.strip_y = 24

        # 1ms당 화면 픽셀 수
        # 1000ms 음표는 약 200px
        self.pixels_per_ms = 0.20

        # 짧은 음표도 클릭할 수 있도록 최소 너비 지정
        self.min_box_w = 24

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

            # 화살표와 '+' 버튼은 드래그 시작 영역에서 제외
            in_arrow = (
                _inside(self.left_arrow_rect, x, y)
                or _inside(self.right_arrow_rect, x, y)
            )

            in_plus = (
                _inside(self.add_end_rect, x, y)
                or _inside(self.add_after_rect, x, y)
            )

            self._dragging_strip = (
                in_strip and not in_arrow and not in_plus
            )

            self._drag_last_x = x

        elif event == cv2.EVENT_MOUSEMOVE:
            if (
                self._dragging_strip
                and flags & cv2.EVENT_FLAG_LBUTTON
            ):
                dx = x - self._drag_last_x

                if abs(dx) > 0:
                    self.scroll_offset -= dx

                    self.scroll_offset = max(
                        0.0,
                        min(self.scroll_offset, self.max_scroll),
                    )

                    if abs(
                        x - (
                            self._pending_click[0]
                            if self._pending_click else x
                        )
                    ) > 8:                      # 8px 이상 끌어야 드래그(그 전엔 클릭으로 인정)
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
            self._draw_cursor(frame)
            # 음표와 '+' 버튼을 모두 그린 뒤 편집 버튼을 가장 위에 그린다.
            self._draw_edit_buttons(frame, w, h)
            self._draw_plus_menu(frame, w)
            self._hover_zone = self._build_hover_zone()   # 다음 프레임의 hover 판정에 쓴다
        else:
            self.hover = None
            self._hover_zone = None
            self._option_rects = []
            self._visible_indices, self._note_rects = [], []
        self._draw_eye(frame, h)

        msg_x = 122 if self.engine.state != RECORDING else 70
        cv2.putText(
            frame,
            self.engine.message,
            (msg_x, h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            WHITE,
            1,
            cv2.LINE_AA,
        )

        return frame

    # --------------------------------------------------
    # 마이크 & 텍스트 입력 아이콘
    # --------------------------------------------------

    def _draw_mic(self, frame, h):
        cx, cy, r = 36, h - 36, 22

        self.mic_rect = (
            cx - r,
            cy - r,
            2 * r,
            2 * r,
        )

        color = RED if self.engine.state == RECORDING else WHITE

        cv2.circle(
            frame,
            (cx, cy),
            r,
            color,
            2,
            cv2.LINE_AA,
        )

        cv2.rectangle(
            frame,
            (cx - 6, cy - 14),
            (cx + 6, cy + 2),
            color,
            -1,
        )

        cv2.line(
            frame,
            (cx, cy + 4),
            (cx, cy + 12),
            color,
            2,
        )

        if self.engine.state == RECORDING:
            lvl = int(self.engine.recorder.level() * 40)

            cv2.rectangle(
                frame,
                (cx + r + 6, cy + 12),
                (cx + r + 12, cy + 12 - lvl),
                GREEN,
                -1,
            )

    def _draw_text_icon(self, frame, h):
        # 녹음 중에는 진행 바와 겹치지 않게 숨김
        if self.engine.state == RECORDING:
            self.text_icon_rect = (0, 0, 0, 0)
            return

        x, y, bw, bh = 68, h - 54, 36, 36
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

        x0, x1, y = 70, w - 20, h - 40

        cv2.rectangle(
            frame,
            (x0, y - 6),
            (x1, y + 6),
            DARK,
            -1,
        )

        cv2.rectangle(
            frame,
            (x0, y - 6),
            (x0 + int((x1 - x0) * frac), y + 6),
            RED,
            -1,
        )

        xm = x0 + int(
            (x1 - x0) * rec.min_sec / rec.max_sec
        )

        cv2.line(
            frame,
            (xm, y - 10),
            (xm, y + 10),
            YELLOW,
            2,
        )

        cv2.putText(
            frame,
            f"{rec.elapsed():.1f} / {rec.max_sec:.0f} s",
            (x1 - 90, y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            WHITE,
            1,
            cv2.LINE_AA,
        )

    # --------------------------------------------------
    # 음표 너비 계산
    # --------------------------------------------------

    def _calc_note_width(self, duration_ms: int) -> int:
        """
        음표 길이에 비례해 너비 계산.
        긴 음표에 최대 너비 제한을 두지 않는다.
        """
        scaled = int(
            round(duration_ms * self.pixels_per_ms)
        )

        return max(self.min_box_w, scaled)

    # --------------------------------------------------
    # '+' 버튼
    # --------------------------------------------------

    def _draw_plus_box(
        self,
        frame,
        r: Rect,
        label: str = "+",
    ):
        if r[2] <= 0 or r[3] <= 0:
            return

        hovered = _inside(r, *self.mouse)

        fill = BLUE if hovered else (70, 70, 70)

        cv2.rectangle(
            frame,
            (r[0], r[1]),
            (r[0] + r[2] - 1, r[1] + r[3] - 1),
            fill,
            -1,
        )

        cv2.rectangle(
            frame,
            (r[0], r[1]),
            (r[0] + r[2] - 1, r[1] + r[3] - 1),
            WHITE if hovered else GRAY,
            1,
        )

        self._label(frame, label, r)

    # --------------------------------------------------
    # 반투명 좌우 화살표
    # --------------------------------------------------

    def _draw_translucent_arrow(
        self,
        frame,
        r: Rect,
        direction: str,
        hovered: bool,
    ):
        if r[2] <= 0 or r[3] <= 0:
            return

        overlay = frame.copy()

        fill = (
            (110, 110, 110)
            if hovered
            else (45, 45, 45)
        )

        cv2.rectangle(
            overlay,
            (r[0], r[1]),
            (r[0] + r[2] - 1, r[1] + r[3] - 1),
            fill,
            -1,
        )

        alpha = 0.65 if hovered else 0.35

        cv2.addWeighted(
            overlay,
            alpha,
            frame,
            1.0 - alpha,
            0,
            frame,
        )

        color = WHITE if hovered else GRAY

        cx = r[0] + r[2] // 2
        cy = r[1] + r[3] // 2

        # 화살표를 선으로 그림
        if direction == "left":
            pts = [
                (cx + 5, cy - 9),
                (cx - 5, cy),
                (cx + 5, cy + 9),
            ]
        else:
            pts = [
                (cx - 5, cy - 9),
                (cx + 5, cy),
                (cx - 5, cy + 9),
            ]

        cv2.polylines(
            frame,
            [__import__("numpy").array(pts, dtype="int32")],
            False,
            color,
            2,
            cv2.LINE_AA,
        )

    # --------------------------------------------------
    # 음표 띠
    # --------------------------------------------------

    def _draw_notes(self, frame, w):
        notes = self.engine.notes
        playing = self.engine.playing_index()

        self._note_rects = []
        self._option_rects = []
        self._visible_indices = []

        self.add_end_rect = (0, 0, 0, 0)
        self.add_after_rect = (0, 0, 0, 0)

        self.left_arrow_rect = (0, 0, 0, 0)
        self.right_arrow_rect = (0, 0, 0, 0)

        if not notes:
            self.scroll_offset = 0.0
            self.max_scroll = 0.0
            self.hover = None

            self.add_end_rect = (
                20,
                self.strip_y,
                self.box_h,
                self.box_h,
            )

            self._draw_plus_box(
                frame,
                self.add_end_rect,
            )
            return

        margin = 20
        arrow_w = 28
        arrow_gap = 4
        end_btn_w = self.box_h

        # 전체 음표가 차지하는 시간 계산
        total_ms = max(
            n.start_ms + n.duration_ms
            for n in notes
        )

        content_width = total_ms * self.pixels_per_ms

        full_width = w - margin * 2

        scrollable = content_width > full_width

        if scrollable:
            self._content_left = (
                margin + arrow_w + arrow_gap
            )

            self._content_right = (
                w - margin - arrow_w - arrow_gap
            )
        else:
            self._content_left = margin
            self._content_right = w - margin

        self._viewport_width = max(
            1,
            self._content_right - self._content_left,
        )

        self.max_scroll = max(
            0.0,
            content_width - self._viewport_width,
        )

        self.scroll_offset = max(
            0.0,
            min(self.scroll_offset, self.max_scroll),
        )
        # ----------------------------------------
        # 재생 중인 음표를 따라가는 자동 타임라인
        # ----------------------------------------

        if playing is not None and 0 <= playing < len(notes):

            current_note = notes[playing]

            # 현재 재생 음표의 화면상 중심 위치 계산
            note_center = (
                current_note.start_ms * self.pixels_per_ms
                + self._calc_note_width(current_note.duration_ms) / 2
            )

            # 현재 음표를 화면 너비의 약 55% 지점에 배치
            target_scroll = (
                note_center - self._viewport_width * 0.55
            )

            # 타임라인 이동 가능 범위 제한
            target_scroll = max(
                0.0,
                min(target_scroll, self.max_scroll),
            )

            # 한 번에 튀지 않도록 부드럽게 이동
            smooth_speed = 0.18

            self.scroll_offset += (
                target_scroll - self.scroll_offset
            ) * smooth_speed

            # 아주 작은 오차는 제거
            if abs(target_scroll - self.scroll_offset) < 0.5:
                self.scroll_offset = target_scroll

        # 화살표를 보여줄 조건
        strip_zone = (
            margin,
            self.strip_y - 8,
            w - margin * 2,
            self.box_h + 16,
        )

        near_strip = _inside(
            strip_zone,
            *self.mouse,
        )

        show_nav = (
            scrollable
            and (
                near_strip
                or self._dragging_strip
            )
        )

        # 화면에 표시할 음표 계산
        new_hover = None

        for idx, n in enumerate(notes):
            x1 = int(
                round(
                    self._content_left
                    + n.start_ms * self.pixels_per_ms
                    - self.scroll_offset
                )
            )

            bw = self._calc_note_width(n.duration_ms)
            x2 = x1 + bw

            # 화면 밖 음표 제외
            visible_x1 = max(
                self._content_left,
                x1,
            )

            visible_x2 = min(
                self._content_right,
                x2,
            )

            if visible_x2 <= visible_x1:
                continue

            r = (
                visible_x1,
                self.strip_y,
                visible_x2 - visible_x1,
                self.box_h,
            )

            self._visible_indices.append(idx)
            self._note_rects.append(r)

            if _inside(r, *self.mouse):
                new_hover = idx

        # 끈끈한 hover: 팝업 근처면 유지, 벗어나도 잠깐 유지
        self.hover = self._update_hover(new_hover)

        # 음표 그리기
        for idx, r in zip(
            self._visible_indices,
            self._note_rects,
        ):
            n = notes[idx]

            fill = DARK

            if idx == playing:
                fill = GREEN
            elif n.selected is not None:
                fill = BLUE

            cv2.rectangle(
                frame,
                (r[0], r[1]),
                (
                    r[0] + r[2] - 1,
                    r[1] + r[3] - 1,
                ),
                fill,
                -1,
            )

            border = (
                YELLOW
                if n.uncertain
                else GRAY
            )

            cv2.rectangle(
                frame,
                (r[0], r[1]),
                (
                    r[0] + r[2] - 1,
                    r[1] + r[3] - 1,
                ),
                border,
                2 if idx == self.hover else 1,
            )

            # 너무 좁은 박스에는 글자를 표시하지 않음
            if r[2] >= 34:
                self._label(frame, n.name, r)

        # 좌우 화살표
        if show_nav:
            if self.scroll_offset > 0:
                self.left_arrow_rect = (
                    margin,
                    self.strip_y,
                    arrow_w,
                    self.box_h,
                )

                self._draw_translucent_arrow(
                    frame,
                    self.left_arrow_rect,
                    "left",
                    _inside(
                        self.left_arrow_rect,
                        *self.mouse,
                    ),
                )

            if self.scroll_offset < self.max_scroll:
                self.right_arrow_rect = (
                    w - margin - arrow_w,
                    self.strip_y,
                    arrow_w,
                    self.box_h,
                )

                self._draw_translucent_arrow(
                    frame,
                    self.right_arrow_rect,
                    "right",
                    _inside(
                        self.right_arrow_rect,
                        *self.mouse,
                    ),
                )

        # 마지막 음표 뒤에 '+' 버튼 표시
        last = notes[-1]

        last_end_x = int(
            round(
                self._content_left
                + (last.start_ms + last.duration_ms)
                * self.pixels_per_ms
                - self.scroll_offset
            )
        )

        plus_x = last_end_x + 2

        if (
            last_end_x <= self._content_right
            and plus_x + end_btn_w <= self._content_right
        ):
            self.add_end_rect = (
                plus_x,
                self.strip_y,
                end_btn_w,
                self.box_h,
            )

            self._draw_plus_box(
                frame,
                self.add_end_rect,
            )

        # 호버한 음표 바로 뒤에 '+' 및 후보 팝업
        if (
            self.hover is not None
            and self.hover in self._visible_indices
        ):
            candidate = self._calc_after_rect(
                self.hover
            )

            if (
                candidate[2] > 0
                and candidate[0] + candidate[2]
                <= self._content_right
            ):
                self.add_after_rect = candidate

                self._draw_plus_box(
                    frame,
                    self.add_after_rect,
                )

                self._draw_options(
                    frame,
                    self.hover,
                )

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

        return (
            r[0] + r[2] + 2,
            r[1],
            sw,
            sh,
        )

    # --------------------------------------------------
    # 후보 음표 위치
    # --------------------------------------------------

    def _option_rects_for(
        self,
        i: int,
    ) -> List[Tuple[Rect, int, int]]:
        if i not in self._visible_indices:
            return []

        r = self._note_rects[
            self._vis_pos(i)
        ]

        opts = sorted(
            self.engine.options(i),
            reverse=True,
        )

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
        self._option_rects = (
            self._option_rects_for(i)
        )

        n = self.engine.notes[i]

        for rr, _, midi in self._option_rects:
            chosen = midi == n.final_midi

            fill = (
                BLUE
                if chosen
                else (70, 70, 70)
            )

            cv2.rectangle(
                frame,
                (rr[0], rr[1]),
                (
                    rr[0] + rr[2] - 1,
                    rr[1] + rr[3] - 1,
                ),
                fill,
                -1,
            )

            cv2.rectangle(
                frame,
                (rr[0], rr[1]),
                (
                    rr[0] + rr[2] - 1,
                    rr[1] + rr[3] - 1,
                ),
                WHITE if _inside(
                    rr,
                    *self.mouse,
                ) else GRAY,
                1,
            )

            tag = (
                midi_to_name(midi)
                + ("*" if midi == n.midi else "")
            )

            self._label(frame, tag, rr)

    # --------------------------------------------------
    # 글자
    # --------------------------------------------------

    def _label(self, frame, text: str, r: Rect):
        scale = 0.5 if r[2] >= 40 else 0.4

        (tw, th), _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            1,
        )

        cv2.putText(
            frame,
            text,
            (
                r[0] + (r[2] - tw) // 2,
                r[1] + (r[3] + th) // 2,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            WHITE,
            1,
            cv2.LINE_AA,
        )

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

            if not (_inside(self.add_end_rect, x, y) or _inside(self.add_after_rect, x, y)):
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

        # 휴지통 아이콘 클릭
        if _inside(self.delete_rect, x, y):
            if self.hover is not None and callable(self.on_delete):
                delete_index = self.hover
                self.hover = None
                self.on_delete(delete_index)
            return

        # 실행 취소 아이콘 클릭
        if _inside(self.undo_rect, x, y):
            if self.on_undo:
                self.on_undo()
                self.hover = None
            return

        # 왼쪽 화살표
        if _inside(self.left_arrow_rect, x, y):
            self.scroll_offset = max(
                0.0,
                self.scroll_offset
                - self._viewport_width * 0.8,
            )

            self.hover = None
            return

        # 오른쪽 화살표
        if _inside(self.right_arrow_rect, x, y):
            self.scroll_offset = min(
                self.max_scroll,
                self.scroll_offset
                + self._viewport_width * 0.8,
            )

            self.hover = None
            return

        # 호버한 음표 바로 뒤에 '+' 클릭
        if (
            self.hover is not None
            and _inside(self.add_after_rect, x, y)
        ):
            pos = self.hover + 1
            if self.plus_menu_pos == pos and self._plus_menu_kind == "after":
                self.close_plus_menu()          # 같은 '+' 다시 클릭 → 닫기
            else:
                self.open_plus_menu(pos, "after")
            return

        # 마지막 음표 뒤에 '+' 클릭
        if _inside(self.add_end_rect, x, y):
            pos = len(self.engine.notes)
            self.hover = None
            if self.plus_menu_pos == pos and self._plus_menu_kind == "end":
                self.close_plus_menu()
            else:
                self.open_plus_menu(pos, "end")
            return

        # 후보 음표 선택
        for rr, idx, midi in self._option_rects:
            if _inside(rr, x, y):
                self.engine.select(idx, midi)
                return

        # 음표 클릭 → 해당 음표 미리듣기
        for idx, r in zip(
            self._visible_indices,
            self._note_rects,
        ):
            if _inside(r, x, y):
                note = self.engine.notes[idx]

                self.engine.play_note(
                    note.final_midi,
                    note.duration_ms,
                )
                # 커서: 이 음표 뒤에 연주한 음이 들어간다. 같은 음표를 다시 클릭하면 해제
                self.cursor = None if self.cursor == idx else idx
                self.engine.message = (
                    f"Play the instrument -> notes go after #{idx + 1}  (click again to cancel)"
                    if self.cursor is not None else "Insert cursor off"
                )
                return
    # --------------------------------------------------
    # 눈 아이콘(띠 보이기/숨기기) · 연주 삽입 커서
    # --------------------------------------------------

    def _draw_eye(self, frame, h):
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

    def _draw_cursor(self, frame):
        if self.cursor is None:
            return
        if self.cursor >= len(self.engine.notes):
            self.cursor = None
            return
        if self.cursor not in self._visible_indices:
            return
        r = self._note_rects[self._vis_pos(self.cursor)]
        x = r[0] + r[2]
        cv2.line(frame, (x, r[1] - 4), (x, r[1] + r[3] + 4), ORANGE, 3, cv2.LINE_AA)
        cv2.putText(frame, "PLAY", (x - 14, r[1] + r[3] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, ORANGE, 1, cv2.LINE_AA)

    # --------------------------------------------------
    # 끈끈한 hover: 살짝 벗어나도 팝업 유지
    # --------------------------------------------------

    def _update_hover(self, new_hover: Optional[int]) -> Optional[int]:
        if self.plus_menu_pos is not None and self._plus_menu_kind == "after" and self.hover is not None:
            return self.hover                       # 메뉴가 열려 있으면 고정
        if new_hover is not None:
            self._hover_left_at = None
            return new_hover
        if self.hover is None or self.hover not in self._visible_indices:
            return None
        if self._hover_zone and _inside(_grow(self._hover_zone, HOVER_PAD), *self.mouse):
            self._hover_left_at = None              # 팝업·+·휴지통 근처 → 유지
            return self.hover
        now = time.perf_counter()
        if self._hover_left_at is None:
            self._hover_left_at = now
        if now - self._hover_left_at < HOVER_GRACE_SEC:
            return self.hover                       # 잠깐 벗어남 → 유지
        self._hover_left_at = None
        return None

    def _build_hover_zone(self) -> Optional[Rect]:
        rects: List[Rect] = []
        if self.hover is not None and self.hover in self._visible_indices:
            rects.append(self._note_rects[self._vis_pos(self.hover)])
        rects += [r for r, _, _ in self._option_rects]
        rects += [self.add_after_rect, self.delete_rect, self.menu_hum_rect, self.menu_text_rect]
        rects = [r for r in rects if r[2] > 0 and r[3] > 0]
        if not rects:
            return None
        x1 = min(r[0] for r in rects)
        y1 = min(r[1] for r in rects)
        x2 = max(r[0] + r[2] for r in rects)
        y2 = max(r[1] + r[3] for r in rects)
        return (x1, y1, x2 - x1, y2 - y1)

    # --------------------------------------------------
    # '+' 메뉴: [마이크] [T]  + "Enter: C4"
    # --------------------------------------------------

    def open_plus_menu(self, pos: int, kind: str) -> None:
        self.plus_menu_pos, self._plus_menu_kind = pos, kind

    def close_plus_menu(self) -> None:
        self.plus_menu_pos = None
        self.menu_hum_rect = self.menu_text_rect = (0, 0, 0, 0)

    def enter_pressed(self) -> bool:
        """메뉴가 열린 채 Enter → 기본 도(C4) 삽입 후 방향키로 조절. 처리했으면 True."""
        if self.plus_menu_pos is None:
            return False
        pos = self.plus_menu_pos
        self.close_plus_menu()
        self.hover = None
        if callable(self.on_add_pick):
            self.on_add_pick(pos)
        return True

    def _draw_plus_menu(self, frame, w):
        if self.plus_menu_pos is None or self.engine.state != READY:
            self.menu_hum_rect = self.menu_text_rect = (0, 0, 0, 0)
            return
        anchor = self.add_end_rect if self._plus_menu_kind == "end" else self.add_after_rect
        if anchor[2] <= 0:                          # 스크롤로 '+'가 안 보이면 메뉴도 숨김
            self.menu_hum_rect = self.menu_text_rect = (0, 0, 0, 0)
            return
        ax, ay, aw, ah = anchor
        size, gap = self.box_h, 4
        x = ax + aw + gap                           # '+' 오른쪽에 가로로 [마이크][T]
        if x + size * 2 + gap > w - 10:
            x = ax - gap - size * 2 - gap
        self.menu_hum_rect = (x, ay, size, size)
        self.menu_text_rect = (x + size + gap, ay, size, size)
        self._draw_icon_box(frame, self.menu_hum_rect, "mic")
        self._draw_icon_box(frame, self.menu_text_rect, "text")
        cv2.putText(frame, "Enter: C4", (x, ay + size + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, YELLOW, 1, cv2.LINE_AA)

    def _draw_icon_box(self, frame, r: Rect, kind: str):
        hovered = _inside(r, *self.mouse)
        x, y, bw, bh = r
        cv2.rectangle(frame, (x, y), (x + bw - 1, y + bh - 1), BLUE if hovered else (70, 70, 70), -1)
        cv2.rectangle(frame, (x, y), (x + bw - 1, y + bh - 1), WHITE if hovered else GRAY, 1)
        cx, cy = x + bw // 2, y + bh // 2
        if kind == "mic":
            cv2.rectangle(frame, (cx - 4, cy - 10), (cx + 4, cy + 2), WHITE, -1, cv2.LINE_AA)
            cv2.ellipse(frame, (cx, cy + 2), (7, 7), 0, 0, 180, WHITE, 1, cv2.LINE_AA)
            cv2.line(frame, (cx, cy + 9), (cx, cy + 13), WHITE, 1, cv2.LINE_AA)
        else:
            cv2.line(frame, (cx - 7, cy - 8), (cx + 7, cy - 8), WHITE, 2, cv2.LINE_AA)
            cv2.line(frame, (cx, cy - 8), (cx, cy + 10), WHITE, 2, cv2.LINE_AA)

    def _draw_edit_buttons(self, frame, w, h):
        # --------------------------------
        # 휴지통: 호버한 음표의 '+' 버튼 바로 아래
        # 기존 '+' 버튼과 같은 크기와 색상 사용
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

            cv2.rectangle(
                frame,
                (x, y),
                (x + size_w - 1, y + size_h - 1),
                fill,
                -1,
            )
            cv2.rectangle(
                frame,
                (x, y),
                (x + size_w - 1, y + size_h - 1),
                border,
                1,
            )

            # 작은 휴지통 선 아이콘
            icon_color = WHITE
            cx = x + size_w // 2
            top = y + 5
            left = cx - 4
            right = cx + 4

            cv2.line(
                frame, (left - 2, top + 1), (right + 2, top + 1),
                icon_color, 1, cv2.LINE_AA
            )
            cv2.line(
                frame, (cx - 2, top - 1), (cx + 2, top - 1),
                icon_color, 1, cv2.LINE_AA
            )
            cv2.line(
                frame, (left, top + 3), (left + 1, y + size_h - 5),
                icon_color, 1, cv2.LINE_AA
            )
            cv2.line(
                frame, (right, top + 3), (right - 1, y + size_h - 5),
                icon_color, 1, cv2.LINE_AA
            )
            cv2.line(
                frame,
                (left + 1, y + size_h - 5),
                (right - 1, y + size_h - 5),
                icon_color, 1, cv2.LINE_AA
            )

        # --------------------------------
        # 되돌리기: 기존처럼 화면 오른쪽 아래 고정
        # --------------------------------
        size = 36
        x = w - 20 - size
        y = h - 54

        self.undo_rect = (x, y, size, size)

        hovered = _inside(self.undo_rect, *self.mouse)
        fill = (85, 85, 85) if hovered else DARK
        border = WHITE if hovered else GRAY

        cv2.rectangle(
            frame,
            (x, y),
            (x + size - 1, y + size - 1),
            fill,
            -1,
        )
        cv2.rectangle(
            frame,
            (x, y),
            (x + size - 1, y + size - 1),
            border,
            1,
        )

        # 되돌리기 화살표
        cv2.putText(
            frame,
            "↶",
            (x + 5, y + 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            WHITE,
            2,
            cv2.LINE_AA,
        )
