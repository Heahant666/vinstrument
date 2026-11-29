import cv2

WHITE = (255, 255, 255)
GRAY = (160, 160, 160)
DARK = (40, 40, 40)

RED = (60, 60, 230)
GREEN = (80, 200, 80)
YELLOW = (0, 200, 255)
BLUE = (255, 170, 60)

def _inside(rect, x, y):
    rx, ry, rw, rh = rect

    return (
        rx <= x <= rx + rw
        and ry <= y <= ry + rh
    )

class NoteTimeline:

    def __init__(self):
        # 타임라인 노트 크기
        self.box_w = 56
        self.box_h = 40
        self.strip_y = 24

        # 시간에 따른 노트 너비 계산 설정
        self.pixels_per_ms = 0.20
        self.min_box_w = 24

        # 가로 스크롤 상태
        self.scroll_offset = 0
        self.max_scroll = 0

        # 타임라인 표시 영역
        self._content_left = 20
        self._content_right = 0
        self._viewport_width = 1

        # 화면에 표시되는 노트 정보
        self._visible_indices = []
        self._note_rects = []

        # 스크롤 버튼 영역
        self.left_arrow_rect = None
        self.right_arrow_rect = None

    def _calc_note_width(self, duration_ms: int) -> int:
        """음표 길이에 비례해 너비 계산. 긴 음표에 최대 너비 제한을 두지 않는다."""

        scaled = int(
            round(duration_ms * self.pixels_per_ms)
        )

        return max(self.min_box_w, scaled)

    def _label(self, frame, text: str, r):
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
    # 반투명 좌우 화살표
    # --------------------------------------------------

    def _draw_translucent_arrow(
        self,
        frame,
        r,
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
    # 음표 위치 계산
    # --------------------------------------------------

    def _vis_pos(self, idx: int) -> int:
        return self._visible_indices.index(idx)

   
    def draw(self, frame, notes, playing=None, mouse=(0, 0),
             dragging=False, hover=None):

        self.notes = notes
        self.playing = playing
        self.mouse = mouse
        self.dragging = dragging
        self.hover = hover

        self.left_arrow_rect = (0, 0, 0, 0)
        self.right_arrow_rect = (0, 0, 0, 0)

        self._visible_indices = []
        self._note_rects = []

        # 음표가 없는 경우
        if not self.notes:
            self.scroll_offset = 0.0
            self.max_scroll = 0.0
            return

        
        h, w = frame.shape[:2]

        # 1. 타임라인 표시 영역 계산
        self._prepare_layout(w)
        
        # 2. 타임라인 자동 스크롤
        if playing is not None:
            self._follow_playing_note()
        elif notes:
            self._follow_latest_note()

        # 3. 화면에 표시할 음표 위치 계산
        self._calculate_visible_notes()

        # 4. 음표 그리기
        self._draw_note_boxes(
            frame,
            DARK,
            GREEN,
            BLUE,
            YELLOW,
            GRAY,
        )

        # 5. 좌우 화살표 표시
        show_nav = self._should_show_navigation(w)
        self._draw_navigation(frame, w, show_nav)

    def _prepare_layout(self, w):
        margin = 20
        arrow_w = 28
        arrow_gap = 4

        if not self.notes:
            self.scroll_offset = 0.0
            self.max_scroll = 0.0
            self._content_left = margin
            self._content_right = w - margin
            self._viewport_width = w - margin * 2
            return False

        # 전체 음표가 차지하는 시간
        total_ms = max(
            n.start_ms + n.duration_ms
            for n in self.notes
        )

        content_width = total_ms * self.pixels_per_ms
        full_width = w - margin * 2

        scrollable = content_width > full_width

        if scrollable:
            self._content_left = margin + arrow_w + arrow_gap
            self._content_right = w - margin - arrow_w - arrow_gap
        else:
            self._content_left = margin
            self._content_right = w - margin

        self._viewport_width = max(
            1,
            self._content_right - self._content_left
        )

        self.max_scroll = max(
            0.0,
            content_width - self._viewport_width
        )

        self.scroll_offset = max(
            0.0,
            min(self.scroll_offset, self.max_scroll)
        )

        return scrollable

    def _follow_playing_note(self):
        if self.playing is None:
            return

        if not (0 <= self.playing < len(self.notes)):
            return

        current_note = self.notes[self.playing]

        # 현재 재생 음표의 화면상 중심 위치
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
            min(target_scroll, self.max_scroll)
        )

        # 부드럽게 이동
        smooth_speed = 0.18

        self.scroll_offset += (
            target_scroll - self.scroll_offset
        ) * smooth_speed

        # 아주 작은 오차 제거
        if abs(target_scroll - self.scroll_offset) < 0.5:
            self.scroll_offset = target_scroll

    def _follow_latest_note(self):
        if not self.notes:
            return

        current_note = self.notes[-1]

        note_center = (
            current_note.start_ms * self.pixels_per_ms
            + self._calc_note_width(current_note.duration_ms) / 2
        )

        target_scroll = (
            note_center - self._viewport_width * 0.55
        )

        target_scroll = max(
            0.0,
            min(target_scroll, self.max_scroll)
        )

        smooth_speed = 0.18

        self.scroll_offset += (
            target_scroll - self.scroll_offset
        ) * smooth_speed

        if abs(target_scroll - self.scroll_offset) < 0.5:
            self.scroll_offset = target_scroll

    def _calculate_visible_notes(self):
        self._visible_indices = []
        self._note_rects = []

        for idx, note in enumerate(self.notes):
            x1 = int(
                round(
                    self._content_left
                    + note.start_ms * self.pixels_per_ms
                    - self.scroll_offset
                )
            )

            note_width = self._calc_note_width(
                note.duration_ms
            )
            x2 = x1 + note_width

            # 화면 밖 음표 제외
            visible_x1 = max(self._content_left, x1)
            visible_x2 = min(self._content_right, x2)

            if visible_x2 <= visible_x1:
                continue

            rect = (
                visible_x1,
                self.strip_y,
                visible_x2 - visible_x1,
                self.box_h,
            )

            self._visible_indices.append(idx)
            self._note_rects.append(rect)

    def _draw_note_boxes(
        self,
        frame,
        dark,
        green,
        blue,
        yellow,
        gray,
    ):
        for idx, r in zip(
            self._visible_indices,
            self._note_rects,
        ):
            note = self.notes[idx]

            # 음표 배경색
            fill = dark

            if idx == self.playing:
                fill = green
            elif note.selected is not None:
                fill = blue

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

            # 음표 테두리
            border = yellow if note.uncertain else gray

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
                self._label(frame, note.name, r)

    def _draw_navigation(
        self,
        frame,
        w,
        show_nav,
    ):
        if not show_nav:
            return

        margin = 20
        arrow_w = 28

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

    def _should_show_navigation(self, w):
        margin = 20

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

        return (
            self.max_scroll > 0
            and (
                near_strip
                or self.dragging
            )
        )
