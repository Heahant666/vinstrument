"""공통 UI 테마: 다크 글래스(반투명 차콜) 패널 · 둥근 버튼 · 선 아이콘 · 음이름/옥타브 색.

색은 모두 BGR. 강한 원색 대신 차콜 + 딥 레드(녹음) + 청록/소프트 블루(선택·재생) 포인트만 쓴다.
음이름 색(NOTE_PC_COLORS)은 하프 현 색과 같고, 피아노 건반 라벨에도 그대로 쓴다.
"""
import time

import cv2
import numpy as np

# ---------- 색 ----------
CHARCOAL = (34, 34, 34)            # #222222
GLASS_ALPHA = 0.75
PANEL_BORDER = (78, 78, 78)
BUTTON_FILL = (46, 46, 46)
HOVER_FILL = (62, 62, 62)
TEXT = (232, 232, 232)
MUTED = (155, 155, 155)
FAINT = (100, 100, 100)
DEEP_RED = (52, 44, 176)
DEEP_RED_BRIGHT = (72, 66, 224)
TEAL = (170, 186, 64)
TEAL_DARK = (104, 116, 40)
SOFT_BLUE = (236, 182, 112)
SOFT_BLUE_DARK = (150, 112, 64)
LAVENDER = (206, 152, 172)
AMBER = (74, 166, 214)

# ---------- 음이름 · 옥타브 색 (하프 현 · 피아노 건반 공통) ----------
NOTE_PC_COLORS = {
    0: (90, 90, 200),      # C  (옥타브 시작, 붉은 계열)
    2: (215, 215, 215),    # D
    4: (150, 210, 215),    # E
    5: (200, 150, 95),     # F  (푸른 계열)
    7: (150, 205, 150),    # G
    9: (210, 190, 140),    # A
    11: (200, 150, 190),   # B
}

# 옥타브 0 ~ 8: 낮은 음 = 짙은 보라/남색 → 중간 = 청록/초록 → 높은 음 = 호박/산호
OCTAVE_COLORS = [
    (122, 86, 128),    # 0
    (150, 100, 110),   # 1
    (170, 130, 90),    # 2
    (170, 160, 80),    # 3
    (140, 175, 95),    # 4
    (95, 175, 160),    # 5
    (80, 150, 200),    # 6
    (90, 115, 200),    # 7
    (100, 95, 180),    # 8
]

FONT = cv2.FONT_HERSHEY_SIMPLEX
LINE = cv2.LINE_AA

# ---------- 화면 구역 ----------
SIDE_MARGIN = 8
TOP_MARGIN = 8
TOP_BAR_H = 76                     # 상단 음 띠 바 높이
BAR_BOTTOM = TOP_MARGIN + TOP_BAR_H
MAIN_TOP = BAR_BOTTOM + 8          # 악기 메인 영역 시작
STATUS_H = 24                      # 하단 상태 한 줄


def inside(rect, x, y) -> bool:
    """rect = (x, y, w, h)"""
    return (rect[2] > 0 and rect[3] > 0
            and rect[0] <= x < rect[0] + rect[2]
            and rect[1] <= y < rect[1] + rect[3])


def blink(period: float = 1.0) -> bool:
    return (time.perf_counter() % period) < period / 2


# ---------- 색 계산 ----------
def mix(a, b, t: float):
    """a → b 로 t(0~1)만큼 섞은 색"""
    return tuple(int(round(a[i] * (1.0 - t) + b[i] * t)) for i in range(3))


def octave_of(midi: int) -> int:
    return int(midi) // 12 - 1


def note_color(midi: int):
    """음이름 색. 반음(검은 건반)은 양옆 흰 건반 음 색의 중간."""
    pc = int(midi) % 12
    if pc in NOTE_PC_COLORS:
        return NOTE_PC_COLORS[pc]
    return mix(NOTE_PC_COLORS[(pc - 1) % 12], NOTE_PC_COLORS[(pc + 1) % 12], 0.5)


def octave_color(midi: int):
    o = max(0, min(len(OCTAVE_COLORS) - 1, octave_of(midi)))
    return OCTAVE_COLORS[o]


def luminance(c) -> float:
    return 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2]


def contrast_text(c):
    """배경색 위에서 잘 읽히는 글자색 (밝은 배경 → 짙은 글자)"""
    return (34, 34, 34) if luminance(c) > 150 else (245, 245, 245)


# ---------- 도형 ----------
def rounded_rect(img, p1, p2, r, color, thickness=-1):
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    if x2 < x1 or y2 < y1:
        return
    r = int(max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    if r == 0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, LINE)
        return
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for c in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, c, r, color, -1, LINE)
    else:
        t = thickness
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, t, LINE)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, t, LINE)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, t, LINE)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, t, LINE)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, t, LINE)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, t, LINE)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, t, LINE)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, t, LINE)


def glass(img, box, radius=12, alpha=GLASS_ALPHA, color=CHARCOAL, border=PANEL_BORDER):
    """반투명 둥근 패널. box = (x1, y1, x2, y2)"""
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = img.shape[:2]
    cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return
    roi = img[cy1:cy2, cx1:cx2]
    ov = roi.copy()
    rounded_rect(ov, (x1 - cx1, y1 - cy1), (x2 - cx1 - 1, y2 - cy1 - 1), radius, color, -1)
    cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0, dst=roi)
    if border is not None:
        rounded_rect(img, (x1, y1), (x2 - 1, y2 - 1), radius, border, 1)


def glass_circle(img, center, r, alpha=GLASS_ALPHA, color=CHARCOAL):
    cx, cy, r = int(center[0]), int(center[1]), int(r)
    h, w = img.shape[:2]
    x1, y1 = max(0, cx - r - 1), max(0, cy - r - 1)
    x2, y2 = min(w, cx + r + 2), min(h, cy + r + 2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    ov = roi.copy()
    cv2.circle(ov, (cx - x1, cy - y1), r, color, -1, LINE)
    cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0, dst=roi)


# ---------- 글자 ----------
def text(img, s, org, scale=0.45, color=TEXT, thickness=1):
    cv2.putText(img, str(s), (int(org[0]), int(org[1])), FONT, scale, color, thickness, LINE)


def text_size(s, scale=0.45, thickness=1):
    (tw, th), _ = cv2.getTextSize(str(s), FONT, scale, thickness)
    return tw, th


def text_center(img, s, rect, scale=0.45, color=TEXT, thickness=1):
    tw, th = text_size(s, scale, thickness)
    x, y, w, h = rect
    text(img, s, (x + (w - tw) // 2, y + (h + th) // 2), scale, color, thickness)


def fit_text(s, max_w, scale=0.45):
    s = str(s)
    if text_size(s, scale)[0] <= max_w:
        return s
    while s and text_size(s + "...", scale)[0] > max_w:
        s = s[:-1]
    return s + "..."


# ---------- 선 아이콘 ----------
def draw_icon(img, kind, center, s=9, color=TEXT, slash=False, filled=False):
    cx, cy, s = int(center[0]), int(center[1]), int(s)

    if kind == "trash":
        cv2.line(img, (cx - s, cy - s + 3), (cx + s, cy - s + 3), color, 1, LINE)
        cv2.line(img, (cx - 3, cy - s), (cx + 3, cy - s), color, 1, LINE)
        cv2.line(img, (cx - 3, cy - s), (cx - 3, cy - s + 3), color, 1, LINE)
        cv2.line(img, (cx + 3, cy - s), (cx + 3, cy - s + 3), color, 1, LINE)
        pts = np.array([(cx - s + 2, cy - s + 5), (cx - s + 4, cy + s),
                        (cx + s - 4, cy + s), (cx + s - 2, cy - s + 5)], np.int32)
        cv2.polylines(img, [pts], False, color, 1, LINE)
        for dx in (-3, 0, 3):
            cv2.line(img, (cx + dx, cy - s + 8), (cx + dx, cy + s - 3), color, 1, LINE)

    elif kind == "undo":
        r = s - 1
        cv2.ellipse(img, (cx + 1, cy + 1), (r, r), 0, 190, 420, color, 1, LINE)
        sx, sy = cx + 1 - r, cy + 1 - int(r * 0.17)
        cv2.line(img, (sx, sy + 3), (sx - 4, sy - 2), color, 1, LINE)
        cv2.line(img, (sx, sy + 3), (sx + 4, sy - 2), color, 1, LINE)

    elif kind == "eye":
        cv2.ellipse(img, (cx, cy), (s, max(3, int(s * 0.6))), 0, 0, 360, color, 1, LINE)
        cv2.circle(img, (cx, cy), max(2, s // 3), color, -1, LINE)
        if slash:
            cv2.line(img, (cx - s, cy + s - 2), (cx + s, cy - s + 2), CHARCOAL, 4, LINE)
            cv2.line(img, (cx - s, cy + s - 2), (cx + s, cy - s + 2), color, 1, LINE)

    elif kind == "menu":
        d = max(4, int(s * 0.6))
        for dy in (-d, 0, d):
            cv2.line(img, (cx - s, cy + dy), (cx + s, cy + dy), color, 2, LINE)

    elif kind == "mic":
        rounded_rect(img, (cx - 3, cy - s), (cx + 3, cy + 1), 3, color, -1)
        cv2.ellipse(img, (cx, cy - 1), (s - 3, s - 3), 0, 0, 180, color, 1, LINE)
        cv2.line(img, (cx, cy + s - 4), (cx, cy + s), color, 1, LINE)
        cv2.line(img, (cx - 4, cy + s), (cx + 4, cy + s), color, 1, LINE)

    elif kind == "text":
        rounded_rect(img, (cx - s - 2, cy - s + 3), (cx + s + 2, cy + s - 3), 3, color, 1)
        for yy in (cy - 3, cy):
            for xx in range(cx - s + 2, cx + s - 1, 4):
                cv2.rectangle(img, (xx, yy), (xx + 1, yy + 1), color, -1)
        cv2.line(img, (cx - s + 4, cy + 3), (cx + s - 4, cy + 3), color, 1, LINE)

    elif kind == "keys":
        x1, y1, x2, y2 = cx - s, cy - s + 2, cx + s, cy + s - 2
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, LINE)
        for k in (1, 2):
            xk = x1 + (x2 - x1) * k // 3
            cv2.line(img, (xk, y1), (xk, y2), color, 1, LINE)
            cv2.rectangle(img, (xk - 2, y1), (xk + 2, (y1 + y2) // 2), color, -1)

    elif kind == "side":
        cv2.arrowedLine(img, (cx - s, cy - 4), (cx + s, cy - 4), color, 1, LINE, tipLength=0.3)
        cv2.arrowedLine(img, (cx + s, cy + 4), (cx - s, cy + 4), color, 1, LINE, tipLength=0.3)

    elif kind == "lock":
        bw = s - 2
        if filled:
            rounded_rect(img, (cx - bw, cy - 1), (cx + bw, cy + s), 2, color, -1)
        else:
            rounded_rect(img, (cx - bw, cy - 1), (cx + bw, cy + s), 2, color, 1)
        sr = max(3, bw - 3)
        if filled:
            cv2.ellipse(img, (cx, cy - 1), (sr, sr + 1), 0, 180, 360, color, 1, LINE)
        else:
            cv2.ellipse(img, (cx + 3, cy - 4), (sr, sr + 1), 0, 180, 340, color, 1, LINE)

    elif kind in ("chev_left", "chev_right"):
        h2 = s // 2
        if kind == "chev_left":
            pts = [(cx + h2, cy - s), (cx - h2, cy), (cx + h2, cy + s)]
        else:
            pts = [(cx - h2, cy - s), (cx + h2, cy), (cx - h2, cy + s)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, color, 2, LINE)

    elif kind == "plus":
        cv2.line(img, (cx - s, cy), (cx + s, cy), color, 1, LINE)
        cv2.line(img, (cx, cy - s), (cx, cy + s), color, 1, LINE)


# ---------- 버튼 ----------
def square_button(img, rect, kind, hovered=False, active=False, disabled=False,
                  accent=SOFT_BLUE, slash=False, icon_size=9):
    x, y, w, h = rect
    if w <= 0 or h <= 0:
        return
    fill = HOVER_FILL if (hovered and not disabled) else BUTTON_FILL
    rounded_rect(img, (x, y), (x + w - 1, y + h - 1), 8, fill, -1)
    if active:
        border, th = accent, 2
    elif hovered and not disabled:
        border, th = SOFT_BLUE, 1
    else:
        border, th = PANEL_BORDER, 1
    rounded_rect(img, (x, y), (x + w - 1, y + h - 1), 8, border, th)
    color = FAINT if disabled else (accent if active else TEXT)
    draw_icon(img, kind, (x + w // 2, y + h // 2), icon_size, color, slash=slash)


def circle_button(img, center, r, kind, hovered=False, active=False, disabled=False,
                  accent=SOFT_BLUE, badge=None, filled_icon=False):
    cx, cy = int(center[0]), int(center[1])
    glass_circle(img, (cx, cy), r, 0.85, HOVER_FILL if (hovered and not disabled) else (44, 44, 44))
    if active:
        border, th = accent, 2
    elif hovered and not disabled:
        border, th = SOFT_BLUE, 1
    else:
        border, th = PANEL_BORDER, 1
    cv2.circle(img, (cx, cy), int(r), border, th, LINE)
    color = FAINT if disabled else (accent if active else TEXT)
    s = max(6, int(r * 0.5))
    draw_icon(img, kind, (cx, cy - (3 if badge else 0)), s, color, filled=filled_icon)
    if badge:
        tw, th2 = text_size(badge, 0.3)
        text(img, badge, (cx - tw // 2, cy + int(r) - 5), 0.3, accent if active else MUTED)


def rec_button(img, center, r, hovered=False, recording=False):
    cx, cy = int(center[0]), int(center[1])
    glass_circle(img, (cx, cy), r, 0.85, HOVER_FILL if hovered else (44, 44, 44))
    if recording:
        cv2.circle(img, (cx, cy), int(r), DEEP_RED_BRIGHT, 2, LINE)
        col = DEEP_RED_BRIGHT if blink(1.0) else DEEP_RED
    else:
        cv2.circle(img, (cx, cy), int(r), SOFT_BLUE if hovered else PANEL_BORDER, 1, LINE)
        col = DEEP_RED
    cv2.circle(img, (cx, cy), max(4, int(r) - 6), col, -1, LINE)
