"""손가락 펴짐 / 구부림 판정 (MediaPipe 21점 핸드 랜드마크) — 느슨한 판정판.

curl 값: 0.0 = 완전히 펴짐, 1.0 = 완전히 구부림
  - 관절 굽힘 각도: 검지·중지·약지 = MCP(x MCP_WEIGHT) + PIP + DIP / 엄지 = MCP + IP
  - 끝 거리 비율: |TIP - 첫 관절| / (마디 길이 합). 펴면 1에 가깝고 구부리면 작아진다
  - 두 값을 ANGLE_WEIGHT로 섞고, 프레임 사이 떨림은 지수 평활(SMOOTH_ALPHA)로 줄인다
좌표는 hand_tracker가 주는 world(미터, 3D) → landmarks_3d → landmarks(픽셀 2D) 순으로 쓴다.

판정 (절대값 하나로 자르지 않는다)
  - baseline: 손가락마다 '편 상태' 기준값. 최근 BASE_WINDOW_SEC 동안의 최소 curl (상한 BASE_MAX,
    처음 BASE_WINDOW_SEC 동안은 BASE_DEFAULT도 후보) → 사람·카메라 각도마다 다른 '편 손가락 값'을 따라간다
  - bend = curl - baseline: 기준보다 얼마나 더 구부렸는지
  - bent(구부림): bend >= rel_on 또는 curl >= abs_on. 해제는 그 절반 아래로 내려가야 (히스테리시스)
  - curling: curl이 초당 curl_speed 이상 늘고 있음 (구부리는 동작 중)
  - can_play: bent 또는 curling, 또는 그 뒤 hold초 동안 (현을 지나는 순간의 흔들림으로 놓치지 않게)
민감도 프리셋(SENSITIVITY_PRESETS): easy / normal / strict / off(판정 끔 = 예전처럼 항상 연주)
새끼손가락은 TRACKED_FINGERS에 없으므로 계산하지 않는다.
"""
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Sequence, Tuple

FINGER_CHAINS = {
    "thumb": (1, 2, 3, 4),       # CMC, MCP, IP, TIP
    "index": (5, 6, 7, 8),       # MCP, PIP, DIP, TIP
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
WRIST = 0
TRACKED_FINGERS = ("thumb", "index", "middle", "ring")
EXCLUDED_FINGERS = ("pinky",)

ANGLE_RANGE = {"thumb": (15.0, 95.0), "finger": (25.0, 165.0)}   # (펴짐, 완전히 구부림) 굽힘 각도 합(도)
RATIO_RANGE = {"thumb": (0.97, 0.70), "finger": (0.95, 0.45)}    # (펴짐, 완전히 구부림) 끝 거리 비율
MCP_WEIGHT = 0.5
ANGLE_WEIGHT = 0.65

SMOOTH_ALPHA = 0.6           # curl 지수 평활 (클수록 빠르게 반응)
SPEED_ALPHA = 0.5            # curl 변화 속도 평활
STALE_SEC = 0.40             # 이보다 오래 안 보이면 curl·속도는 새로 시작 (baseline 기록은 유지)
FORGET_SEC = 20.0            # 이보다 오래 안 보이면 baseline 기록까지 지운다

BASE_WINDOW_SEC = 6.0        # baseline = 이 시간 동안의 최소 curl
BASE_DEFAULT = 0.10          # 처음 BASE_WINDOW_SEC 동안 baseline 후보 (편 손가락 평균값)
BASE_MAX = 0.22              # baseline 상한 (계속 구부리고 있어도 기준이 너무 올라가지 않게)
OFF_RATIO = 0.5              # 해제 문턱 = 켜짐 문턱 x OFF_RATIO
ABS_OFF_GAP = 0.08           # 절대 해제 문턱 = abs_on - ABS_OFF_GAP

SENSITIVITY_PRESETS = {
    #           기준보다 더 구부림   절대 curl      구부리는 속도(/s)   연주 가능 유지(초)
    "easy":   {"rel_on": 0.06, "abs_on": 0.18, "curl_speed": 0.5, "hold": 0.50},
    "normal": {"rel_on": 0.10, "abs_on": 0.30, "curl_speed": 0.7, "hold": 0.40},
    "strict": {"rel_on": 0.18, "abs_on": 0.45, "curl_speed": 1.1, "hold": 0.25},
    "off":    None,
}
SENSITIVITY_ORDER = ("easy", "normal", "strict", "off")
DEFAULT_SENSITIVITY = "normal"


def _p3(p) -> Tuple[float, float, float]:
    if len(p) >= 3:
        return float(p[0]), float(p[1]), float(p[2])
    return float(p[0]), float(p[1]), 0.0


def _sub(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _len(v) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _dist(a, b) -> float:
    return _len(_sub(a, b))


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _flex(a, b, c) -> float:
    """b 관절에서 꺾인 각도(도). 일직선 = 0, 완전히 접힘 = 180"""
    v1, v2 = _sub(b, a), _sub(c, b)
    n1, n2 = _len(v1), _len(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def finger_curl(points: Sequence, finger: str) -> Optional[float]:
    """21점 랜드마크에서 손가락 하나의 순간 curl(0~1). 계산할 수 없으면 None."""
    if finger not in FINGER_CHAINS or points is None or len(points) < 21:
        return None
    pts = [_p3(p) for p in points]
    a, b, c, d = (pts[i] for i in FINGER_CHAINS[finger])
    if finger == "thumb":
        angle = _flex(a, b, c) + _flex(b, c, d)
        key = "thumb"
    else:
        angle = MCP_WEIGHT * _flex(pts[WRIST], a, b) + _flex(a, b, c) + _flex(b, c, d)
        key = "finger"
    seg = _dist(a, b) + _dist(b, c) + _dist(c, d)
    if seg < 1e-9:
        return None
    ratio = _dist(a, d) / seg
    lo, hi = ANGLE_RANGE[key]
    straight, bent = RATIO_RANGE[key]
    angle_curl = _clamp01((angle - lo) / (hi - lo))
    ratio_curl = _clamp01((straight - ratio) / (straight - bent))
    return ANGLE_WEIGHT * angle_curl + (1.0 - ANGLE_WEIGHT) * ratio_curl


def hand_points(hand: dict):
    """hand_tracker 손 정보에서 판정에 쓸 좌표 목록 (world → landmarks_3d → landmarks)"""
    for key in ("world", "landmarks_3d", "landmarks"):
        pts = hand.get(key)
        if pts is not None and len(pts) >= 21:
            return pts
    return None


@dataclass
class FingerStatus:
    finger_id: Tuple[str, str]
    curl: float = 0.0            # 평활한 curl
    raw: float = 0.0             # 이번 프레임 순간 curl
    speed: float = 0.0           # curl 변화 속도(초당, + = 구부리는 중)
    baseline: float = BASE_DEFAULT
    bent: bool = False
    curling: bool = False
    created_t: float = 0.0
    last_t: float = 0.0
    play_t: float = -1e9         # 마지막으로 bent/curling 이었던 시각
    history: Deque[Tuple[float, float]] = field(default_factory=deque)

    @property
    def bend(self) -> float:
        return max(0.0, self.curl - self.baseline)

    def can_play(self, now: float, hold: float) -> bool:
        return self.bent or self.curling or (now - self.play_t) <= hold


class FingerStateTracker:
    def __init__(self, fingers=TRACKED_FINGERS, sensitivity: str = DEFAULT_SENSITIVITY):
        self.fingers = tuple(f for f in fingers if f not in EXCLUDED_FINGERS)
        self.states: Dict[Tuple[str, str], FingerStatus] = {}
        self.available = False       # 이번 프레임에 랜드마크가 있었는지 (없으면 판정 불가)
        self.sensitivity = DEFAULT_SENSITIVITY
        self.cfg = SENSITIVITY_PRESETS[DEFAULT_SENSITIVITY]
        self.set_sensitivity(sensitivity)

    # ---------- 민감도 ----------
    def set_sensitivity(self, name: str) -> str:
        if name not in SENSITIVITY_PRESETS:
            name = DEFAULT_SENSITIVITY
        self.sensitivity = name
        self.cfg = SENSITIVITY_PRESETS[name]
        return name

    def cycle_sensitivity(self) -> str:
        i = SENSITIVITY_ORDER.index(self.sensitivity) if self.sensitivity in SENSITIVITY_ORDER else 0
        return self.set_sensitivity(SENSITIVITY_ORDER[(i + 1) % len(SENSITIVITY_ORDER)])

    @property
    def gating(self) -> bool:
        return self.cfg is not None

    @property
    def hold(self) -> float:
        return self.cfg["hold"] if self.cfg else 0.0

    def on_level(self, st: FingerStatus) -> float:
        """이 손가락이 '구부림'이 되는 curl 값 (디버그 표시용)"""
        if not self.cfg:
            return 0.0
        return min(self.cfg["abs_on"], st.baseline + self.cfg["rel_on"])

    # ---------- 상태 ----------
    def reset(self) -> None:
        self.states.clear()
        self.available = False

    def get(self, finger_id) -> Optional[FingerStatus]:
        return self.states.get(finger_id)

    def _update_baseline(self, st: FingerStatus, now: float) -> None:
        st.history.append((now, st.curl))
        while st.history and now - st.history[0][0] > BASE_WINDOW_SEC:
            st.history.popleft()
        low = min(c for _, c in st.history)
        if now - st.created_t < BASE_WINDOW_SEC:
            low = min(low, BASE_DEFAULT)
        st.baseline = min(BASE_MAX, low)

    def _update_flags(self, st: FingerStatus, now: float) -> None:
        cfg = self.cfg
        if cfg is None:
            st.bent, st.curling = False, False
            return
        bend = st.curl - st.baseline
        on = bend >= cfg["rel_on"] or st.curl >= cfg["abs_on"]
        off = bend < cfg["rel_on"] * OFF_RATIO and st.curl < cfg["abs_on"] - ABS_OFF_GAP
        if not st.bent and on:
            st.bent = True
        elif st.bent and off:
            st.bent = False
        st.curling = st.speed >= cfg["curl_speed"]
        if st.bent or st.curling:
            st.play_t = now

    def update(self, hand_data, now: Optional[float] = None) -> Dict[Tuple[str, str], FingerStatus]:
        now = time.perf_counter() if now is None else now
        seen = set()
        any_points = False
        hands = hand_data.get("hands", []) if hand_data and hand_data.get("detected") else []

        for hand in hands:
            pts = hand_points(hand)
            if pts is None:
                continue
            any_points = True
            handed = hand.get("handedness", "Unknown")
            for finger in self.fingers:
                raw = finger_curl(pts, finger)
                if raw is None:
                    continue
                fid = (handed, finger)
                seen.add(fid)
                st = self.states.get(fid)
                if st is None or now - st.last_t > FORGET_SEC:
                    st = FingerStatus(fid, curl=raw, raw=raw, created_t=now, last_t=now)
                    self.states[fid] = st
                    self._update_baseline(st, now)
                    self._update_flags(st, now)
                    continue
                if now - st.last_t > STALE_SEC:
                    # 잠깐 사라졌다 다시 보임: 움직임 값만 새로, 편 상태 기준(baseline) 기록은 그대로
                    st.curl, st.raw, st.speed, st.last_t = raw, raw, 0.0, now
                    st.bent, st.curling, st.play_t = False, False, -1e9
                    self._update_baseline(st, now)
                    self._update_flags(st, now)
                    continue
                dt = max(1e-3, now - st.last_t)
                prev = st.curl
                st.raw = raw
                st.curl = prev + SMOOTH_ALPHA * (raw - prev)
                st.speed += SPEED_ALPHA * ((st.curl - prev) / dt - st.speed)
                st.last_t = now
                self._update_baseline(st, now)
                self._update_flags(st, now)

        for fid in list(self.states):
            if fid not in seen and now - self.states[fid].last_t > FORGET_SEC:
                del self.states[fid]
        self.available = any_points
        return {fid: st for fid, st in self.states.items() if fid in seen}
