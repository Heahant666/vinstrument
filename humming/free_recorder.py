"""자유 연주(건반 누름·현 튕김) 녹음기 — 허밍 엔진 쪽에서 직접 관리하는 단순 버전.

start() → add(midi) 를 연주할 때마다 → stop() 이 [{"midi","chord","start_ms","duration_ms"}, ...] 를 돌려준다.
CHORD_WINDOW_MS 안에 함께 들어온 음들은 하나의 화음으로 묶는다 (midi = 가장 낮은 음, chord = 나머지).
음 길이는 '다음 음(화음)이 시작될 때까지'(마지막은 400ms)로 정하고, 150~1500ms 로 제한한다.
"""
import time
from typing import Dict, List

MIN_DUR_MS, MAX_DUR_MS, LAST_DUR_MS = 150, 1500, 400
CHORD_WINDOW_MS = 80        # 첫 음부터 이 시간 안에 들어온 음은 같은 화음


class FreeRecorder:
    def __init__(self):
        self.is_recording = False
        self._t0 = 0.0
        self._events: List[tuple] = []          # (midi, 시작 ms)

    def start(self) -> None:
        self.is_recording = True
        self._t0 = time.perf_counter()
        self._events = []

    def add(self, midi: int) -> None:
        if self.is_recording:
            self._events.append((int(midi), int((time.perf_counter() - self._t0) * 1000)))

    @property
    def count(self) -> int:
        return len(self._events)

    @property
    def elapsed_sec(self) -> float:
        return time.perf_counter() - self._t0 if self.is_recording else 0.0

    def stop(self) -> List[Dict]:
        self.is_recording = False
        ev = sorted(self._events, key=lambda e: e[1])
        self._events = []
        if not ev:
            return []

        # 동시에(아주 짧은 시간 차로) 들어온 음들을 화음 그룹으로 묶는다
        groups: List[list] = []                 # [시작 ms, [midi, ...]]
        for midi, st in ev:
            if groups and st - groups[-1][0] <= CHORD_WINDOW_MS:
                if midi not in groups[-1][1]:
                    groups[-1][1].append(midi)
            else:
                groups.append([st, [midi]])

        first = groups[0][0]                    # 첫 음이 0ms 가 되도록
        out = []
        for i, (st, midis) in enumerate(groups):
            nxt = groups[i + 1][0] if i + 1 < len(groups) else st + LAST_DUR_MS
            dur = max(MIN_DUR_MS, min(MAX_DUR_MS, nxt - st))
            ms = sorted(set(midis))
            out.append({"midi": ms[0], "chord": ms[1:], "start_ms": st - first, "duration_ms": dur})
        return out
