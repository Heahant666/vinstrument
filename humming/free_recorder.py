"""자유 연주(건반 누름·현 튕김) 녹음기 — 허밍 엔진 쪽에서 직접 관리하는 단순 버전.

start() → add(midi) 를 연주할 때마다 → stop() 이 [{"midi","start_ms","duration_ms"}, ...] 를 돌려준다.
음 길이는 '다음 음이 시작될 때까지'(마지막 음은 400ms)로 정하고, 150~1500ms 로 제한한다.
"""
import time
from typing import Dict, List

MIN_DUR_MS, MAX_DUR_MS, LAST_DUR_MS = 150, 1500, 400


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
        ev = self._events
        self._events = []
        if not ev:
            return []
        first = ev[0][1]                        # 첫 음이 0ms 가 되도록
        out = []
        for i, (midi, st) in enumerate(ev):
            nxt = ev[i + 1][1] if i + 1 < len(ev) else st + LAST_DUR_MS
            dur = max(MIN_DUR_MS, min(MAX_DUR_MS, nxt - st))
            out.append({"midi": midi, "start_ms": st - first, "duration_ms": dur})
        return out
