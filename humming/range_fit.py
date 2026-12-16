"""허밍 음표를 현재 악기(하프) 현 범위에 맞춘다: 옥타브 접기(Octave Folding) + 현 스냅.

순수 파이썬. Note는 midi / selected / final_midi / midi_float / duration_ms / candidates 를 쓰고,
있으면 rest(쉼) · chord(근음 외 화음 구성음) 필드도 다룬다.

보정 순서 (한 번에 들어온 음 묶음 = 한 번의 허밍 입력 · 텍스트 입력 · 연주 녹음)
  1) 묶음 전체 옥타브 이동: 모든 음(화음 구성음 포함)에 같은 ±12*k 를 더한다.
     - 이미 모두 범위 안이면 k = 0 (멀쩡한 음은 절대 옮기지 않는다)
     - 범위 안에 드는 음 길이 합 최대 → 범위 밖 거리 합 최소 → |k| 작은 순(부른 높이에 가장 가까운 옥타브) → 앞 음과의 연결 → 범위 가운데
     → 멜로디 윤곽(음 사이 간격)과 화음 간격이 묶음 전체에서 그대로 유지된다
  2) 그래도 벗어난 연속 구간: 구간 전체를 같은 옥타브만큼 함께 옮긴다 (구간 안 윤곽 유지)
  3) 그래도 벗어난 음/화음: 화음은 구성음 전체를 한 덩어리로 옥타브 이동 (화음 간격 유지)
  4) 그래도 벗어난 구성음: 음이름(midi % 12)을 유지한 채 개별로 옥타브 접기, 범위가 12반음보다 좁으면 경계 클램핑
  5) 하프에 없는 음(반음 등)은 가장 가까운 현으로 스냅. 거리가 같으면 원래 멜로디가 움직인 방향의 현
     (화음 구성음은 근음에서 멀어지는 쪽). 스냅 후 겹친 화음 구성음은 하나로 합친다
보정된 음표에는 따로 표시(flag · 색)를 남기지 않는다. 후보(candidates)는 이웃 현 두 개로 다시 계산한다.
"""
from bisect import bisect_left
from typing import Iterable, List, Optional, Sequence, Tuple

MAX_OCTAVE_SHIFT = 8          # 묶음 전체 이동 탐색 범위 (±옥타브)
LOCAL_OCTAVE_SHIFT = 3        # 구간 · 화음 단위 추가 이동 탐색 범위 (±옥타브)
MIN_WEIGHT_MS = 60            # 아주 짧은 음도 이만큼은 비중을 준다


def _is_rest(n) -> bool:
    return bool(getattr(n, "rest", False))


def _sign(x) -> int:
    return (x > 0) - (x < 0)


def note_tones(n) -> List[int]:
    """[근음(final_midi), 화음 구성음...] (근음과 같은 음은 빼고)"""
    root = int(n.final_midi)
    extra = []
    for m in (getattr(n, "chord", None) or []):
        m = int(m)
        if m != root and m not in extra:
            extra.append(m)
    return [root] + extra


class RangeFitter:
    def __init__(self, strings: Iterable[int]):
        s = sorted(set(int(m) for m in strings))
        if not s:
            raise ValueError("RangeFitter needs at least one string")
        self.strings: List[int] = s
        self.lo: int = s[0]
        self.hi: int = s[-1]
        self._set = set(s)

    # ---------- 조회 ----------
    @property
    def note_range(self) -> Tuple[int, int]:
        return self.lo, self.hi

    def contains(self, midi: int) -> bool:
        return self.lo <= midi <= self.hi

    def has_string(self, midi: int) -> bool:
        return midi in self._set

    def _out(self, midi: float) -> float:
        if midi < self.lo:
            return self.lo - midi
        if midi > self.hi:
            return midi - self.hi
        return 0

    # ---------- 음 하나 ----------
    def fold(self, midi: int) -> int:
        """음이름을 유지한 채 옥타브 단위로 범위 안에 넣는다. 범위가 좁으면 가장 가까운 옥타브 후 경계 클램핑."""
        m = int(midi)
        if self.hi - self.lo >= 11:
            while m < self.lo:
                m += 12
            while m > self.hi:
                m -= 12
            return m
        best = min((m + 12 * k for k in range(-MAX_OCTAVE_SHIFT - 2, MAX_OCTAVE_SHIFT + 3)),
                   key=lambda x: (self._out(x), abs(x - m)))
        return max(self.lo, min(self.hi, best))

    def snap(self, midi: int, direction: int = 0) -> int:
        """가장 가까운 현. 거리가 같으면 direction(+1 위 / -1 아래, 0 = 아래)."""
        m = int(midi)
        if m in self._set:
            return m
        s = self.strings
        i = bisect_left(s, m)
        if i <= 0:
            return s[0]
        if i >= len(s):
            return s[-1]
        lower, upper = s[i - 1], s[i]
        dl, du = m - lower, upper - m
        if dl < du:
            return lower
        if du < dl:
            return upper
        return upper if direction > 0 else lower

    def fit_midi(self, midi: int, direction: int = 0) -> int:
        """음 하나만 보정 (직접 고르기 · 단일 음 삽입용)"""
        m = int(midi)
        if self._out(m):
            m = self.fold(m)
        return self.snap(m, direction)

    def neighbors(self, midi: int) -> List[int]:
        """현 목록에서 바로 위·아래 현 두 개 (끝 현이면 같은 방향으로 두 개)"""
        s = self.strings
        m = self.snap(midi)
        i = s.index(m)
        out = []
        if i + 1 < len(s):
            out.append(s[i + 1])
        if i - 1 >= 0:
            out.append(s[i - 1])
        if len(out) < 2:
            if i + 2 < len(s):
                out.append(s[i + 2])
            elif i - 2 >= 0:
                out.append(s[i - 2])
        return out[:2]

    # ---------- 묶음 ----------
    def needs_fit(self, notes: Sequence) -> bool:
        for n in notes:
            if _is_rest(n):
                continue
            if any(not self.has_string(t) for t in note_tones(n)):
                return True
        return False

    def fit(self, notes: Sequence, prev_midi: Optional[int] = None) -> int:
        """notes를 제자리에서 보정한다. prev_midi: 바로 앞(띠에 이미 있는) 음. 음높이가 바뀐 음 개수를 돌려준다."""
        items = [n for n in notes if not _is_rest(n)]
        if not items:
            return 0
        tones = [note_tones(n) for n in items]
        weights = [max(MIN_WEIGHT_MS, int(getattr(n, "duration_ms", 0) or 0)) for n in items]

        k = self._best_global_shift(tones, weights, prev_midi)
        shifts = [12 * k] * len(items)
        self._fix_runs(tones, weights, shifts)
        for i, ts in enumerate(tones):
            if any(self._out(t + shifts[i]) for t in ts):
                shifts[i] += 12 * self._best_local_octave([ts], [1], [shifts[i]])

        changed = 0
        prev_orig: Optional[int] = None
        for n, ts, sh in zip(items, tones, shifts):
            direction = _sign(ts[0] - prev_orig) if prev_orig is not None else 0
            new_ts = []
            for j, t in enumerate(ts):
                u = t + sh
                if self._out(u):
                    u = self.fold(u)
                d = direction if j == 0 else (1 if t > ts[0] else -1)
                new_ts.append(self.snap(u, d))
            if self._apply(n, ts, new_ts, sh, direction):
                changed += 1
            prev_orig = ts[0]
        return changed

    def _best_global_shift(self, tones, weights, prev_midi) -> int:
        flat = [(t, w / len(ts)) for ts, w in zip(tones, weights) for t in ts]
        if all(not self._out(t) for t, _ in flat):
            return 0
        total_w = sum(w for _, w in flat) or 1.0
        mean = sum(t * w for t, w in flat) / total_w
        center = (self.lo + self.hi) / 2.0
        first = tones[0][0]

        def key(k):
            sh = 12 * k
            inside = round(sum(w for t, w in flat if not self._out(t + sh)), 3)
            outd = round(sum(w * self._out(t + sh) for t, w in flat), 3)
            cont = abs(first + sh - prev_midi) if prev_midi is not None else 0
            return (-inside, outd, abs(k), cont, abs(mean + sh - center))

        return min(range(-MAX_OCTAVE_SHIFT, MAX_OCTAVE_SHIFT + 1), key=key)

    def _best_local_octave(self, tone_groups, weights, shifts) -> int:
        def key(m):
            inside = 0.0
            outd = 0.0
            for ts, w, sh in zip(tone_groups, weights, shifts):
                for t in ts:
                    o = self._out(t + sh + 12 * m)
                    if o:
                        outd += w * o
                    else:
                        inside += w
            return (-round(inside, 3), round(outd, 3), abs(m))

        return min(range(-LOCAL_OCTAVE_SHIFT, LOCAL_OCTAVE_SHIFT + 1), key=key)

    def _fix_runs(self, tones, weights, shifts) -> None:
        i, n = 0, len(tones)
        while i < n:
            if not any(self._out(t + shifts[i]) for t in tones[i]):
                i += 1
                continue
            j = i
            while j + 1 < n and any(self._out(t + shifts[j + 1]) for t in tones[j + 1]):
                j += 1
            if j > i:
                idx = range(i, j + 1)
                m = self._best_local_octave([tones[x] for x in idx], [weights[x] for x in idx],
                                            [shifts[x] for x in idx])
                for x in idx:
                    shifts[x] += 12 * m
            i = j + 1

    def _apply(self, n, old_ts, new_ts, shift, direction) -> bool:
        old_midi = int(n.midi)
        dev = float(getattr(n, "midi_float", old_midi)) - old_midi
        if abs(dev) > 1.0:
            dev = 0.0

        if len(old_ts) > 1:
            uniq = sorted(set(new_ts))
            changed = sorted(set(old_ts)) != uniq
            n.midi = uniq[0]
            n.selected = None
            if hasattr(n, "chord"):
                n.chord = uniq[1:]
        else:
            root = new_ts[0]
            changed = root != old_ts[0]
            if n.selected is None:
                n.midi = root
            else:
                base = old_midi + shift
                if self._out(base):
                    base = self.fold(base)
                n.midi = self.snap(base, direction)
                n.selected = None if root == n.midi else root
            if hasattr(n, "chord") and getattr(n, "chord", None):
                n.chord = []

        n.midi_float = float(n.midi) + dev
        n.candidates = self.neighbors(n.midi)
        return changed
