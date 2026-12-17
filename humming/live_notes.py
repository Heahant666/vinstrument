"""자유 연주(피아노 건반 누름 · 하프 튕김) 녹음을 허밍 결과(HummingResult)로 바꾼다.

MusicRecorder/FreeRecorder가 모은 음표(.midi .start_ms .duration_ms [.chord] — 객체든 dict든)를 허밍 엔진의
Note 목록으로 바꿔 engine.load_result()/append_result()에 올리면, 띠 표시·후보 팝업·편집·재생·저장이
허밍 결과와 완전히 같은 코드로 동작한다.

- 연주하지 않은 구간(무음)은 다음 음 바로 앞에 붙은 쉼(rest) 음표로 바꾼다.
- 동시에 친 음(chord)은 한 칸의 화음 음표로 만든다 (근음 = 가장 낮은 음).

후보(candidates): 근음 기준
  - scale=None (피아노) : 반음 위·아래
  - scale=[midi, ...] (하프) : 이웃 현 두 개
"""
from typing import Iterable, List, Optional, Sequence, Tuple

from .candidates import make_candidates
from .model import HummingResult, Note, fill_rests

MIN_DUR_MS = 120        # 이보다 짧게 찍힌 음은 이 길이로
MAX_DUR_MS = 2000       # 다음 음까지 오래 비어 있어도 이 길이까지만
DEFAULT_DUR_MS = 400    # 길이 정보가 없는 마지막 음
CHORD_WINDOW_MS = 80    # chord 정보 없이 들어온 음들도 이 시간 안이면 화음으로 묶는다


def _get(obj, *names, default=None):
    """객체 속성이든 dict 키든 첫 번째로 존재하는 값을 돌려준다."""
    for name in names:
        if isinstance(obj, dict):
            if name in obj and obj[name] is not None:
                return obj[name]
        elif getattr(obj, name, None) is not None:
            return getattr(obj, name)
    return default


def _snap_to_scale(midi: int, scale: Sequence[int]) -> int:
    return min(scale, key=lambda s: (abs(s - midi), s))


def _scale_neighbors(midi: int, scale: Sequence[int]) -> List[int]:
    """scale 안에서 midi의 바로 아래·위 음. 끝 음이면 같은 방향으로 두 개."""
    s = sorted(set(scale))
    if midi not in s:
        midi = _snap_to_scale(midi, s)
    i = s.index(midi)
    cands = []
    if i - 1 >= 0:
        cands.append(s[i - 1])
    if i + 1 < len(s):
        cands.append(s[i + 1])
    if len(cands) < 2:
        if i - 2 >= 0:
            cands.append(s[i - 2])
        elif i + 2 < len(s):
            cands.append(s[i + 2])
    return cands[:2]


def result_from_recorded(
    recorded: Iterable,
    note_range: Tuple[int, int] = (21, 108),
    scale: Optional[Sequence[int]] = None,
    sample_rate: int = 44100,
) -> Optional[HummingResult]:
    """녹음 결과 → HummingResult. 음표가 없으면 None."""
    items = [r for r in recorded if _get(r, "midi", "final_midi") is not None]
    if not items:
        return None
    items.sort(key=lambda r: int(_get(r, "start_ms", default=0)))

    lo, hi = note_range

    def fix(m: int) -> int:
        m = int(m)
        if scale:
            m = _snap_to_scale(m, scale)
        return max(lo, min(hi, m))

    # 1) 음 → (시작, 길이, 음높이 집합) 그룹. 같은 시각대(CHORD_WINDOW_MS)는 하나의 화음
    groups: List[list] = []        # [start, dur(0=미정), set(midis)]
    for r in items:
        start = int(_get(r, "start_ms", default=0))
        dur = _get(r, "duration_ms")
        dur = int(dur) if dur else 0
        pitches = {fix(_get(r, "midi", "final_midi"))}
        for c in (_get(r, "chord", default=[]) or []):
            pitches.add(fix(c))
        if groups and start - groups[-1][0] <= CHORD_WINDOW_MS:
            groups[-1][2] |= pitches
            groups[-1][1] = max(groups[-1][1], dur)
        else:
            groups.append([start, dur, pitches])

    # 2) Note 만들기
    notes: List[Note] = []
    for i, (start, dur, pitches) in enumerate(groups):
        if dur <= 0:                                        # 길이 없음 → 다음 음 시작까지
            dur = (groups[i + 1][0] - start) if i + 1 < len(groups) else DEFAULT_DUR_MS
        dur = max(MIN_DUR_MS, min(MAX_DUR_MS, dur))
        ps = sorted(pitches)
        root = ps[0]
        n = Note(midi=root, midi_float=float(root), start_ms=start, duration_ms=dur,
                 confidence=1.0, chord=ps[1:])
        n.candidates = _scale_neighbors(root, scale) if scale else make_candidates(n, note_range)
        n.flags = ["live"]
        notes.append(n)

    # 다음 음과 겹치면 다음 음 시작에서 자른다
    for a, b in zip(notes, notes[1:]):
        if b.start_ms > a.start_ms and a.start_ms + a.duration_ms > b.start_ms:
            a.duration_ms = max(MIN_DUR_MS, b.start_ms - a.start_ms)

    # 첫 음을 0ms로 당기고, 무음 구간은 다음 음 앞에 붙은 쉼 음표로 바꿔 띠를 빈틈없이 배치
    notes = fill_rests(notes, trim_lead=True)
    if not notes:
        return None

    total = max(n.start_ms + n.duration_ms for n in notes)
    return HummingResult(notes=notes, sample_rate=sample_rate, duration_ms=total)
