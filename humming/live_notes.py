"""자유 연주(피아노 건반 누름 · 하프 튕김) 녹음을 허밍 결과(HummingResult)로 바꾼다.

MusicRecorder가 모은 음표(.midi .start_ms .duration_ms — 객체든 dict든)를 허밍 엔진의 Note 목록으로
바꿔 engine.load_result()에 올리면, 띠 표시·후보 팝업·길이/삭제/삽입/되돌리기·재생·저장이
허밍 결과와 완전히 같은 코드로 동작한다.

연주하지 않은 구간(무음)은 빈 띠로 벌려 두지 않고, 다음 음 바로 앞에 붙은 쉼(rest) 음표로 바꾼다.

후보(candidates):
  - scale=None (피아노) : 반음 위·아래 (candidates.make_candidates와 동일 규칙)
  - scale=[midi, ...] (하프) : 이웃 현 두 개 (하프에 없는 음은 가장 가까운 현으로 보정)
"""
from typing import Iterable, List, Optional, Sequence, Tuple

from .candidates import make_candidates
from .model import HummingResult, Note, fill_rests

MIN_DUR_MS = 120        # 이보다 짧게 찍힌 음은 이 길이로
MAX_DUR_MS = 2000       # 다음 음까지 오래 비어 있어도 이 길이까지만
DEFAULT_DUR_MS = 400    # 길이 정보가 없는 마지막 음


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
    """MusicRecorder 결과 → HummingResult. 음표가 없으면 None."""
    items = [r for r in recorded if _get(r, "midi", "final_midi") is not None]
    if not items:
        return None
    items.sort(key=lambda r: int(_get(r, "start_ms", default=0)))

    lo, hi = note_range
    notes: List[Note] = []
    for i, r in enumerate(items):
        midi = int(_get(r, "midi", "final_midi"))
        if scale:
            midi = _snap_to_scale(midi, scale)
        midi = max(lo, min(hi, midi))

        start = int(_get(r, "start_ms", default=0))
        dur = _get(r, "duration_ms")
        dur = int(dur) if dur else 0
        if dur <= 0:                                        # 길이 없음 → 다음 음 시작까지
            if i + 1 < len(items):
                dur = int(_get(items[i + 1], "start_ms", default=start)) - start
            else:
                dur = DEFAULT_DUR_MS
        dur = max(MIN_DUR_MS, min(MAX_DUR_MS, dur))

        n = Note(midi=midi, midi_float=float(midi), start_ms=start, duration_ms=dur, confidence=1.0)
        n.candidates = _scale_neighbors(midi, scale) if scale else make_candidates(n, note_range)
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
