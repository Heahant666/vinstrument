"""자유 연주(건반 누름·현 튕김)로 나온 음을 악보 띠의 '커서' 뒤에 끼워 넣는다.

사용 흐름 (main.py):
  1. 사용자가 띠의 음표를 클릭 → view.cursor = 그 음표 번호 (주황 막대 표시)
  2. 건반/현을 연주 → insert_played_note(document, view.cursor, midi, ...) 가 그 음을 커서 뒤에 넣고
     새 음표 번호를 돌려준다 → view.cursor 를 그 번호로 옮긴다 (연속 연주 시 차례로 이어짐)
  3. 음표를 다시 클릭하면 커서 해제 → 연주는 소리만 난다
이 모듈은 document.notes(Note 목록) 만 손대므로 MusicDocument / HummingEngine 어느 쪽에도 쓸 수 있다.
"""
import copy
import statistics
from typing import List, Optional, Sequence

from .model import Note

DEFAULT_DUR_MS = 400
MIN_DUR_MS, MAX_DUR_MS = 150, 1500


def _candidates(midi: int, note_range, scale: Optional[Sequence[int]]) -> List[int]:
    lo, hi = note_range
    if scale:                                   # 하프: 이웃 현 두 개
        s = sorted(set(scale))
        if midi not in s:
            midi = min(s, key=lambda m: abs(m - midi))
        i = s.index(midi)
        return [m for m in (s[i - 1] if i > 0 else None, s[i + 1] if i + 1 < len(s) else None) if m is not None]
    return [m for m in (midi - 1, midi + 1) if lo <= m <= hi]     # 피아노: 반음 아래·위


def _notes_of(doc) -> Optional[List[Note]]:
    r = getattr(doc, "result", None)
    if r is not None and getattr(r, "notes", None) is not None:
        return r.notes
    n = getattr(doc, "notes", None)
    return n if isinstance(n, list) else None


def _push_undo(doc, notes) -> None:
    for name in ("_push", "push_undo", "snapshot"):
        fn = getattr(doc, name, None)
        if callable(fn):
            fn()
            return
    stack = getattr(doc, "undo_stack", None)
    if isinstance(stack, list):
        stack.append(copy.deepcopy(notes))
        del stack[:-30]


def _fix_total(doc, notes) -> None:
    fn = getattr(doc, "_fix_total", None)
    if callable(fn):
        fn()
        return
    r = getattr(doc, "result", None)
    if r is not None and hasattr(r, "duration_ms"):
        r.duration_ms = max((n.start_ms + n.duration_ms for n in notes), default=0)


def insert_played_note(doc, after_idx: Optional[int], midi: int,
                       note_range=(21, 108), scale: Optional[Sequence[int]] = None,
                       duration_ms: Optional[int] = None) -> Optional[int]:
    """after_idx 번 음표 뒤에 midi 를 끼워 넣고 새 음표의 번호를 돌려준다. 실패하면 None."""
    notes = _notes_of(doc)
    if notes is None or after_idx is None:
        return None
    lo, hi = note_range
    if scale and midi not in scale:
        midi = min(scale, key=lambda m: abs(m - midi))     # 하프에 없는 음 → 가장 가까운 현
    midi = max(lo, min(hi, midi))

    if duration_ms is None:
        dur = int(statistics.median(n.duration_ms for n in notes)) if notes else DEFAULT_DUR_MS
        duration_ms = max(MIN_DUR_MS, min(MAX_DUR_MS, dur))

    _push_undo(doc, notes)
    at = max(0, min(after_idx + 1, len(notes)))
    start = notes[at - 1].start_ms + notes[at - 1].duration_ms if at > 0 else 0
    new = Note(midi=midi, midi_float=float(midi), start_ms=start, duration_ms=duration_ms,
               confidence=1.0, candidates=_candidates(midi, note_range, scale))
    for n in notes[at:]:                        # 뒤 음표들은 밀어낸다
        n.start_ms += duration_ms
    notes.insert(at, new)
    _fix_total(doc, notes)
    return at
