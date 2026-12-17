"""자유 연주(건반 누름·현 튕김)로 나온 음을 악보 띠의 '+' 위치에 끼워 넣는다.

사용 흐름 (main.py):
  1. 음 박스에 커서를 올려 뜨는 작은 '+' → 메뉴([마이크] [T] [건반])에서 [건반] 클릭
     → view.play_insert_pos = 그 '+' 위치 (이 인덱스 앞에 들어감), 주황 PLAY 막대 표시
  2. 건반/현을 연주 → insert_played_note(...) 가 그 자리에 음을 넣고 새 음표 번호를 돌려준다
     → view.on_play_inserted(번호) 로 다음 삽입 위치가 그 뒤로 이동
     · 한 프레임에 여러 음이 함께 들어오면 chord=[...] 로 한 칸의 화음이 된다
     · 직후 아주 짧은 시간 안에 들어온 음은 add_chord_tones(...) 로 방금 넣은 칸에 화음으로 합친다
  3. 연주를 잠시 멈추면(view 쪽 타이머) / ESC / [건반] 다시 클릭 → 삽입 종료, PLAY 막대 사라짐
"""
import copy
import statistics
from typing import Iterable, List, Optional, Sequence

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


def _snap(midi: int, note_range, scale: Optional[Sequence[int]]) -> int:
    lo, hi = note_range
    m = int(midi)
    if scale:
        m = min(scale, key=lambda s: (abs(s - m), s))     # 하프에 없는 음 → 가장 가까운 현
    return max(lo, min(hi, m))


def _set_pitches(note: Note, pitches: Iterable[int], note_range, scale) -> None:
    """음표의 음높이를 (화음이면 여러 개) 다시 정한다. 근음 = 가장 낮은 음."""
    ps = sorted(set(int(p) for p in pitches))
    root = ps[0]
    note.midi = root
    note.midi_float = float(root)
    note.selected = None
    note.chord = ps[1:]
    note.candidates = _candidates(root, note_range, scale)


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


def insert_played_note(doc, at: Optional[int], midi: int,
                       note_range=(21, 108), scale: Optional[Sequence[int]] = None,
                       duration_ms: Optional[int] = None,
                       chord: Optional[Sequence[int]] = None) -> Optional[int]:
    """at 번 음표 앞('+' 위치)에 midi(+chord 음들)를 한 칸으로 끼워 넣고 새 음표의 번호를 돌려준다.
    실패하면 None. at == len(notes) 이면 맨 뒤에 붙는다. 뒤 음표들은 빈틈없이 밀려난다."""
    notes = _notes_of(doc)
    if notes is None or at is None:
        return None
    pitches = [_snap(m, note_range, scale) for m in [midi] + list(chord or [])]

    if duration_ms is None:
        durs = [n.duration_ms for n in notes if not getattr(n, "rest", False)]
        dur = int(statistics.median(durs)) if durs else DEFAULT_DUR_MS
        duration_ms = max(MIN_DUR_MS, min(MAX_DUR_MS, dur))

    _push_undo(doc, notes)
    at = max(0, min(at, len(notes)))
    start = notes[at - 1].start_ms + notes[at - 1].duration_ms if at > 0 else 0
    new = Note(midi=pitches[0], midi_float=float(pitches[0]), start_ms=start,
               duration_ms=duration_ms, confidence=1.0)
    _set_pitches(new, pitches, note_range, scale)
    if at < len(notes):                         # 뒤 음표들은 새 음 끝에 바로 붙도록 밀어낸다
        shift = start + duration_ms - notes[at].start_ms
        for n in notes[at:]:
            n.start_ms += shift
    notes.insert(at, new)
    _fix_total(doc, notes)
    return at


def add_chord_tones(doc, idx: int, midis: Sequence[int],
                    note_range=(21, 108), scale: Optional[Sequence[int]] = None) -> bool:
    """idx 번 음표에 음들을 화음으로 더한다 (방금 넣은 칸과 거의 동시에 친 음).
    같은 동작의 일부로 보고 되돌리기 기록은 따로 남기지 않는다. 바뀌었으면 True."""
    notes = _notes_of(doc)
    if notes is None or not (0 <= idx < len(notes)):
        return False
    n = notes[idx]
    if getattr(n, "rest", False):
        return False
    cur = list(n.chord_midis)
    add = [_snap(m, note_range, scale) for m in midis]
    if set(add) <= set(cur):
        return False
    _set_pitches(n, cur + add, note_range, scale)
    return True
