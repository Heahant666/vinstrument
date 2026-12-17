"""결과 음표 편집: 길이 조절 · 삭제 · 전체 삭제 · 중간 삽입(허밍으로 / 직접 고르기 / 텍스트) · 되돌리기
· 악기 음역 맞춤(하프로 바꿀 때 띠 전체 보정).

엔진의 result.notes 리스트만 바꾼다. 화면(view)은 다음 프레임에 바뀐 리스트를 그대로 그린다.
띠는 빈틈없이 이어 붙인다: 무음 구간은 쉼(rest) 음표로 들어 있으므로, 삽입한 음 앞뒤에도
빈 간격을 두지 않는다. 뒤따르는 음의 start_ms는 늘어나거나 줄어든 만큼 함께 민다.
편집 메시지는 화면에 따로 쓰지 않고 engine.message(하단 상태 한 줄)로 넘긴다.

하프 모드(engine.fitter 있음): 텍스트·직접 고르기로 넣는 음도 허밍과 같은 규칙(옥타브 접기 + 현 스냅)으로
현재 하프 현에 맞춘다. 보정된 음은 일반 음표와 똑같이 취급한다.
"""
import copy
import statistics
from typing import List, Optional

import cv2

from .model import Note, HummingResult, midi_to_name, fill_rests
from ui import theme as T

try:
    from .engine import READY, RECORDING
except ImportError:
    READY, RECORDING = "ready", "recording"

GAP_MS = 0
MIN_DUR_MS = 80
MAX_DUR_MS = None
STEP = 1.25
UNDO_LIMIT = 30
TEXT_MAX_NOTES = 10


class NoteEditor:
    def __init__(self, engine):
        self.engine = engine
        self.undo_stack: List[List[Note]] = []
        self._hum_backup: Optional[List[Note]] = None
        self._hum_old_result = None
        self._hum_at: int = 0
        self.pick_at: Optional[int] = None
        self.pick_midi: int = 60
        self.message: str = ""

    # ---------- 공통 ----------
    @property
    def notes(self) -> List[Note]:
        r = getattr(self.engine, "result", None)
        return r.notes if r is not None else []

    def _has_result(self) -> bool:
        return getattr(self.engine, "result", None) is not None

    def _ready(self) -> bool:
        return self._has_result() and self.engine.state == READY

    def _push(self) -> None:
        self.undo_stack.append(copy.deepcopy(self.notes))
        del self.undo_stack[:-UNDO_LIMIT]

    def _shift(self, start_idx: int, delta_ms: int) -> None:
        for n in self.notes[start_idx:]:
            n.start_ms += delta_ms
        self._fix_total()

    def _fix_total(self) -> None:
        if not self._has_result():
            return
        ns = self.notes
        self.engine.result.duration_ms = max((n.start_ms + n.duration_ms for n in ns), default=0)

    def _default_duration(self) -> int:
        durs = [n.duration_ms for n in self.notes if not getattr(n, "rest", False)]
        return int(statistics.median(durs)) if durs else 400

    def _note_range(self):
        return getattr(self.engine, "note_range", (21, 108))

    def _parse_range(self):
        return getattr(self.engine, "parse_range", self._note_range())

    def _fitter(self):
        return getattr(self.engine, "fitter", None)

    def _fit_midi(self, midi: int, direction: int = 0) -> int:
        fn = getattr(self.engine, "fit_midi", None)
        if callable(fn):
            return fn(midi, direction)
        lo, hi = self._note_range()
        return max(lo, min(hi, int(midi)))

    def _fit_notes(self, notes: List[Note], prev_midi: Optional[int] = None) -> int:
        fn = getattr(self.engine, "fit_notes", None)
        return fn(notes, prev_midi) if callable(fn) else 0

    def _prev_pitch(self, at: int) -> Optional[int]:
        fn = getattr(self.engine, "last_pitch", None)
        if callable(fn):
            return fn(at)
        for n in reversed(self.notes[:at]):
            if not getattr(n, "rest", False):
                return n.final_midi
        return None

    def _candidates(self, midi: int) -> List[int]:
        fn = getattr(self.engine, "candidates_for", None)
        if callable(fn):
            return fn(midi)
        lo, hi = self._note_range()
        return [m for m in (midi + 1, midi - 1) if lo <= m <= hi]

    def _say(self, text: str) -> None:
        self.message = text
        self.engine.message = text

    def undo(self) -> bool:
        if not self.undo_stack or not self._has_result():
            self._say("Nothing to undo")
            return False
        self.engine.stop()
        self.engine.result.notes[:] = self.undo_stack.pop()
        self._fix_total()
        self.message = "Undo"
        return True

    # ---------- 악기 음역 맞춤 ----------
    def fit_to_instrument(self) -> int:
        """띠 전체를 현재 악기(하프) 현 범위로 보정. 되돌리기로 원래 음을 복구할 수 있다. 바뀐 음 개수."""
        fitter = self._fitter()
        if fitter is None or not self._ready() or self.hum_inserting or not self.notes:
            return 0
        if not fitter.needs_fit(self.notes):
            return 0
        self.engine.stop()
        self.pick_at = None
        self._push()
        changed = self._fit_notes(self.notes)
        if changed:
            self.message = f"{changed} notes moved into harp range (undo to restore)"
        else:
            self.undo_stack.pop()
        return changed

    # ---------- 길이 ----------
    def change_duration(self, idx: int, longer: bool) -> bool:
        if not self._ready() or not (0 <= idx < len(self.notes)):
            return False
        n = self.notes[idx]
        new = int(round(n.duration_ms * (STEP if longer else 1 / STEP)))
        if longer:
            if MAX_DUR_MS is not None:
                new = min(MAX_DUR_MS, new)
        else:
            new = max(MIN_DUR_MS, new)
        if new == n.duration_ms:
            return False
        self._push()
        delta = new - n.duration_ms
        n.duration_ms = new
        self._shift(idx + 1, delta)
        self.message = f"#{idx + 1} {n.name} {new} ms"
        return True

    # ---------- 삭제 ----------
    def delete(self, idx: int) -> bool:
        if not self._ready() or not (0 <= idx < len(self.notes)):
            return False
        self._push()
        ns = self.notes
        removed = ns.pop(idx)
        if idx < len(ns):
            span = ns[idx].start_ms - removed.start_ms
            self._shift(idx, -span)
        else:
            self._fix_total()
        self.message = f"Deleted {removed.name}"
        return True

    # ---------- 전체 삭제 ----------
    def clear_all(self) -> bool:
        if not self._ready() or self.hum_inserting:
            return False
        if not self.notes:
            self.message = "No notes to clear"
            return False
        self.engine.stop()
        self.pick_at = None
        count = len(self.notes)
        self._push()
        self.notes.clear()
        self._fix_total()
        self.message = f"Cleared {count} notes (undo to restore)"
        return True

    # ---------- 직접 삽입 ----------
    def insert_note(self, at: int, midi: int, duration_ms: Optional[int] = None) -> Optional[int]:
        if not self._ready():
            return None
        ns = self.notes
        at = max(0, min(len(ns), at))
        midi = self._fit_midi(midi)
        dur = duration_ms or self._default_duration()
        self._push()
        if at == 0:
            start = 0
            self._shift(0, dur + GAP_MS)
        else:
            prev = ns[at - 1]
            start = prev.start_ms + prev.duration_ms + GAP_MS
            if at < len(ns):
                self._shift(at, start + dur + GAP_MS - ns[at].start_ms)
        ns.insert(at, Note(midi=midi, midi_float=float(midi), start_ms=start, duration_ms=dur,
                           confidence=1.0, candidates=self._candidates(midi), flags=["manual"]))
        self._fix_total()
        self.message = f"Inserted {midi_to_name(midi)}"
        return at

    # ---------- 직접 고르기 모드 ----------
    def begin_pick(self, at: int) -> bool:
        if not self._ready():
            return False
        at = max(0, min(len(self.notes), at))
        self.pick_midi = self._fit_midi(60)
        self.pick_at = at
        self.message = "Pick: , / . = pitch  Enter = OK  c = cancel"
        self.engine.play_note(self.pick_midi, 300)
        return True

    def pick_move(self, step: int) -> None:
        if self.pick_at is None:
            return
        fitter = self._fitter()
        if fitter is not None:
            s = fitter.strings
            cur = fitter.snap(self.pick_midi)
            i = max(0, min(len(s) - 1, s.index(cur) + (1 if step > 0 else -1)))
            self.pick_midi = s[i]
        else:
            lo, hi = self._note_range()
            self.pick_midi = max(lo, min(hi, self.pick_midi + step))
        self.engine.play_note(self.pick_midi, 300)

    def pick_confirm(self) -> Optional[int]:
        if self.pick_at is None:
            return None
        idx = self.insert_note(self.pick_at, self.pick_midi)
        self.pick_at = None
        return idx

    def pick_cancel(self) -> None:
        self.pick_at = None
        self.message = "Pick cancelled"

    # ---------- 텍스트로 입력 / 삽입 ----------
    def insert_text(self, at: int, text: str) -> bool:
        if self.engine.state == RECORDING or self.hum_inserting:
            self._say("Stop recording first")
            return False

        from .text_parser import build_result_from_text

        res = build_result_from_text(
            text, note_range=self._parse_range(), default_octave=4,
            sr=getattr(self.engine, "sr", 22050),
        )
        new = list(res.notes) if res is not None else []
        if not new:
            self._say("No valid notes. Try: 도,레,미 / C4,D4,E4")
            return False

        new = fill_rests(new, trim_lead=True)

        if not self._ready():
            for n in new:
                if not n.rest and not n.candidates:
                    n.candidates = self._candidates(n.midi)
            total = max(n.start_ms + n.duration_ms for n in new)
            result = HummingResult(notes=new, sample_rate=getattr(self.engine, "sr", 22050),
                                   duration_ms=total)
            ok = self.engine.load_result(          # load_result가 악기 범위 보정까지 한다
                result, f"{len(new)} notes loaded. SPACE: play/stop", auto_play=True,
            )
            if ok:
                self.undo_stack.append([])
                del self.undo_stack[:-UNDO_LIMIT]
                self.message = f"Created {len(new)} notes from text"
            return ok

        if len(new) > TEXT_MAX_NOTES:
            self._say(f"Text insert: max {TEXT_MAX_NOTES} notes (got {len(new)})")
            return False

        ns = self.notes
        at = max(0, min(len(ns), at))
        self._fit_notes(new, self._prev_pitch(at))
        for n in new:
            if not n.rest and not n.candidates:
                n.candidates = self._candidates(n.midi)

        self._push()
        offset = 0 if at == 0 else ns[at - 1].start_ms + ns[at - 1].duration_ms + GAP_MS
        t0 = new[0].start_ms
        for n in new:
            n.start_ms = n.start_ms - t0 + offset
        end = new[-1].start_ms + new[-1].duration_ms + GAP_MS
        tail = ns[at:]
        if tail:
            shift = end - tail[0].start_ms
            for n in tail:
                n.start_ms += shift
        ns[:] = ns[:at] + new + tail
        self._fix_total()
        self.message = f"Inserted {len(new)} notes at #{at + 1}"
        return True

    # ---------- 허밍으로 삽입 ----------
    def begin_hum_insert(self, at: int) -> bool:
        if not self._ready():
            return False
        self._hum_backup = copy.deepcopy(self.notes)
        self._hum_old_result = self.engine.result
        self._hum_at = max(0, min(len(self.notes), at))
        self.engine.toggle_record()
        self.message = f"Hum to insert at #{self._hum_at + 1} - click mic to stop"
        return True

    @property
    def hum_inserting(self) -> bool:
        return self._hum_backup is not None

    def update(self) -> None:
        if self._hum_backup is None:
            return
        st = self.engine.state
        if st == RECORDING or st == "analyzing":
            return
        res = getattr(self.engine, "result", None)
        old, at = self._hum_backup, self._hum_at
        self._hum_backup = None

        appended: List[Note] = []
        if res is not None and res is not self._hum_old_result and len(res.notes) > len(old):
            appended = list(res.notes[len(old):])     # 엔진이 이미 악기 범위로 보정한 새 음

        if st != READY or res is None or not appended:
            if res is None:
                self.engine.result = HummingResult(old, getattr(self.engine, "sr", 22050), 0)
            else:
                res.notes[:] = old
            self.engine.state = READY
            self._fix_total()
            self.message = "Insert cancelled (no notes)"
            return

        new = appended
        self.undo_stack.append(old)
        del self.undo_stack[:-UNDO_LIMIT]
        offset = 0 if at == 0 else old[at - 1].start_ms + old[at - 1].duration_ms + GAP_MS
        t0 = new[0].start_ms
        for n in new:
            n.start_ms = n.start_ms - t0 + offset
        end = new[-1].start_ms + new[-1].duration_ms + GAP_MS
        tail = old[at:]
        if tail:
            shift = end - tail[0].start_ms
            for n in tail:
                n.start_ms += shift
        res.notes[:] = old[:at] + new + tail
        self._fix_total()
        self.message = f"Inserted {len(new)} notes at #{at + 1}"

    # ---------- 화면 ----------
    def draw(self, frame, view) -> None:
        """view.draw() 뒤에 호출. 편집 메시지는 하단 상태 줄로 넘기고, 직접 고르기 모드일 때만 작은 툴팁을 그린다."""
        if self.message:
            self.engine.message = self.message
            self.message = ""
        if self.pick_at is None:
            return
        rects = getattr(view, "_note_rects", [])
        vis = getattr(view, "_visible_indices", [])
        y0 = getattr(view, "strip_y", 26)
        y1 = y0 + getattr(view, "box_h", 40)
        if self.pick_at in vis:
            x = rects[vis.index(self.pick_at)][0] - 2
        elif rects:
            r = rects[-1]
            x = r[0] + r[2] + 2
        else:
            x = getattr(view, "_tl_x1", 20)
        cv2.line(frame, (x, y0 - 3), (x, y1 + 3), T.SOFT_BLUE, 2, T.LINE)
        label = f"{midi_to_name(self.pick_midi)}   ,/. pitch   Enter OK   c cancel"
        tw, _ = T.text_size(label, 0.45)
        by = T.BAR_BOTTOM + 8
        T.glass(frame, (x - 6, by, x + tw + 14, by + 28), radius=8, alpha=0.82)
        T.text(frame, label, (x + 4, by + 19), 0.45, T.TEXT)
