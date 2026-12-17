"""Virtual Instrument 메인 루프 (와이어프레임 레이아웃).

  - 상단: 음 띠 바 + [전체삭제][되돌리기][가리기] | [≡ 메뉴 → Piano / Harp / Exit]
  - 음표 생성 패널: [REC][허밍][텍스트] (+ 하프: [위치전환][고정])
  - 메인: 피아노(88건반 A0~C8, 둥근 ←/→ + 미니맵) 또는 하프(12현 창, C1~G7, 양쪽 동그라미 화살표로 옥타브 이동)
  - 하프: 손가락을 구부린 상태/구부리는 동작으로 현을 지날 때만 연주, 펴진 손가락은 단순 이동
  - 하프: 허밍·텍스트 음은 보정 없이 부른 그대로 띠에 들어간다. 재생 중에는 하프 창이 자동으로 따라가고,
          반음은 아래 자연음 현에 표시, 창 밖 음은 소리 + 화살표 쪽 표시
  - 하단: 상태 한 줄
  - 게임: 레벨마다 현재 악기 음역 규칙에 맞춘 랜덤 정답 음표를 들려주고, 따라 친 음을 판정
키: SPACE 재생/일시정지 · ←/→ 피아노 한 칸 · PgUp/PgDn 한 옥타브(피아노·하프) · Home/End 피아노 맨 아래/맨 위
    ↑/↓ 호버한 음 길이 · d 하프 디버그(손가락 + 얼굴 상자) · ESC 메뉴/삽입 닫기, 없으면 종료
하프 좌/우 배치: 얼굴 위치를 인식해 사용자 반대편에 하프를 둔다 (AUTO)
    위치전환 버튼 = 즉시 반대편 + 고정 / 고정 버튼 = 고정·해제 (해제하면 바로 AUTO)
    위치전환 버튼 위 글자: AUTO(얼굴 인식 중) · no face(얼굴 못 찾음) · LOCKED(고정)
"""
import random
import time

import cv2

from camera.camera import Camera
from camera.hand_tracker import HandTracker
from camera.body_tracker import BodyTracker
from instruments.piano import Piano, MIN_MIDI, MAX_MIDI
from instruments.harp import Harp, EXCLUDED_FINGERS, SIDE_MIN_INTERVAL_SEC
from humming.engine import HummingEngine, READY, RECORDING
from humming.view import HummingView, PANEL_H
from humming.editor import NoteEditor
from humming.live_notes import result_from_recorded
from humming.free_recorder import FreeRecorder
from humming.play_insert import insert_played_note, add_chord_tones
from humming.model import Note, HummingResult
from input.piano_input import PianoInput
from input.harp_input import HarpInput
from audio.piano_player import PianoPlayer
from audio.harp_player import HarpPlayer
from ui import theme as T

WINDOW = "Virtual Instrument"
START_INSTRUMENT = "piano"
CHORD_WINDOW_SEC = 0.10          # 연주 삽입: 방금 넣은 칸과 이 시간 안이면 같은 화음
FOLLOW_LOOKAHEAD = 6             # 자동 이동이 내다보는 다음 음 개수
FACE_LOST_MSG_SEC = 3.0          # 하프 AUTO에서 얼굴을 이만큼 못 찾으면 안내 한 번

LEFT_KEYS = (2424832, 65361)
UP_KEYS = (2490368, 65362)
RIGHT_KEYS = (2555904, 65363)
DOWN_KEYS = (2621440, 65364)
PAGEUP_KEYS = (2162688, 65365)
PAGEDOWN_KEYS = (2228224, 65366)
HOME_KEYS = (2359296, 65360)
END_KEYS = (2293760, 65367)

# 게임 레벨별 출제 음표 개수
# 피아노는 레벨별 음역을 사용하고, 하프는 모든 레벨에서 C4~B4만 사용한다.
GAME_LEVELS = {
    1: {"count": 3},  # 쉬움: 3개
    2: {"count": 5},  # 보통: 5개
    3: {"count": 5},  # 어려움: 5개
}

# MIDI 음정 클래스: 흰 건반(C, D, E, F, G, A, B) / 검은 건반(C#, D#, F#, G#, A#)
WHITE_KEY_CLASSES = {0, 2, 4, 5, 7, 9, 11}
BLACK_KEY_CLASSES = {1, 3, 6, 8, 10}

# 피아노 난이도별 범위 (끝 MIDI 값은 포함하지 않음)
PIANO_GAME_RANGES = {
    1: (60, 72),  # C4~B4: 한 옥타브
    2: (60, 84),  # C4~B5: 두 옥타브
    3: (48, 84),  # C3~B5: 세 옥타브
}

# 하프는 난이도와 관계없이 C4~B4 한 옥타브만 사용
HARP_GAME_RANGE = (60, 72)

GAME_NOTE_DURATION = 500


def note_midis(note):
    ms = getattr(note, "chord_midis", None)
    return list(ms) if ms else [note.final_midi]


class VirtualInstrumentApp:
    def __init__(self, instrument: str = START_INSTRUMENT):
        self.camera = Camera()
        self.tracker = HandTracker()
        self.body_tracker = BodyTracker() if instrument == "harp" else None

        self.piano, self.piano_input = Piano(), PianoInput()
        self.harp, self.harp_input = Harp(), HarpInput()
        self.recorder = FreeRecorder()
        self.harp_debug = False
        self._face_seen = None           # 하프 자동 배치: 얼굴 인식 여부 (None = 아직 모름)
        self._face_lost_t = None

        self.instrument_name = instrument
        self.player, self.note_range, self.scale = self._make_audio(instrument)
        self.engine = HummingEngine(player=self.player, min_sec=0, max_sec=15, note_range=self.note_range)
        self.editor = NoteEditor(self.engine)
        self.view = HummingView(
            self.engine,
            on_add_pick=self.editor.begin_pick,
            on_hum_insert=self.editor.begin_hum_insert,
            on_text_insert=self.editor.insert_text,
            on_text_input=self._on_text_input,
            on_delete=self.editor.delete,
            on_undo=self.editor.undo,
            on_clear_all=self.editor.clear_all,
            on_menu=self.on_menu,
        )
        self.view.current_instrument = instrument
        self._apply_engine_range()
        self._apply_tracker_mode()

        self.running = True
        self.pending_instrument = None

        # 게임 모드 상태
        self.game_mode = False
        self.pending_game = False
        self.game_level = 1

        self.game_played_notes = []
        self.game_target_notes = []
        self.game_answered = False
        self.game_accuracy = 0.0

        self.engine.message = self._mode_message(instrument)

    # --------------------------------------------------
    # 악기
    # --------------------------------------------------

    @property
    def instrument(self):
        return self.piano if self.instrument_name == "piano" else self.harp

    def _make_audio(self, name):
        if name == "piano":
            return PianoPlayer(), (MIN_MIDI, MAX_MIDI), None
        return HarpPlayer(), self.harp.note_range, self.harp.scale_midis

    def _apply_engine_range(self):
        """보정 없음: 엔진 음역 = 악기 전체 음역 (피아노 A0~C8 / 하프 C1~G7)."""
        if hasattr(self.engine, "set_fitter"):
            self.engine.set_fitter(None, note_range=self.note_range)
        else:
            self.engine.note_range = self.note_range

    @staticmethod
    def _mode_message(name):
        if name == "harp":
            return "Harp mode - bend fingers to pluck, side circles change octave"
        return f"{name.capitalize()} mode"

    def _apply_tracker_mode(self):
        """하프: 새끼손가락 제외 + 옅은 손 표시(손끝 상태는 harp_input이 그림). 피아노: 기존 표시."""
        if self.instrument_name == "harp":
            self.tracker.inactive_fingers = set(EXCLUDED_FINGERS)
            self.tracker.style = "subtle"
        else:
            self.tracker.inactive_fingers = set()
            self.tracker.style = "default"

    def set_instrument(self, name: str) -> None:
        """≡ 메뉴에서 악기 전환. 음 띠는 그대로 두고 소리·입력·화면만 바꾼다 (음 보정 없음)."""
        
        # 게임 모드에서 나가는 경우 정답 악보 초기화
        if self.game_mode:
            self.engine.reset()
        
        # 메뉴 선택 상태부터 갱신
        self.game_mode = False
        self.view.current_instrument = name

        if name == self.instrument_name:
            self.engine.message = self._mode_message(name)
            return
        if self.recorder.is_recording:
            self.finish_recording()
        if self.engine.state == RECORDING:
            self.engine.toggle_record()
        self.view.stop_play_insert(silent=True)
        self.view.close_plus_menu()
        self.engine.stop()

        old = self.player
        self.player, self.note_range, self.scale = self._make_audio(name)
        self.engine.player = self.player
        try:
            old.close()
        except Exception:
            pass

        self.instrument_name = name

        self._apply_engine_range()
        if name == "harp":
            if self.body_tracker is None:
                self.body_tracker = BodyTracker()
            else:
                self.body_tracker.reset()
            self._face_seen = None
            self._face_lost_t = None
        self._apply_tracker_mode()
        self.harp_input.reset()
        self.piano_input.finger_states.clear()
        self.piano.highlight_humming_note(None)
        self.harp.highlight_humming_note(None)
        self.harp.follow_humming_note(None)
        self.engine.message = self._mode_message(name)

    def on_menu(self, key: str) -> None:
        if key == "exit":
            self.running = False
        elif key in ("piano", "harp"):
            self.pending_instrument = key
        elif key == "game":
            self.pending_game = True

    # --------------------------------------------------
    # 하프 좌/우 배치 (사용자 위치 자동 인식)
    # --------------------------------------------------

    def _harp_auto(self) -> bool:
        return not self.harp.is_position_locked and self.harp.side_mode == "auto"

    def _side_badge(self) -> str:
        if self._harp_auto():
            return "AUTO"
        return "L" if self.harp.screen_side == "left" else "R"

    def _side_caption(self):
        if not self._harp_auto():
            return "LOCKED", T.MUTED
        if self._face_seen:
            return "AUTO", T.TEAL
        return "no face", T.AMBER

    def _swap_harp_side(self):
        """위치전환 버튼: 즉시 반대편으로 옮기고 고정 (자동 인식이 바로 되돌리지 않게)."""
        harp = self.harp
        harp.side_mode = "auto"
        harp._set_side("left" if harp.screen_side == "right" else "right")
        harp.is_position_locked = True
        harp._side_vote = None
        self.engine.message = f"Harp moved {harp.screen_side.upper()} (locked) - click the lock to return to AUTO"

    def _toggle_harp_lock(self):
        """고정 버튼: 고정/해제. 해제하면 바로 자동 인식(AUTO)으로 돌아간다."""
        harp = self.harp
        harp.side_mode = "auto"
        harp.is_position_locked = not harp.is_position_locked
        harp._side_vote = None
        if harp.is_position_locked:
            self.engine.message = "Harp side locked"
        else:
            harp._side_changed_at = time.perf_counter() - SIDE_MIN_INTERVAL_SEC
            self._face_lost_t = None if self._face_seen else time.perf_counter()
            self.engine.message = "Harp side AUTO - follows your position"

    def _update_harp_side(self, frame, w):
        """얼굴 위치 → harp.update_side. 손 뼈대를 그리기 전의 깨끗한 프레임으로 부른다."""
        body = self.body_tracker.process(frame) if self.body_tracker is not None else None
        x = body.get("center_x") if body and body.get("detected") else None
        x = None if x is None else float(x)
        now = time.perf_counter()
        seen = x is not None
        if seen != self._face_seen:
            if seen:
                if self._face_seen is False and self._harp_auto():
                    self.engine.message = "Face found - harp follows your position"
                self._face_lost_t = None
            else:
                self._face_lost_t = now
            self._face_seen = seen
        if (not seen and self._face_lost_t is not None and self._harp_auto()
                and now - self._face_lost_t >= FACE_LOST_MSG_SEC):
            self.engine.message = "No face found - face the camera (d: show face box)"
            self._face_lost_t = None
        self.harp.update_side(x, w)

    # --------------------------------------------------
    # 게임 관련 처리
    # --------------------------------------------------
    def enter_game_mode(self) -> None:
        """기존 연주 화면을 게임 모드로 전환한다."""

        # 진행 중인 녹음 정리
        if self.recorder.is_recording:
            self.recorder.stop()

        if self.engine.state == RECORDING:
            self.engine.toggle_record()

        # 기존 재생 및 삽입 메뉴 정리
        self.view.stop_play_insert(silent=True)
        self.view.close_plus_menu()
        self.engine.stop()

        # 기존 음표 데이터 초기화
        self.engine.reset()

        # 게임 모드 활성화
        self.game_mode = True
        self.view.current_instrument = "game"

        self.start_game_level(1)

    def _generate_game_notes(self, level: int):
        """현재 악기와 난이도 규칙에 맞춰 중복 없는 정답 MIDI 음표를 생성한다."""
        count = GAME_LEVELS[level]["count"]

        if self.instrument_name == "piano":
            low, high = PIANO_GAME_RANGES[level]
            available_midis = list(range(low, high))

            white_keys = [m for m in available_midis if m % 12 in WHITE_KEY_CLASSES]

            if level == 3:
                # 피아노 3단계: 흰 건반 4개 + 검은 건반 정확히 1개
                black_keys = [m for m in available_midis if m % 12 in BLACK_KEY_CLASSES]
                if len(white_keys) < count - 1 or not black_keys:
                    raise ValueError("피아노 3단계 음역에 필요한 건반이 부족합니다.")
                selected = random.sample(white_keys, count - 1)
                selected.append(random.choice(black_keys))
                random.shuffle(selected)
                return selected

            # 피아노 1·2단계: 흰 건반만 출제
            return random.sample(white_keys, count)

        # 하프: 모든 난이도에서 C4~B4 한 옥타브 안에서만 출제.
        # self.scale은 하프가 실제로 사용하는 음계이므로 해당 범위만 추린다.
        low, high = HARP_GAME_RANGE
        harp_scale = list(self.scale) if self.scale is not None else []
        available_midis = sorted({
            int(midi) for midi in harp_scale
            if low <= int(midi) < high
        })

        # scale 정보가 비어 있거나 범위 안에 충분한 음이 없을 때의 안전한 기본 음계
        if len(available_midis) < count:
            available_midis = [m for m in range(low, high)
                               if m % 12 in WHITE_KEY_CLASSES]

        if len(available_midis) < count:
            raise ValueError("하프 게임 음역에 출제할 수 있는 음표가 부족합니다.")

        return random.sample(available_midis, count)

    def start_game_level(self, level: int) -> None:
        """현재 레벨의 랜덤 정답 음표를 기존 타임라인에 표시하고 재생한다."""
        self.game_played_notes = []
        self.game_answered = False
        self.game_accuracy = 0.0

        midis = self._generate_game_notes(level)
        self.game_target_notes = midis.copy()

        notes = [
            Note(
                midi=midi,
                midi_float=float(midi),
                start_ms=i * GAME_NOTE_DURATION,
                duration_ms=GAME_NOTE_DURATION,
                confidence=1.0,
            )
            for i, midi in enumerate(midis)
        ]

        result = HummingResult(
            notes=notes,
            sample_rate=self.engine.sr,
            duration_ms=len(notes) * GAME_NOTE_DURATION,
        )

        self.game_level = level

        self.engine.load_result(
            result,
            message=f"GAME MODE - Level {level}: Listen and play!",
            auto_play=True,
        )

    # --------------------------------------------------
    # 게임모드 정답 판정
    # --------------------------------------------------
    def check_game_answer(self):
        # 이번 라운드 시작 시 생성한 정답을 사용한다.
        target = self.game_target_notes
        played = self.game_played_notes

        correct = sum(
            1 for i, note in enumerate(played[:len(target)])
            if i < len(target) and note == target[i]
        )

        total = max(len(target), len(played))
        self.game_accuracy = correct / total * 100 if total else 0

        self.game_answered = True

        if self.game_accuracy >= 90:
            if self.game_level == len(GAME_LEVELS):
                result = "complete"
            else:
                result = "success"

            self.view.set_game_result(
                result=result,
                accuracy=self.game_accuracy,
                level=self.game_level,
                on_next=self.next_game_level,
                on_exit=self.exit_game,
            )

        else:
            self.view.set_game_result(
                result="fail",
                accuracy=self.game_accuracy,
                level=self.game_level,
                on_retry=self.retry_game,
                on_exit=self.exit_game,
            )

    def next_game_level(self):
        next_level = self.game_level + 1

        self.view.set_game_result(None)
        self.start_game_level(next_level)


    def retry_game(self):
        self.view.set_game_result(None)
        self.start_game_level(1)


    def exit_game(self):
        # 현재 사용 중이던 악기로 복귀
        instrument = self.instrument_name

        self.view.set_game_result(None)
        self.set_instrument(instrument)

    # --------------------------------------------------
    # 음표 생성
    # --------------------------------------------------

    def _on_text_input(self, text: str):
        """띠가 있으면 맨 뒤에 삽입, 없으면 새 띠."""
        self.editor.insert_text(len(self.editor.notes), text)

    def finish_recording(self):
        recorded = self.recorder.stop()
        if not recorded:
            self.engine.message = "Nothing played"
            return
        result = result_from_recorded(recorded, self.note_range, self.scale)
        if result is not None and self.engine.append_result(result):
            self.engine.message = f"REC: {len(result.notes)} notes added"

    def toggle_rec(self):
        if self.recorder.is_recording:
            self.finish_recording()
            return
        if self.engine.state == RECORDING:
            self.engine.message = "Stop humming first"
            return
        self.view.stop_play_insert(silent=True)
        self.engine.stop()
        self.recorder.start()
        self.engine.message = "REC - play the instrument, click REC again to finish"

    def panel_buttons(self):
        rec_on = self.recorder.is_recording
        hum_on = self.engine.state == RECORDING
        if rec_on:
            sec = int(self.recorder.elapsed_sec)
            rec_cap = f"REC {sec // 60:02d}:{sec % 60:02d} . {self.recorder.count}"
        else:
            rec_cap = "REC"
        buttons = [
            dict(id="rec", kind="rec", active=rec_on, group=0, on_click=self.toggle_rec,
                 caption=rec_cap, caption_color=T.DEEP_RED_BRIGHT if rec_on else T.MUTED),
            dict(id="hum", kind="mic", active=hum_on, group=0, accent=T.DEEP_RED_BRIGHT,
                 on_click=self.view.toggle_hum,
                 caption=(f"HUM {self.engine.recorder.elapsed():.1f}/{self.engine.recorder.max_sec:.0f}s"
                          if hum_on else None),
                 caption_color=T.DEEP_RED_BRIGHT),
            dict(id="text", kind="text", group=0, on_click=self.view.open_text_input),
        ]
        if self.instrument_name == "harp":
            side_cap, side_color = self._side_caption()
            buttons += [
                dict(id="side", kind="side", group=1, badge=self._side_badge(),
                     active=False, on_click=self._swap_harp_side,
                     caption=side_cap, caption_color=side_color),
                dict(id="lock", kind="lock", group=1, active=self.harp.is_position_locked,
                     filled=self.harp.is_position_locked, accent=T.TEAL,
                     on_click=self._toggle_harp_lock),
            ]
        return buttons

    def panel_layout(self, w, h):
        if self.instrument_name == "piano":
            return "left", self.piano.keys_top(h) - 18 - PANEL_H
        side = "left" if self.harp.screen_side == "right" else "right"
        return side, h - T.STATUS_H - 12 - PANEL_H

    # --------------------------------------------------
    # 연주 입력
    # --------------------------------------------------

    def on_played(self, midis):
        midis = [int(m) for m in midis]
        if not midis:
            return
        for m in midis:
            self.player.play_note(m)

        # 게임 모드에서는 입력 음을 정답과 비교하고 일반 녹음/삽입은 하지 않는다.
        if self.game_mode:
            if not self.game_answered:
                self.game_played_notes.extend(midis)

                # 실제 이번 라운드에 생성된 정답 음표 개수만큼 입력했을 때 판정한다.
                target_count = len(self.game_target_notes)

                if len(self.game_played_notes) >= target_count:
                    self.check_game_answer()

            return

        if self.recorder.is_recording:
            for m in midis:
                self.recorder.add(m)
            return

        view, engine, editor = self.view, self.engine, self.editor
        if view.play_insert_pos is None or engine.state != READY or editor.hum_inserting:
            return

        now = time.perf_counter()
        last_idx = view.play_insert_last_idx
        if (last_idx is not None and 0 <= last_idx < len(engine.notes)
                and now - view.play_insert_last_time <= CHORD_WINDOW_SEC):
            if add_chord_tones(editor, last_idx, midis, self.note_range, self.scale):
                view.on_play_inserted(last_idx, chord_merge=True)
                engine.message = f"Chord {engine.notes[last_idx].name} at #{last_idx + 1}"
            return

        new_idx = insert_played_note(editor, view.play_insert_pos, midis[0],
                                     self.note_range, self.scale, chord=midis[1:])
        if new_idx is not None:
            view.on_play_inserted(new_idx)
            engine.message = f"Inserted {engine.notes[new_idx].name} at #{new_idx + 1}"


    
    # --------------------------------------------------
    # 마우스 · 키
    # --------------------------------------------------

    def on_mouse(self, event, x, y, flags, param):
        menu_was_open = self.view.menu_open
        self.view._on_mouse(event, x, y, flags, param)
        if menu_was_open and event == cv2.EVENT_LBUTTONDOWN:
            return
        self.instrument.handle_mouse(event, x, y, flags, param)

    def handle_key(self, raw_key):
        key = raw_key & 0xFF
        view = self.view
        is_piano = self.instrument_name == "piano"

        if raw_key in RIGHT_KEYS:
            if is_piano:
                self.piano.start_slide(1)
            return
        if raw_key in LEFT_KEYS:
            if is_piano:
                self.piano.start_slide(-1)
            return
        if raw_key in PAGEUP_KEYS:
            if is_piano:
                self.piano.change_octave(1)
            else:
                self.harp.shift_octave(1, manual=True)
            return
        if raw_key in PAGEDOWN_KEYS:
            if is_piano:
                self.piano.change_octave(-1)
            else:
                self.harp.shift_octave(-1, manual=True)
            return
        if raw_key in HOME_KEYS:
            if is_piano:
                self.piano.jump_to_lowest()
            return
        if raw_key in END_KEYS:
            if is_piano:
                self.piano.jump_to_highest()
            return
        if raw_key in UP_KEYS:
            if view.hover is not None:
                self.editor.change_duration(view.hover, longer=True)
            return
        if raw_key in DOWN_KEYS:
            if view.hover is not None:
                self.editor.change_duration(view.hover, longer=False)
            return

        if key == 27:
            if view.menu_open:
                view.menu_open = False
            elif view.plus_menu_pos is not None:
                view.close_plus_menu()
            elif view.play_insert_pos is not None:
                view.stop_play_insert()
            else:
                self.running = False
        elif key == ord(" "):
            view.stop_play_insert(silent=True)
            self.engine.toggle_play()
        elif key in (ord("d"), ord("D")) and not is_piano:
            self.harp_debug = not self.harp_debug
            self.engine.message = "Finger debug ON" if self.harp_debug else "Finger debug OFF"

    # --------------------------------------------------
    # 루프
    # --------------------------------------------------

    def run(self):
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        try:
            while self.running:
                frame = self.camera.get_frame()
                if frame is None:
                    break
                h, w = frame.shape[:2]

                # 하프: 얼굴 인식은 손 뼈대를 그리기 전의 깨끗한 프레임으로
                if self.instrument_name == "harp":
                    self._update_harp_side(frame, w)
                hand_data = self.tracker.process(frame)

                notes = self.engine.notes
                idx = self.engine.playing_index()
                if idx is not None and 0 <= idx < len(notes) and not getattr(notes[idx], "rest", False):
                    playing_group = note_midis(notes[idx])
                    upcoming = [note_midis(n) for n in notes[idx + 1:]
                                if not getattr(n, "rest", False)][:FOLLOW_LOOKAHEAD]
                else:
                    playing_group, upcoming = None, []

                if self.instrument_name == "piano":
                    if not self.piano.animation.is_sliding:
                        pressed = self.piano_input.update(hand_data, self.piano)
                        self.piano.highlight_notes(pressed)
                        self.on_played(pressed)
                    self.piano.follow_humming_note(playing_group, upcoming)
                    self.piano.highlight_humming_note(playing_group)
                    frame = self.piano.draw(frame)
                else:
                    events = self.harp_input.update(hand_data, self.harp, w)
                    self.on_played([ev.midi for ev in events])
                    self.harp.follow_humming_note(playing_group, upcoming)
                    self.harp.highlight_humming_note(playing_group)
                    frame = self.harp.draw(frame)
                    self.harp_input.draw(frame, self.harp, debug=self.harp_debug)
                    if self.harp_debug and self.body_tracker is not None:
                        self.body_tracker.draw(frame)

                self.editor.update()
                side, py = self.panel_layout(w, h)
                self.view.set_panel(self.panel_buttons(), side, py)
                self.view.draw(frame)
                self.editor.draw(frame, self.view)
                cv2.imshow(WINDOW, frame)

                if self.pending_game:
                    self.pending_game = False
                    self.enter_game_mode()

                if self.pending_instrument:
                    name, self.pending_instrument = self.pending_instrument, None
                    self.set_instrument(name)

                
                raw_key = cv2.waitKeyEx(1)
                if raw_key != -1:
                    self.handle_key(raw_key)
        finally:
            self.close()

    def close(self):
        for fn in (self.engine.stop, self.player.close, self.camera.release, self.tracker.close):
            try:
                fn()
            except Exception:
                pass
        if self.body_tracker is not None and hasattr(self.body_tracker, "close"):
            try:
                self.body_tracker.close()
            except Exception:
                pass
        cv2.destroyAllWindows()


def main():
    VirtualInstrumentApp(START_INSTRUMENT).run()


if __name__ == "__main__":
    main()