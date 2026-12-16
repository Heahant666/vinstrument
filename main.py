import cv2
import time
import numpy as np

from camera.camera import Camera
from camera.hand_tracker import HandTracker
from camera.body_tracker import BodyTracker
from instruments.piano import Piano, MIN_MIDI, MAX_MIDI
from instruments.harp import Harp, HARP_NOTES, note_name_to_midi
from humming.engine import HummingEngine, READY
from humming.view import HummingView
from humming.editor import NoteEditor
from humming.live_notes import result_from_recorded
from humming.free_recorder import FreeRecorder
from humming.play_insert import insert_played_note
from input.piano_input import PianoInput
from input.harp_input import HarpInput
from audio.piano_player import PianoPlayer
from audio.harp_player import HarpPlayer

WINDOW = "Virtual Instrument"

# 연주 모드
MODE_FREE_PLAY = "free_play"
MODE_HUMMING = "humming"


def draw_mode_buttons(frame, current_mode):
    """화면 왼쪽 위에 모드 선택 버튼을 표시한다."""
    h, w, _ = frame.shape

    buttons = {
        MODE_FREE_PLAY: (w - 600, 80, w - 450, 120),
        MODE_HUMMING: (w - 440, 80, w - 290, 120),
    }

    for mode, (x1, y1, x2, y2) in buttons.items():
        if mode == current_mode:
            color = (180, 100, 30)  # 선택된 모드
        else:
            color = (60, 60, 60)    # 선택되지 않은 모드

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), WHITE, 2)

        label = "FREE PLAY" if mode == MODE_FREE_PLAY else "HUMMING"
        text_size = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )[0]

        text_x = x1 + (x2 - x1 - text_size[0]) // 2
        text_y = y1 + (y2 - y1 + text_size[1]) // 2

        cv2.putText(
            frame, label, (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 2
        )

    return buttons

# waitKeyEx 방향키 코드: Windows 값 + Linux/Mac 값(65361~65364)
LEFT_KEYS = (2424832, 65361)
UP_KEYS = (2490368, 65362)
RIGHT_KEYS = (2555904, 65363)
DOWN_KEYS = (2621440, 65364)

RED = (0, 0, 255)
WHITE = (255, 255, 255)


def select_instrument():
    window = "Select Instrument"
    while True:
        frame = np.zeros((400, 700, 3), dtype=np.uint8)
        cv2.putText(frame, "SELECT INSTRUMENT", (180, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, WHITE, 2)
        cv2.putText(frame, "1. Piano", (250, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, WHITE, 2)
        cv2.putText(frame, "2. Harp", (250, 270), cv2.FONT_HERSHEY_SIMPLEX, 1, WHITE, 2)
        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("1"):
            cv2.destroyWindow(window)
            return "piano"
        if key == ord("2"):
            cv2.destroyWindow(window)
            return "harp"
        if key in (ord("q"), 27):
            cv2.destroyAllWindows()
            return None


def insert_pos(view, engine, before):
    """단축키 삽입 위치: 마우스를 올린 음의 앞/뒤. 띠 밖이면 맨 뒤."""
    total = len(engine.notes)
    if view.hover is None:
        return total
    return view.hover if before else view.hover + 1


def draw_exit_button(frame):
    """화면 오른쪽 위에 Exit 버튼 표시"""
    h, w, _ = frame.shape
    x1, y1, x2, y2 = w - 120, 80, w - 20, 120
    cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 50, 180), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), WHITE, 2)
    cv2.putText(frame, "EXIT", (x1 + 20, y1 + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    return (x1, y1, x2, y2)


def draw_record_button(frame, recorder):
    """EXIT 아래 녹음 버튼. 녹음 중이면 깜빡이는 빨간 점 + 상단 'REC 00:05 · 3 notes' 배너."""
    h, w, _ = frame.shape
    cx, cy, r = 36, h - 42, 22

    if recorder.is_recording:
        blink = int(time.perf_counter() * 2) % 2 == 0          # 0.5초 간격 깜빡임
        cv2.circle(frame, (cx, cy), r + 6, RED, 2)             # 바깥 테두리
        cv2.circle(frame, (cx, cy), r, RED if blink else (0, 0, 120), -1)
        cv2.putText(frame, "STOP", (cx - 22, cy + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 2)

        # 상단 배너 (반투명 빨강)
        text = f"REC  {int(recorder.elapsed_sec) // 60:02d}:{int(recorder.elapsed_sec) % 60:02d}   {recorder.count} notes"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        bx1, by1 = (w - tw) // 2 - 24, 72
        bx2, by2 = bx1 + tw + 48, by1 + th + 24
        overlay = frame.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (0, 0, 160), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), RED, 2)
        if blink:
            cv2.circle(frame, (bx1 + 14, (by1 + by2) // 2), 6, RED, -1)
        cv2.putText(frame, text, (bx1 + 28, by2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
    else:
        cv2.circle(frame, (cx, cy), r, (0, 0, 200), -1)
        cv2.circle(frame, (cx, cy), r, WHITE, 2)
        cv2.putText(frame, "REC", (cx - 16, cy + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)

    return (cx - r, cy - r, cx + r, cy + r)


def main():
    selected_instrument = select_instrument()
    if selected_instrument is None:
        return False

    # 현재 연주 모드 (기본값: 자유연주)
    current_mode = MODE_FREE_PLAY

    # 모드 버튼 위치
    mode_button_bounds = {}

    camera = Camera()
    tracker = HandTracker()
    body_tracker = BodyTracker() if selected_instrument == "harp" else None

    piano, piano_input = Piano(), PianoInput()
    harp, harp_input = Harp(), HarpInput()
    instrument = piano if selected_instrument == "piano" else harp

    # 악기별 소리 + 후보 음 목록(scale) + 저장 파일 (피아노/하프 데이터는 분리 유지)
    if selected_instrument == "piano":
        player = PianoPlayer()
        note_range = (MIN_MIDI, MAX_MIDI)
        scale = None                                             # 후보 = 반음 위·아래
    else:
        player = HarpPlayer()
        note_range = harp.note_range
        scale = [note_name_to_midi(n) for n in HARP_NOTES]       # 후보 = 이웃 현
    save_path = f"recordings/{selected_instrument}_last_result.json"

    engine = HummingEngine(player=player, min_sec=0, max_sec=15, note_range=note_range)
    editor = NoteEditor(engine)
    recorder = FreeRecorder()
    view = HummingView(
        engine,
        on_add_pick=editor.begin_pick,          # '+' 메뉴 Enter → 기본 도, 방향키로 조절
        on_hum_insert=editor.begin_hum_insert,  # '+' 메뉴 [마이크]
        on_text_insert=editor.insert_text,      # '+' 메뉴 [T], 10음 제한
        on_text_input=lambda text: editor.insert_text(len(editor.notes), text),
        on_delete=editor.delete,
        on_undo=editor.undo,
    )

    exit_button_bounds = (0, 0, 0, 0)
    record_button_bounds = (0, 0, 0, 0)
    exit_clicked = False
    cv2.namedWindow(WINDOW)

    def finish_recording():
        """REC 종료: 녹음한 음을 띠로. 띠가 이미 있으면 그 뒤에 이어 붙인다."""
        recorded = recorder.stop()
        print(f"[REC] stop: {len(recorded)} notes")

        if not recorded:
            print("[REC] nothing played")
            return

        recorded_result = result_from_recorded(
            recorded,
            note_range,
            scale
        )

        if recorded_result is not None:
            success = engine.append_result(recorded_result)

            if success:
                print(
                    f"[REC] appended to timeline: "
                    f"{len(recorded_result.notes)} notes"
                )

    # 마우스 콜백은 창마다 하나뿐 → 허밍과 악기/버튼 둘에게 넘겨 주는 함수로 묶는다
    def on_mouse(event, x, y, flags, param):
        nonlocal exit_clicked, current_mode

        if event == cv2.EVENT_LBUTTONDOWN:
            # 모드 버튼 클릭 확인
            for mode, (x1, y1, x2, y2) in mode_button_bounds.items():
                if x1 <= x <= x2 and y1 <= y <= y2:
                    current_mode = mode
                    print(f"[MODE] {current_mode}")
                    return
                
        view._on_mouse(event, x, y, flags, param)
        instrument.handle_mouse(event, x, y, flags, param)

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        x1, y1, x2, y2 = exit_button_bounds
        if x1 <= x <= x2 and y1 <= y <= y2:
            exit_clicked = True
            return
        
        # 자유연주 모드에서만 녹음 버튼 클릭 처리
        if current_mode == MODE_FREE_PLAY and record_button_bounds is not None:
            x1, y1, x2, y2 = record_button_bounds

            if x1 <= x <= x2 and y1 <= y <= y2:
                if recorder.is_recording:
                    finish_recording()
                else:
                    recorder.start()
                    engine.message = "REC started - play the instrument, click STOP to finish"
                    print("[REC] start")

    cv2.setMouseCallback(WINDOW, on_mouse)

    def on_played(midi):
        """건반/현에서 음이 나왔을 때: 소리 → (REC 중이면 기록) / (커서가 있으면 띠에 삽입)"""
        player.play_note(midi)
        if recorder.is_recording:
            recorder.add(midi)
        elif view.cursor is not None and engine.state == READY:
            new_idx = insert_played_note(editor, view.cursor, midi, note_range, scale)
            if new_idx is not None:
                view.cursor = new_idx
                engine.message = f"Inserted {engine.notes[new_idx].name} after cursor (Z: undo)"

    try:
        while True:
            frame = camera.get_frame()
            if frame is None:
                break

            body = body_tracker.process(frame) if body_tracker else None
            hand_data = tracker.process(frame)
            frame_w = frame.shape[1]

            # 재생 중인 음 + 다음 음들 (자동 슬라이드·하이라이트용)
            playing_index = engine.playing_index()
            notes = engine.notes
            if playing_index is not None and 0 <= playing_index < len(notes):
                midi = notes[playing_index].final_midi
                upcoming = [n.final_midi for n in notes[playing_index + 1: playing_index + 7]]
            else:
                midi, upcoming = None, []

            
            if selected_instrument == "piano":
                # 자유연주 모드에서만 손동작 입력 처리
                if current_mode == MODE_FREE_PLAY:
                    pressed_notes = []
                    if not piano.animation.is_sliding:
                        pressed_notes = piano_input.update(hand_data, piano)
                        piano.highlight_notes(pressed_notes)

                    for m in pressed_notes:
                        on_played(m)

                # 모드 관계없이 자동 연주 위치 표시
               
                piano.follow_humming_note(midi, upcoming)
                piano.highlight_humming_note(midi)

                frame = piano.draw(frame)

            else:
                harp.update_side(body["center_x"] if body else None)

                # 자유연주 모드에서만 손동작 입력 처리
                if current_mode == MODE_FREE_PLAY:
                    for ev in harp_input.update(hand_data, harp, frame_w):
                        on_played(ev.midi)

                # 모드 관계없이 자동 연주 위치 표시
                harp.highlight_humming_note(midi)

                frame = harp.draw(frame)


            # 허밍 UI는 악기·손 위에
            editor.update()
            view.draw(
                frame,
                show_humming_ui=(current_mode == MODE_HUMMING)
            )
            editor.draw(frame, view)
            mode_button_bounds = draw_mode_buttons(frame, current_mode)
            exit_button_bounds = draw_exit_button(frame)
            if current_mode == MODE_FREE_PLAY:
                record_button_bounds = draw_record_button(frame, recorder)
            else:
                record_button_bounds = None
            cv2.imshow(WINDOW, frame)

            raw_key = cv2.waitKeyEx(1)
            if exit_clicked:
                exit_clicked = False
                break
            if raw_key == -1:
                continue
            key = raw_key & 0xFF

            if key == 27:                                   # ESC: 메뉴가 열려 있으면 메뉴만 닫기
                if view.plus_menu_pos is not None:
                    view.close_plus_menu()
                    continue
                break
            if key == 13 and view.enter_pressed():          # '+' 메뉴 + Enter → 기본 도
                continue

            # ---- 직접 고르기 모드 ----
            if editor.pick_at is not None:
                if raw_key in UP_KEYS or key == ord("."):
                    editor.pick_move(+1)
                elif raw_key in DOWN_KEYS or key == ord(","):
                    editor.pick_move(-1)
                elif key == 13:
                    editor.pick_confirm()
                    view.hover = None
                elif key in (ord("c"), ord("C")):
                    editor.pick_cancel()
                continue

            if raw_key in RIGHT_KEYS:
                if selected_instrument == "piano":
                    piano.start_slide(1)
            elif raw_key in LEFT_KEYS:
                if selected_instrument == "piano":
                    piano.start_slide(-1)
            elif key == ord(" "):
                engine.toggle_play()
            elif key in (ord("r"), ord("R")):
                if recorder.is_recording:
                    recorder.stop()
                engine.reset()
                editor.undo_stack.clear()
                view.hover = None
                view.cursor = None
            elif key in (ord("j"), ord("J")):
                engine.save(save_path)
                engine.message = f"Saved {save_path}"
            elif key in (ord("l"), ord("L")):
                engine.load_json(save_path)
            elif raw_key in UP_KEYS and view.hover is not None:
                editor.change_duration(view.hover, longer=True)
            elif raw_key in DOWN_KEYS and view.hover is not None:
                editor.change_duration(view.hover, longer=False)
            elif key in (ord("x"), ord("X")) and view.hover is not None:
                editor.delete(view.hover)
                view.hover = None
            elif key in (ord("z"), ord("Z")):
                editor.undo()
                view.hover = None
            elif key in (ord("i"), ord("I")):
                editor.begin_hum_insert(insert_pos(view, engine, before=(key == ord("I"))))
                view.hover = None
            elif key in (ord("n"), ord("N")):
                editor.begin_pick(insert_pos(view, engine, before=(key == ord("N"))))

    finally:
        engine.stop()
        player.close()
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()
    return True


if __name__ == "__main__":
    while main():
        pass