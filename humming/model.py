"""허밍 엔진이 주고받는 데이터 형태. numpy 없이 순수 파이썬만 사용."""
from dataclasses import dataclass, field, asdict
from typing import List, Optional
import json

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SOLFEGE = ["도", "도#", "레", "레#", "미", "파", "파#", "솔", "솔#", "라", "라#", "시"]

REST_MIN_MS = 150     # 이보다 짧은 무음은 쉼으로 만들지 않고 앞 음 길이에 붙인다
REST_MAX_MS = 1500    # 긴 무음도 쉼 하나를 이 길이까지만 둔다 (띠가 길게 벌어지지 않게)


def midi_to_name(midi: int) -> str:
    """60 -> 'C4'"""
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def midi_to_solfege(midi: int) -> str:
    """60 -> '도4'"""
    return f"{SOLFEGE[midi % 12]}{midi // 12 - 1}"


@dataclass
class Note:
    midi: int                 # 엔진이 1차로 판단한 음 (정수 MIDI 번호, C4 = 60). 화음이면 근음(가장 낮은 음)
    midi_float: float         # 실제 측정된 음높이 (소수). 후보 계산의 근거
    start_ms: int             # 녹음 시작 기준 시작 시각
    duration_ms: int          # 음 길이
    confidence: float         # 0~1, 높을수록 확실
    candidates: List[int] = field(default_factory=list)  # 대안 음 2개
    selected: Optional[int] = None    # 사용자가 고른 음. None이면 midi 그대로
    flags: List[str] = field(default_factory=list)       # "short", "unstable", "low_conf", "octave_jump", "borderline"
    octave_hint: int = 0      # +1 / -1 이면 한 옥타브 위/아래 후보 근거 있음
    rest: bool = False        # True면 쉼(무음) 구간: 띠에는 칸으로 보이지만 재생 시 소리를 내지 않는다
    chord: List[int] = field(default_factory=list)       # 근음과 함께 동시에 울리는 다른 음들 (화음)

    @property
    def final_midi(self) -> int:
        return self.midi if self.selected is None else self.selected

    @property
    def chord_midis(self) -> List[int]:
        """이 칸에서 동시에 울리는 모든 음 (낮은 음부터). 쉼이면 빈 목록."""
        if self.rest:
            return []
        return sorted(set([self.final_midi] + [int(m) for m in self.chord]))

    @property
    def is_chord(self) -> bool:
        return len(self.chord_midis) > 1

    @property
    def name(self) -> str:
        if self.rest:
            return "Rest"
        if self.is_chord:
            return "+".join(midi_to_name(m) for m in self.chord_midis)
        return midi_to_name(self.final_midi)

    @property
    def solfege(self) -> str:
        if self.rest:
            return "쉼"
        if self.is_chord:
            return "+".join(midi_to_solfege(m) for m in self.chord_midis)
        return midi_to_solfege(self.final_midi)

    @property
    def uncertain(self) -> bool:
        return (not self.rest) and len(self.flags) > 0

    def options(self) -> List[int]:
        """화면에 보여 줄 3개: 원래 음 + 후보 2개 (쉼은 후보 없음, 화음은 근음 기준)"""
        if self.rest:
            return []
        return [self.midi] + list(self.candidates)


def make_rest(start_ms: int, duration_ms: int) -> Note:
    """쉼(무음) 음표 하나를 만든다."""
    return Note(midi=0, midi_float=0.0, start_ms=int(start_ms), duration_ms=int(duration_ms),
                confidence=1.0, candidates=[], flags=[], rest=True)


def fill_rests(notes: List[Note], min_rest_ms: int = REST_MIN_MS, max_rest_ms: int = REST_MAX_MS,
               trim_lead: bool = True) -> List[Note]:
    """음 사이의 빈 시간을 없애고 띠를 빈틈없이 다시 배치한다.

    - 짧은 무음(< min_rest_ms): 앞 음 길이에 붙인다
    - 긴 무음: 다음 음 바로 앞에 쉼(rest) 음표 하나로 넣는다 (최대 max_rest_ms)
    - 겹치는 음: 앞 음을 다음 음 시작에서 자른다
    - trim_lead=True 이면 첫 음 앞의 무음은 버린다 (첫 음이 0ms)
    기존 쉼 음표는 버리고, 소리 나는 음들의 원래 시각으로 다시 계산한다.
    """
    sounding = sorted((n for n in notes if not n.rest), key=lambda n: n.start_ms)
    if not sounding:
        return []
    orig = [(n.start_ms, n.start_ms + n.duration_ms) for n in sounding]

    out: List[Note] = []
    t = 0 if trim_lead else orig[0][0]
    prev: Optional[Note] = None
    prev_end = orig[0][0]
    for n, (s, e) in zip(sounding, orig):
        if prev is not None:
            gap = s - prev_end
            if gap >= min_rest_ms:
                rest_ms = min(gap, max_rest_ms)
                out.append(make_rest(t, rest_ms))
                t += rest_ms
            elif gap > 0:
                prev.duration_ms += gap
                t += gap
            elif gap < 0:
                cut = min(-gap, prev.duration_ms - 50)
                if cut > 0:
                    prev.duration_ms -= cut
                    t -= cut
        n.start_ms = int(t)
        out.append(n)
        t += n.duration_ms
        prev = n
        prev_end = e
    return out


@dataclass
class HummingResult:
    notes: List[Note]
    sample_rate: int
    duration_ms: int

    def to_payload(self) -> List[dict]:
        """악기 엔진(피아노·하프)에 넘기는 최종 데이터. 선택이 반영된 값만 담는다."""
        return [
            {"midi": n.final_midi, "name": n.name, "solfege": n.solfege,
             "start_ms": n.start_ms, "duration_ms": n.duration_ms, "rest": n.rest,
             "chord": n.chord_midis}
            for n in self.notes
        ]

    def save_json(self, path: str) -> None:
        data = {"sample_rate": self.sample_rate, "duration_ms": self.duration_ms,
                "notes": [asdict(n) for n in self.notes]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def load_json(path: str) -> "HummingResult":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return HummingResult([Note(**n) for n in data["notes"]],
                             data["sample_rate"], data["duration_ms"])
