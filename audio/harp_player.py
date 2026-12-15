"""하프 소리 플레이어. 팀원의 PianoPlayer(스트림·동시 발음·시퀀스 재생·일시정지)를 그대로 상속하고
음색을 만드는 tone()만 Karplus-Strong 현 합성으로 바꾼다. 추가 설치 없음(numpy만).

Karplus-Strong: 현 길이(한 주기)만큼의 짧은 잡음을 계속 되돌리면서 이웃 샘플 평균으로 깎는다.
→ 튕기는 순간은 밝고, 시간이 갈수록 둥글어지며 사라진다. 고음일수록 빨리 사라지는 것도 실제 현과 같다.
"""
import numpy as np

from .piano_player import PianoPlayer

SUSTAIN_AFTER_1S = 0.12   # 1초 뒤 남는 진폭 비율 (크게 하면 더 오래 울림, 예: 0.25)
BRIGHTNESS = 0.6          # 0~1. 낮을수록 부드럽고 둥근 소리, 높을수록 쨍한 소리
VOLUME = 0.4
ATTACK_SEC = 0.003
RELEASE_SEC = 0.05


class HarpPlayer(PianoPlayer):

    def tone(self, midi, duration_ms):
        n = int(self.sr * duration_ms / 1000)
        if n <= 0:
            return np.zeros(0, dtype=np.float32)

        freq = self.midi_to_frequency(midi)
        period = max(2, int(round(self.sr / freq)))          # 현 한 주기의 샘플 수

        # 1) 튕기는 순간의 잡음. 무작위 위상에 '모든 배음이 같은 세기'인 스펙트럼을 주어
        #    기본음이 우연히 약하게 나와 음정이 흐려지는 일을 막는다. BRIGHTNESS로 고배음을 깎는다.
        rng = np.random.default_rng(1000 + int(midi))
        k = np.arange(period // 2 + 1)
        tilt = 1.0 / (1.0 + (k / max(1, period // 2)) ** 2 * (1.0 - BRIGHTNESS) * 12.0)
        tilt[0] = 0.0                                          # DC 제거
        phase = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, k.size))
        buf = np.fft.irfft(tilt * phase, n=period)

        # 2) 주기마다 되돌리며 이웃 평균 + 감쇠 (모든 음이 1초 뒤 비슷한 크기로 남도록 주기별 감쇠 보정)
        gain = SUSTAIN_AFTER_1S ** (period / self.sr)
        out = np.empty(n)
        i = 0
        while i < n:
            m = min(period, n - i)
            out[i:i + m] = buf[:m]
            buf = gain * 0.5 * (buf + np.roll(buf, 1))
            i += m

        # 3) 클릭 방지: 아주 짧은 어택 + 끝에서 페이드 아웃
        t = np.arange(n) / self.sr
        out *= np.minimum(1.0, t / ATTACK_SEC)
        tail = min(n, int(self.sr * RELEASE_SEC))
        if tail > 0:
            out[-tail:] *= np.linspace(1.0, 0.0, tail)

        peak = np.max(np.abs(out))
        if peak > 0:
            out = out / peak
        return (out * VOLUME).astype(np.float32)


if __name__ == "__main__":
    # python -m audio.harp_player  → 도미솔도 아르페지오 시청
    import time
    p = HarpPlayer()
    for m in (60, 64, 67, 72):
        p.play_note(m)
        time.sleep(0.35)
    time.sleep(1.5)
    p.close()
