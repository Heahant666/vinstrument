import time


class PianoAnimation:
    """건반 슬라이드 모션.

    창(보이는 건반들)의 논리 위치는 Piano 쪽에서 즉시 바꾸고, 이 객체는 '아직 못 따라온 거리'만
    계산한다. 그래서 1칸·1옥타브·미니맵 점프·자동 슬라이드가 모두 같은 코드로 움직인다.

    움직이는 도중에 새 이동이 들어오면(방향키 연타, 미니맵 드래그, 먼 음으로 자동 이동)
    현재 화면 위치에서 그대로 이어서 새 목표로 미끄러진다. 끊기거나 무시되지 않는다.
    steps는 실수(흰 건반 칸 수)로 다룬다.
    """

    def __init__(self, base_duration=0.18, per_key=0.03, max_duration=0.55):
        self.base_duration = base_duration   # 1칸 이동에 걸리는 기본 시간(초)
        self.per_key = per_key               # 칸이 늘어날 때마다 더해지는 시간
        self.max_duration = max_duration     # 88건반 끝에서 끝까지도 이 시간 안에 끝낸다

        self.is_sliding = False
        self.start_time = 0.0
        self.duration = base_duration
        self.steps = 0.0      # 남은 이동 거리(흰 건반 칸, 양수 = 높은 음 쪽)
        self.direction = 0    # steps의 부호 (기존 코드 호환용)
        self.progress = 0.0   # 0.0 ~ 1.0 (가속·감속 적용 후)
        self._ease_out = False

    def remaining(self) -> float:
        """아직 화면이 못 따라온 거리(칸)."""
        if not self.is_sliding:
            return 0.0
        return self.steps * (1.0 - self.progress)

    def start(self, steps):
        """창이 steps 칸 움직였음을 알린다. 움직이는 중이면 남은 거리에 더해 이어서 움직인다."""
        rem = self.remaining()
        total = float(steps) + rem
        if abs(total) < 1e-3:
            self.reset()
            return False
        self.is_sliding = True
        self.steps = total
        self.direction = 1 if total > 0 else -1
        self.duration = min(self.max_duration, self.base_duration + self.per_key * abs(total))
        self.start_time = time.perf_counter()
        self.progress = 0.0
        self._ease_out = rem != 0.0            # 이어서 움직일 때는 멈칫하지 않게 감속만
        return True

    def update(self):
        """매 프레임 호출. 이번 프레임에 모션이 끝났으면 True."""
        if not self.is_sliding:
            return False
        t = min(1.0, (time.perf_counter() - self.start_time) / self.duration)
        if self._ease_out:
            self.progress = 1.0 - (1.0 - t) ** 3
        else:
            self.progress = t * t * (3.0 - 2.0 * t)
        if t >= 1.0:
            self.is_sliding = False
            self.progress = 1.0
            return True
        return False

    def reset(self):
        self.is_sliding = False
        self.start_time = 0.0
        self.steps = 0.0
        self.direction = 0
        self.progress = 0.0
        self._ease_out = False

    def get_offset(self, key_width):
        """건반을 그릴 때 더할 가로 픽셀. 모션 시작 시 옛 위치에서 출발해 0으로 줄어든다."""
        if not self.is_sliding:
            return 0.0
        return self.steps * key_width * (1.0 - self.progress)
