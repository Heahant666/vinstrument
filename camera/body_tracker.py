"""사용자 상체 위치 추정 (하프 좌/우 자동 배치용). OpenCV 내장 Haar 얼굴 검출기 — 추가 다운로드 없음.

얼굴 중심 x ≈ 상체 중심 x 로 본다. '사용자가 화면 어느 쪽에 있나'만 필요하다.

인식률을 높인 점
  - 검출 영상 크기를 화면 너비 기준(detect_width)으로 정한다 (예전: 0.25배 고정 → 원본 기준 96px보다 작은 얼굴을 놓침)
  - 최소 얼굴 크기 = 화면 높이의 min_face_ratio
  - CLAHE로 밝기 보정 (역광·어두운 방)
  - 정면 얼굴을 못 찾으면 옆얼굴(profile, 좌우 둘 다)로 한 번 더
  - 여러 얼굴이면 크고 직전 위치에 가까운 얼굴
  - 잠깐 못 찾아도 forget_sec 동안은 마지막 위치를 유지 (손이 얼굴을 가리는 순간 등)
main.py는 손 뼈대를 그리기 전의 깨끗한 프레임으로 process()를 부른다.
"""
import time

import cv2

from ui import theme as T


class BodyTracker:
    def __init__(self, every_n_frames=2, detect_width=480, smooth=0.4, forget_sec=2.0,
                 min_face_ratio=0.06, use_profile=True):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.frontal = cv2.CascadeClassifier(path)
        if self.frontal.empty():
            raise FileNotFoundError(f"얼굴 검출기 파일을 열 수 없습니다: {path}")
        self.profile = None
        if use_profile:
            prof = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
            self.profile = None if prof.empty() else prof
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self.every = max(1, int(every_n_frames))   # N 프레임마다 한 번만 검출 (속도)
        self.detect_width = detect_width           # 검출은 이 너비로 줄인 영상에서
        self.smooth = smooth                       # 0~1, 클수록 새 값에 빨리 따라감
        self.forget_sec = forget_sec               # 이만큼 못 찾으면 '없음'
        self.min_face_ratio = min_face_ratio

        self._count = 0
        self._last_seen = -1e9
        self.center_x = None             # 얼굴 중심 x, 화면 너비 기준 0~1
        self.box = None                  # (x, y, w, h) 원본 프레임 픽셀
        self.source = None               # "face" / "profile"

    def reset(self):
        self._count = 0
        self._last_seen = -1e9
        self.center_x = self.box = self.source = None

    def _pick(self, faces, sw):
        prev = self.center_x

        def score(f):
            x, y, w, h = f
            area = float(w * h)
            if prev is None:
                return area
            cx = (x + w / 2.0) / sw
            return area * (1.0 - 0.6 * min(1.0, abs(cx - prev) * 2.0))

        x, y, w, h = max(faces, key=score)
        return int(x), int(y), int(w), int(h)

    def _detect(self, gray, min_side):
        sw = gray.shape[1]
        kw = dict(scaleFactor=1.15, minNeighbors=4, minSize=(min_side, min_side))
        faces = self.frontal.detectMultiScale(gray, **kw)
        if len(faces):
            return self._pick(faces, sw) + ("face",)
        if self.profile is not None:
            faces = self.profile.detectMultiScale(gray, **kw)
            if len(faces):
                return self._pick(faces, sw) + ("profile",)
            flipped = cv2.flip(gray, 1)
            faces = self.profile.detectMultiScale(flipped, **kw)
            if len(faces):
                faces = [(sw - x - w, y, w, h) for (x, y, w, h) in faces]
                return self._pick(faces, sw) + ("profile",)
        return None

    def process(self, frame):
        """매 프레임 호출. {"detected", "center_x"(0~1 또는 None), "box", "source", "age"} 반환. 프레임에 그리지 않는다."""
        now = time.perf_counter()
        self._count += 1
        if self._count % self.every == 0:
            h, w = frame.shape[:2]
            scale = min(1.0, self.detect_width / float(w))
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else frame
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gray = self.clahe.apply(gray)
            min_side = max(18, int(gray.shape[0] * self.min_face_ratio))
            found = self._detect(gray, min_side)
            if found is not None:
                x, y, fw, fh, src = found
                cx = (x + fw / 2.0) / gray.shape[1]
                if self.center_x is None:
                    self.center_x = cx
                else:
                    self.center_x = self.center_x * (1.0 - self.smooth) + cx * self.smooth
                self.box = tuple(int(round(v / scale)) for v in (x, y, fw, fh))
                self.source = src
                self._last_seen = now
            elif self.center_x is not None and now - self._last_seen > self.forget_sec:
                self.center_x = self.box = self.source = None

        cx = None if self.center_x is None else float(self.center_x)
        return {"detected": cx is not None, "center_x": cx, "box": self.box,
                "source": self.source, "age": now - self._last_seen}

    def draw(self, frame):
        """디버그용(main의 d 키): 얼굴 상자 + 사용자 위치 표시."""
        h, w = frame.shape[:2]
        if self.box:
            x, y, bw, bh = self.box
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), T.SOFT_BLUE, 1, T.LINE)
            T.text(frame, self.source or "", (x + 4, y - 6), 0.38, T.SOFT_BLUE)
        if self.center_x is not None:
            ux = int(self.center_x * w)
            cv2.line(frame, (ux, h - 60), (ux, h - 34), T.SOFT_BLUE, 2, T.LINE)
        return frame
