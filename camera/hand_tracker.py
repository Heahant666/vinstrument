import cv2
import mediapipe as mp
import time  # 영상의 프레임 시간 관리
from pathlib import Path  # 모델 파일의 경로 관리


class HandTracker:
    """MediaPipe 손 인식.

    손마다 넘기는 값
      - fingers:      손가락 끝 {이름: {"pixel", "normalized", "active"}}
      - landmarks:    21점 픽셀 좌표 [(x, y), ...]
      - landmarks_3d: 21점 (x 픽셀, y 픽셀, 깊이 z * 화면 너비)
      - world:        21점 실제 3D 좌표(미터, 손 중심 기준). 손가락 펴짐/구부림 판정에 쓴다
      - palm_center:  손바닥 중심 픽셀

    inactive_fingers: 현재 악기에서 쓰지 않는 손가락 이름 집합 (예: 하프 → {"pinky"}).
      - 좌표는 그대로 넘기되 "active": False 로 표시하고, 화면에는 회색 작은 점으로만 그린다.
      - 실제 입력 제외는 input/harp_input.py(+ instruments.harp.active_fingertips)가 담당한다.

    style
      - "default": 기존 표시 (파란 뼈대 + 초록 관절 + 손끝 빨간 점·이름)
      - "subtle":  옅은 회색 뼈대만. 손끝 상태 표시(펴짐/구부림)는 harp_input.draw()가 그린다
    """

    def __init__(self):
        model_path = (
            Path(__file__).resolve().parent.parent
            / "assets"
            / "hand_landmarker.task"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"모델 파일을 찾을 수 없습니다: {model_path}"
            )

        base_options = mp.tasks.BaseOptions(
            model_asset_path=str(model_path)
        )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = (
            mp.tasks.vision.HandLandmarker.create_from_options(options)
        )

        self.start_time = time.perf_counter()
        self.last_timestamp = -1

        # 손가락 이름과 각 손가락 끝 랜드마크 번호
        self.finger_tips = {
            "thumb": 4,
            "index": 8,
            "middle": 12,
            "ring": 16,
            "pinky": 20
        }

        # 현재 악기에서 쓰지 않는 손가락 (main.py가 악기에 맞춰 설정)
        self.inactive_fingers = set()

        # 화면 표시 방식 (main.py가 악기에 맞춰 설정)
        self.style = "default"

        # 손 관절을 연결하는 선
        self.connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

    def _draw_skeleton(self, frame, points):
        subtle = self.style == "subtle"
        line_color = (150, 150, 150) if subtle else (255, 0, 0)
        line_thick = 1 if subtle else 2
        joint_color = (185, 185, 185) if subtle else (0, 255, 0)
        joint_r = 2 if subtle else 4

        for start, end in self.connections:
            cv2.line(
                frame,
                points[start],
                points[end],
                line_color,
                line_thick,
                cv2.LINE_AA
            )

        for point in points:
            cv2.circle(
                frame, point, joint_r, joint_color, -1
            )

    def _draw_tip(self, frame, finger_name, x, y, active):
        if self.style == "subtle":
            if not active:
                cv2.circle(frame, (x, y), 3, (120, 120, 120), -1, cv2.LINE_AA)
            return

        if active:
            cv2.circle(
                frame, (x, y), 9, (0, 0, 255), -1
            )
            cv2.putText(
                frame,
                finger_name,
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                1
            )
        else:
            # 쓰지 않는 손가락: 회색 작은 점만
            cv2.circle(
                frame, (x, y), 6, (140, 140, 140), -1
            )

    def process(self, frame):
        h, w, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(
            (time.perf_counter() - self.start_time) * 1000
        )
        timestamp_ms = max(
            timestamp_ms, self.last_timestamp + 1
        )
        self.last_timestamp = timestamp_ms

        results = self.detector.detect_for_video(
            mp_image, timestamp_ms
        )

        hand_data = {
            "detected": False,
            "frame_size": {
                "width": w,
                "height": h
            },
            "hands": []
        }

        if not results.hand_landmarks:
            return hand_data

        world_all = getattr(results, "hand_world_landmarks", None) or []

        for hand_index, landmarks in enumerate(results.hand_landmarks):

            handedness = "Unknown"
            if hand_index < len(results.handedness):
                handedness = (
                    results.handedness[hand_index][0].category_name
                )

            # 좌우반전 때문에 손 종류 재정의
            if handedness == "Left":
                handedness = "Right"
            elif handedness == "Right":
                handedness = "Left"

            points = []
            points_3d = []
            for landmark in landmarks:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                points.append((x, y))
                points_3d.append((landmark.x * w, landmark.y * h, landmark.z * w))

            world = None
            if hand_index < len(world_all):
                world = [(lm.x, lm.y, lm.z) for lm in world_all[hand_index]]

            self._draw_skeleton(frame, points)

            fingers = {}

            for finger_name, landmark_id in self.finger_tips.items():

                landmark = landmarks[landmark_id]
                x, y = points[landmark_id]
                active = finger_name not in self.inactive_fingers

                fingers[finger_name] = {
                    "pixel": (x, y),
                    "normalized": (landmark.x, landmark.y),
                    "active": active
                }

                self._draw_tip(frame, finger_name, x, y, active)

            # 손바닥 중심: 손목(0)과 MCP 관절(5, 9, 13, 17)의 평균
            palm_ids = (0, 5, 9, 13, 17)
            palm_center = (
                int(sum(points[i][0] for i in palm_ids) / len(palm_ids)),
                int(sum(points[i][1] for i in palm_ids) / len(palm_ids))
            )

            one_hand = {
                "handedness": handedness,
                "fingers": fingers,
                "palm_center": palm_center,
                "landmarks": points,
                "landmarks_3d": points_3d,
                "world": world
            }

            hand_data["hands"].append(one_hand)
            hand_data["detected"] = len(hand_data["hands"]) > 0

        return hand_data

    def close(self):
        self.detector.close()
