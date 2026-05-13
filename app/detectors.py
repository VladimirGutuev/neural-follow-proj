import os
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def overlay_transparent(background, overlay, x, y):
    bg_h, bg_w, _ = background.shape
    ol_h, ol_w, ol_channels = overlay.shape
    if ol_channels == 4:
        y1, y2 = max(0, y), min(bg_h, y + ol_h)
        x1, x2 = max(0, x), min(bg_w, x + ol_w)
        y1o, y2o = max(0, -y), min(ol_h, bg_h - y)
        x1o, x2o = max(0, -x), min(ol_w, bg_w - x)
        if y1 >= y2 or x1 >= x2 or y1o >= y2o or x1o >= x2o:
            return background
        alpha = overlay[y1o:y2o, x1o:x2o, 3] / 255.0
        alpha_inv = 1.0 - alpha
        for c in range(3):
            background[y1:y2, x1:x2, c] = (alpha * overlay[y1o:y2o, x1o:x2o, c] +
                                            alpha_inv * background[y1:y2, x1:x2, c])
    return background

from mediapipe.framework.formats import landmark_pb2
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

mp_hands_sol = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

GESTURE_MODEL_PATH = Path(__file__).parent / "models" / "gesture_recognizer.task"

# Canned-категории модели → наши имена.
_CANNED_MAP = {
    "Closed_Fist": "fist",
    "Pointing_Up": "one",
    "Victory":     "two",
    "Open_Palm":   "palm",
}


def _dist3(a, b) -> float:
    dx, dy, dz = a.x - b.x, a.y - b.y, a.z - b.z
    return (dx * dx + dy * dy + dz * dz) ** 0.5


def _cos_at(lm, a: int, b: int, c: int) -> float:
    v1x, v1y, v1z = lm[a].x - lm[b].x, lm[a].y - lm[b].y, lm[a].z - lm[b].z
    v2x, v2y, v2z = lm[c].x - lm[b].x, lm[c].y - lm[b].y, lm[c].z - lm[b].z
    n1 = (v1x * v1x + v1y * v1y + v1z * v1z) ** 0.5
    n2 = (v2x * v2x + v2y * v2y + v2z * v2z) ** 0.5
    if n1 == 0 or n2 == 0:
        return 1.0
    return (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2)


def _finger_extended(lm, mcp: int, pip: int, tip: int) -> bool:
    return _cos_at(lm, mcp, pip, tip) < -0.3


def _thumb_extended(lm) -> bool:
    d_to_center = _dist3(lm[4], lm[9])
    palm_w = _dist3(lm[5], lm[17])
    if palm_w == 0:
        return False
    return d_to_center / palm_w > 0.9


def fingers_state(landmarks) -> dict:
    return {
        "thumb":  _thumb_extended(landmarks),
        "index":  _finger_extended(landmarks, 5,  6,  8),
        "middle": _finger_extended(landmarks, 9,  10, 12),
        "ring":   _finger_extended(landmarks, 13, 14, 16),
        "pinky":  _finger_extended(landmarks, 17, 18, 20),
    }


def _fallback_by_count(world_landmarks) -> str:
    """Fallback, когда canned-модель вернула None / неизвестный жест.
    Не падаем в "unknown" — это рвёт штрих при рисовании.
    """
    s = fingers_state(world_landmarks)
    return {0: "fist", 1: "one", 2: "two", 3: "three", 4: "four", 5: "palm"}.get(sum(s.values()), "unknown")


def _landmarks_to_proto(landmarks) -> landmark_pb2.NormalizedLandmarkList:
    """Обернуть Tasks-landmarks для совместимости с drawing_utils."""
    proto = landmark_pb2.NormalizedLandmarkList()
    proto.landmark.extend([
        landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z)
        for lm in landmarks
    ])
    return proto


class Detectors:
    def __init__(self, *, video_mode: bool = True) -> None:
        if not GESTURE_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Gesture model not found at {GESTURE_MODEL_PATH}. "
                f"Download it from https://storage.googleapis.com/mediapipe-models/"
                f"gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
            )
        self.video_mode = video_mode
        # Передаём модель буфером, а не путём: MediaPipe Tasks на Windows
        # некорректно резолвит абсолютные пути с диском (склеивает с site-packages).
        opts = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=GESTURE_MODEL_PATH.read_bytes()),
            running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.gesture = vision.GestureRecognizer.create_from_options(opts)
        self.face = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.6)
        self.pose = mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.5)
        mask_path = os.path.join(os.path.dirname(__file__), "static", "spiderman_mask.png")
        self.spider_mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

    def close(self) -> None:
        self.gesture.close()
        self.face.close()
        self.pose.close()

    def _process_hands(self, frame_bgr: np.ndarray, rgb: np.ndarray, draw: bool) -> dict:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.video_mode:
            ts_ms = int(time.monotonic() * 1000)
            res = self.gesture.recognize_for_video(mp_image, ts_ms)
        else:
            res = self.gesture.recognize(mp_image)

        hands_payload: list[dict] = []
        gestures_out: list[str] = []
        n = len(res.hand_landmarks)

        for i in range(n):
            image_lms = res.hand_landmarks[i]
            world_lms = res.hand_world_landmarks[i] if i < len(res.hand_world_landmarks) else image_lms

            canned = res.gestures[i][0].category_name if i < len(res.gestures) and res.gestures[i] else ""
            mapped = _CANNED_MAP.get(canned)
            if mapped is None:
                # Google вернула None / Thumb_Up / ILoveYou / etc — добираем по landmarks,
                # чтобы рисование не рвалось при невнятной позе.
                mapped = _fallback_by_count(world_lms)
            gestures_out.append(mapped)

            hands_payload.append({
                "landmarks": [{"x": lm.x, "y": lm.y, "z": lm.z} for lm in image_lms],
                "fingers": fingers_state(world_lms),
                "canned": canned,
            })

            if draw:
                mp_draw.draw_landmarks(
                    frame_bgr, _landmarks_to_proto(image_lms),
                    mp_hands_sol.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

        return {"hands": hands_payload, "gestures": gestures_out}

    def process(self, frame_bgr: np.ndarray, mode: str, draw: bool = True) -> tuple[np.ndarray, dict]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result: dict = {"mode": mode}

        if mode == "hands":
            result.update(self._process_hands(frame_bgr, rgb, draw))

        elif mode == "face":
            res = self.face.process(rgb)
            if res.multi_face_landmarks:
                f = res.multi_face_landmarks[0]
                result["face"] = {"landmarks_count": len(f.landmark)}
                if draw:
                    img_h, img_w, _ = frame_bgr.shape
                    lm = f.landmark

                    pt_forehead = np.array([lm[10].x  * img_w, lm[10].y  * img_h])
                    pt_chin     = np.array([lm[152].x * img_w, lm[152].y * img_h])
                    pt_left     = np.array([lm[234].x * img_w, lm[234].y * img_h])
                    pt_right    = np.array([lm[454].x * img_w, lm[454].y * img_h])

                    cx = (pt_left[0] + pt_right[0]) / 2
                    cy = (pt_forehead[1] + pt_chin[1]) / 2
                    face_w = np.linalg.norm(pt_right - pt_left) * 1.4
                    face_h = np.linalg.norm(pt_chin - pt_forehead) * 1.3

                    if face_w > 10 and face_h > 10 and getattr(self, "spider_mask", None) is not None:
                        dx = pt_right[0] - pt_left[0]
                        dy = pt_right[1] - pt_left[1]
                        angle = np.arctan2(dy, dx)
                        cos_a = np.cos(angle)
                        sin_a = np.sin(angle)
                        hw = face_w / 2
                        hh = face_h / 2

                        dst_pts = np.float32([
                            [cx - hw*cos_a + hh*sin_a, cy - hw*sin_a - hh*cos_a],
                            [cx + hw*cos_a + hh*sin_a, cy + hw*sin_a - hh*cos_a],
                            [cx + hw*cos_a - hh*sin_a, cy + hw*sin_a + hh*cos_a],
                            [cx - hw*cos_a - hh*sin_a, cy - hw*sin_a + hh*cos_a],
                        ])

                        mh, mw = self.spider_mask.shape[:2]
                        src_pts = np.float32([
                            [0,    0   ],
                            [mw-1, 0   ],
                            [mw-1, mh-1],
                            [0,    mh-1],
                        ])

                        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
                        warped = cv2.warpPerspective(self.spider_mask, M, (img_w, img_h),
                                                     flags=cv2.INTER_LINEAR,
                                                     borderMode=cv2.BORDER_CONSTANT,
                                                     borderValue=(0, 0, 0, 0))

                        if warped.shape[2] == 4:
                            alpha = warped[:, :, 3:4] / 255.0
                            for c in range(3):
                                frame_bgr[:, :, c] = (
                                    alpha[:, :, 0] * warped[:, :, c] +
                                    (1 - alpha[:, :, 0]) * frame_bgr[:, :, c]
                                ).astype(np.uint8)
                    else:
                        mp_draw.draw_landmarks(
                            frame_bgr, f, mp_face.FACEMESH_TESSELATION,
                            None, mp_styles.get_default_face_mesh_tesselation_style(),
                        )
            else:
                result["face"] = None

        elif mode == "pose":
            res = self.pose.process(rgb)
            if res.pose_landmarks:
                result["pose"] = [
                    {"x": lm.x, "y": lm.y, "z": lm.z, "v": lm.visibility}
                    for lm in res.pose_landmarks.landmark
                ]
                if draw:
                    mp_draw.draw_landmarks(
                        frame_bgr, res.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
                    )
            else:
                result["pose"] = None

        return frame_bgr, result


VALID_MODES = ("hands", "face", "pose")
