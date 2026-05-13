import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def _dist3(a, b) -> float:
    dx, dy, dz = a.x - b.x, a.y - b.y, a.z - b.z
    return (dx * dx + dy * dy + dz * dz) ** 0.5


def _cos_at(lm, a: int, b: int, c: int) -> float:
    """Cos угла в точке b между лучами (b→a) и (b→c) в 3D."""
    v1x, v1y, v1z = lm[a].x - lm[b].x, lm[a].y - lm[b].y, lm[a].z - lm[b].z
    v2x, v2y, v2z = lm[c].x - lm[b].x, lm[c].y - lm[b].y, lm[c].z - lm[b].z
    n1 = (v1x * v1x + v1y * v1y + v1z * v1z) ** 0.5
    n2 = (v2x * v2x + v2y * v2y + v2z * v2z) ** 0.5
    if n1 == 0 or n2 == 0:
        return 1.0
    return (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2)


def _finger_extended(lm, mcp: int, pip: int, tip: int) -> bool:
    """Палец выпрямлен, если угол в PIP-суставе близок к 180°.
    cos ≈ −1 → прямой; cos ≈ 0 → согнут под прямым углом; cos > 0 → сильно согнут.
    Порог cos < −0.3 = угол > ~108° = палец вытянут или почти вытянут.
    """
    return _cos_at(lm, mcp, pip, tip) < -0.3


def _thumb_extended(lm) -> bool:
    """Большой палец прижат к ладони, если его кончик (4) находится близко к
    центру ладони (MCP среднего, lm[9]). Отведён — если далеко.
    Нормируем на ширину ладони (5 → 17).

    Это работает, потому что прижатый большой пересекает ладонь и его кончик
    оказывается ровно у центра. А когда он отведён в сторону (как в «5»,
    «лайке» и т.п.) — кончик уходит за пределы ладони.
    """
    d_to_center = _dist3(lm[4], lm[9])
    palm_w = _dist3(lm[5], lm[17])
    if palm_w == 0:
        return False
    return d_to_center / palm_w > 0.9


def fingers_state(hand_landmarks) -> dict:
    """Возвращает состояние каждого пальца — для отладки / UI."""
    lm = hand_landmarks.landmark
    return {
        "thumb":  _thumb_extended(lm),
        "index":  _finger_extended(lm, 5,  6,  8),
        "middle": _finger_extended(lm, 9,  10, 12),
        "ring":   _finger_extended(lm, 13, 14, 16),
        "pinky":  _finger_extended(lm, 17, 18, 20),
    }


def classify_gesture(hand_landmarks) -> str:
    s = fingers_state(hand_landmarks)
    total = sum(s.values())
    return {0: "fist", 1: "one", 2: "two", 3: "three", 4: "four", 5: "palm"}.get(total, "unknown")


def hands_to_dict(landmarks_list, world_list=None) -> list[dict]:
    """landmarks_list — нормированные image coords (для рисования / координат курсора).
    world_list — 3D в метрах относительно центра ладони (для классификации жестов).
    Если world_list нет — используем image coords (fallback).
    """
    world_list = world_list or landmarks_list
    return [
        {
            "landmarks": [{"x": lm.x, "y": lm.y, "z": lm.z} for lm in h.landmark],
            "fingers": fingers_state(w),
        }
        for h, w in zip(landmarks_list, world_list)
    ]


class Detectors:
    def __init__(self) -> None:
        self.hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.face = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.6)
        self.pose = mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.5)

    def close(self) -> None:
        self.hands.close()
        self.face.close()
        self.pose.close()

    def process(self, frame_bgr: np.ndarray, mode: str, draw: bool = True) -> tuple[np.ndarray, dict]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result: dict = {"mode": mode}

        if mode == "hands":
            res = self.hands.process(rgb)
            if res.multi_hand_landmarks:
                world = res.multi_hand_world_landmarks or res.multi_hand_landmarks
                result["hands"] = hands_to_dict(res.multi_hand_landmarks, world)
                result["gestures"] = [classify_gesture(h) for h in world]
                if draw:
                    for h in res.multi_hand_landmarks:
                        mp_draw.draw_landmarks(
                            frame_bgr, h, mp_hands.HAND_CONNECTIONS,
                            mp_styles.get_default_hand_landmarks_style(),
                            mp_styles.get_default_hand_connections_style(),
                        )
            else:
                result["hands"] = []
                result["gestures"] = []

        elif mode == "face":
            res = self.face.process(rgb)
            if res.multi_face_landmarks:
                f = res.multi_face_landmarks[0]
                result["face"] = {"landmarks_count": len(f.landmark)}
                if draw:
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
