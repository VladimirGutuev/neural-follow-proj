import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def classify_gesture(hand_landmarks) -> str:
    lm = hand_landmarks.landmark
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    fingers_up = sum(1 for t, p in zip(tips, pips) if lm[t].y < lm[p].y)
    is_right = lm[17].x < lm[5].x
    thumb_up = lm[4].x < lm[3].x if is_right else lm[4].x > lm[3].x
    total = fingers_up + (1 if thumb_up else 0)
    return {0: "fist", 1: "one", 2: "two", 3: "three", 4: "four", 5: "palm"}.get(total, "unknown")


def hands_to_dict(landmarks_list) -> list[dict]:
    return [
        {"landmarks": [{"x": lm.x, "y": lm.y, "z": lm.z} for lm in h.landmark]}
        for h in landmarks_list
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
                result["hands"] = hands_to_dict(res.multi_hand_landmarks)
                result["gestures"] = [classify_gesture(h) for h in res.multi_hand_landmarks]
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
