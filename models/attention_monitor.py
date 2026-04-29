import base64
import math
from typing import Dict, List, Optional

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    np = None

try:
    import mediapipe as mp  # type: ignore
except Exception:  # pragma: no cover
    mp = None


class AttentionMonitor:
    """Estimates attention from face presence and head movement signals."""

    def __init__(self, max_history: int = 10) -> None:
        self.max_history = max_history
        self.nose_history: List = []
        self._cv_available = bool(cv2 is not None and np is not None)
        self.face_mesh = self._build_face_mesh() if self._cv_available else None
        self.face_cascade = (
            cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if self._cv_available
            else None
        )

    def _build_face_mesh(self):
        if mp is None:
            return None
        solutions = getattr(mp, "solutions", None)
        if solutions is None or not hasattr(solutions, "face_mesh"):
            return None
        try:
            return solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        except Exception:
            return None

    def _movement_penalty(self, yaw: float, pitch: float, roll: float, movement: float) -> float:
        yaw_penalty = min(abs(yaw) / 45.0, 1.0) * 25
        pitch_penalty = min(abs(pitch) / 35.0, 1.0) * 20
        roll_penalty = min(abs(roll) / 35.0, 1.0) * 15
        movement_penalty = min(abs(movement) / 50.0, 1.0) * 30
        return yaw_penalty + pitch_penalty + roll_penalty + movement_penalty

    def _compute_score(self, face_detected: bool, yaw: float, pitch: float, roll: float, movement: float) -> float:
        if not face_detected:
            return 0.0
        score = 100.0 - self._movement_penalty(yaw, pitch, roll, movement)
        return round(max(0.0, min(100.0, score)), 2)

    def _decode_image(self, image_b64: str):
        if not self._cv_available:
            return None
        try:
            if "," in image_b64:
                image_b64 = image_b64.split(",", 1)[1]
            image_bytes = base64.b64decode(image_b64)
            image_array = np.frombuffer(image_bytes, dtype=np.uint8)
            return cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        except Exception:
            return None

    def _extract_with_mediapipe(self, frame) -> Optional[Dict]:
        if self.face_mesh is None or not self._cv_available:
            return None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)
        if not result.multi_face_landmarks:
            return {
                "face_detected": False,
                "yaw": 0.0,
                "pitch": 0.0,
                "roll": 0.0,
                "movement": 100.0,
                "face_box": None,
            }

        landmarks = result.multi_face_landmarks[0].landmark
        nose = landmarks[1]
        left_eye = landmarks[33]
        right_eye = landmarks[263]

        h, w = frame.shape[:2]
        xs = [lm.x for lm in landmarks]
        ys = [lm.y for lm in landmarks]
        min_x = max(0, int((min(xs) - 0.02) * w))
        max_x = min(w, int((max(xs) + 0.02) * w))
        min_y = max(0, int((min(ys) - 0.04) * h))
        max_y = min(h, int((max(ys) + 0.04) * h))
        face_box = {"x": min_x, "y": min_y, "w": max(1, max_x - min_x), "h": max(1, max_y - min_y)}

        nose_point = np.array([nose.x, nose.y], dtype=np.float32)
        self.nose_history.append(nose_point)
        self.nose_history = self.nose_history[-self.max_history :]

        movement = 0.0
        if len(self.nose_history) > 1:
            deltas = [
                float(np.linalg.norm(self.nose_history[i] - self.nose_history[i - 1]))
                for i in range(1, len(self.nose_history))
            ]
            movement = float(np.mean(deltas) * 1000)

        eye_dx = right_eye.x - left_eye.x
        eye_dy = right_eye.y - left_eye.y
        roll = math.degrees(math.atan2(eye_dy, eye_dx))
        yaw = float((nose.x - 0.5) * 100)
        pitch = float((nose.y - 0.5) * 100)

        return {
            "face_detected": True,
            "yaw": round(yaw, 2),
            "pitch": round(pitch, 2),
            "roll": round(roll, 2),
            "movement": round(movement, 2),
            "face_box": face_box,
        }

    def _extract_with_opencv_fallback(self, frame) -> Dict:
        if not self._cv_available or self.face_cascade is None:
            return {
                "face_detected": False,
                "yaw": 0.0,
                "pitch": 0.0,
                "roll": 0.0,
                "movement": 50.0,
                "face_box": None,
            }

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces) == 0:
            return {
                "face_detected": False,
                "yaw": 0.0,
                "pitch": 0.0,
                "roll": 0.0,
                "movement": 100.0,
                "face_box": None,
            }

        faces_sorted = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        x, y, w, h = faces_sorted[0]
        center = np.array([x + w / 2.0, y + h / 2.0], dtype=np.float32)
        self.nose_history.append(center)
        self.nose_history = self.nose_history[-self.max_history :]

        movement = 0.0
        if len(self.nose_history) > 1:
            deltas = [
                float(np.linalg.norm(self.nose_history[i] - self.nose_history[i - 1]))
                for i in range(1, len(self.nose_history))
            ]
            movement = float(np.mean(deltas) / max(frame.shape[1], 1) * 100)

        return {
            "face_detected": True,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "movement": round(movement, 2),
            "face_box": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
        }

    def _fallback_from_payload(self, payload: Dict) -> Dict:
        face_detected = bool(payload.get("face_detected", True))
        movement = float(payload.get("movement", 10.0))
        yaw = float(payload.get("yaw", 0.0))
        pitch = float(payload.get("pitch", 0.0))
        roll = float(payload.get("roll", 0.0))
        face_box = payload.get("face_box")
        frame_shape = payload.get("frame_shape")
        return {
            "signals": {
                "face_detected": face_detected,
                "yaw": yaw,
                "pitch": pitch,
                "roll": roll,
                "movement": movement,
                "face_box": face_box,
            },
            "frame_shape": frame_shape,
            "engine": "payload_fallback",
        }

    def analyze(self, payload: Dict) -> Dict:
        image_b64 = payload.get("image_base64")

        # Lightweight/serverless path when cv deps are unavailable.
        if not self._cv_available:
            fb = self._fallback_from_payload(payload)
            signals = fb["signals"]
            attention_score = self._compute_score(
                face_detected=signals["face_detected"],
                yaw=signals["yaw"],
                pitch=signals["pitch"],
                roll=signals["roll"],
                movement=signals["movement"],
            )
            if not signals["face_detected"]:
                state, status = "absent", "inactive"
            elif attention_score >= 70:
                state, status = "focused", "active"
            else:
                state, status = "distracted", "inactive"

            return {
                "attention_score": attention_score,
                "status": status,
                "state": state,
                "signals": signals,
                "face_box": signals.get("face_box"),
                "frame_shape": fb["frame_shape"],
                "engine": fb["engine"],
            }

        if image_b64:
            frame = self._decode_image(image_b64)
            if frame is None:
                raise ValueError("Invalid base64 image payload")

            signals = self._extract_with_mediapipe(frame)
            if signals is None:
                signals = self._extract_with_opencv_fallback(frame)
            frame_shape = {"width": int(frame.shape[1]), "height": int(frame.shape[0])}
        else:
            signals = {
                "face_detected": bool(payload.get("face_detected", True)),
                "yaw": float(payload.get("yaw", 0.0)),
                "pitch": float(payload.get("pitch", 0.0)),
                "roll": float(payload.get("roll", 0.0)),
                "movement": float(payload.get("movement", 0.0)),
                "face_box": payload.get("face_box"),
            }
            frame_shape = payload.get("frame_shape") or None

        attention_score = self._compute_score(
            face_detected=signals["face_detected"],
            yaw=signals["yaw"],
            pitch=signals["pitch"],
            roll=signals["roll"],
            movement=signals["movement"],
        )

        if not signals["face_detected"]:
            state = "absent"
            status = "inactive"
        elif attention_score >= 70:
            state = "focused"
            status = "active"
        else:
            state = "distracted"
            status = "inactive"

        return {
            "attention_score": attention_score,
            "status": status,
            "state": state,
            "signals": signals,
            "face_box": signals.get("face_box"),
            "frame_shape": frame_shape,
            "engine": "mediapipe" if self.face_mesh is not None else "opencv_fallback",
        }
