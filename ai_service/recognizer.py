from numbers import Integral
from threading import Lock

import numpy as np

from models.v9_medium_mirror.inference import (
    SignLanguageRecognizer,
)

from feedback.v4 import FeedbackEngine


# ==================================================
# Settings
# ==================================================

NUM_FEATURES = 128

LEFT_MASK = 126
RIGHT_MASK = 127

MIN_RECOGNITION_FRAMES = 8


# ==================================================
# Integrated AI Service
# ==================================================

class SignLanguageAI:

    def __init__(self):

        # 모델 및 Reference Profile은 최초 1회 로드
        self.recognizer = SignLanguageRecognizer()

        self.feedback_engine = FeedbackEngine()

        self.prediction_lock = Lock()


    # ==============================================
    # Landmark Input Validation
    # ==============================================

    @staticmethod
    def validate_landmarks(landmark_sequence):

        raw = np.asarray(
            landmark_sequence,
            dtype=np.float32,
        )

        if raw.ndim != 2 or raw.shape[1] != NUM_FEATURES:

            raise ValueError(
                "Expected landmark shape: (T, 128)"
            )

        if len(raw) == 0:

            raise ValueError(
                "Empty landmark sequence"
            )

        if not np.isfinite(raw).all():

            raise ValueError(
                "Invalid landmark values"
            )

        if not np.isin(
            raw[:, LEFT_MASK:RIGHT_MASK + 1],
            [0, 1],
        ).all():

            raise ValueError(
                "Invalid hand presence masks"
            )

        return raw


    # ==============================================
    # Target Class Validation
    # ==============================================

    @staticmethod
    def validate_target(target):

        if (
            isinstance(target, bool)
            or not isinstance(target, Integral)
            or not 1 <= target <= 12
        ):

            raise ValueError(
                "Target must be an integer from 1 to 12"
            )

        return int(target)


    # ==============================================
    # Sign Language Recognition
    # ==============================================

    def recognize(self, landmark_sequence):

        raw = self.validate_landmarks(
            landmark_sequence
        )

        valid_frames = int(
            np.count_nonzero(
                raw[:, RIGHT_MASK] > 0.5
            )
        )


        # 충분한 Right Hand Landmark가 없으면
        # LSTM Prediction을 수행하지 않음
        if valid_frames < MIN_RECOGNITION_FRAMES:

            return {
                "status": "insufficient_landmarks",
                "prediction": None,
                "confidence": None,
                "probabilities": [],
                "raw_frames": len(raw),
                "active_frames": None,
                "num_windows": 0,
                "valid_frames": valid_frames,
            }


        # 동시에 여러 요청이 모델을 호출하는 상황 방지
        with self.prediction_lock:

            result = self.recognizer.predict(raw)


        return {
            "status": "recognized",
            "prediction": int(result["prediction"]),
            "confidence": float(result["confidence"]),
            "probabilities": result["probabilities"],
            "raw_frames": int(result["raw_frames"]),
            "active_frames": int(result["active_frames"]),
            "num_windows": int(result["num_windows"]),
            "valid_frames": valid_frames,
        }


    # ==============================================
    # Posture Feedback
    # ==============================================

    def feedback(self, landmark_sequence, target):

        raw = self.validate_landmarks(
            landmark_sequence
        )

        target = self.validate_target(target)

        return self.feedback_engine.analyze(
            raw,
            target=target,
        )


    # ==============================================
    # Integrated Analysis
    # ==============================================

    def analyze(self, landmark_sequence, target):

        raw = self.validate_landmarks(
            landmark_sequence
        )

        target = self.validate_target(target)

        recognition = self.recognize(raw)

        posture = self.feedback(
            raw,
            target=target,
        )


        # 예측 클래스와 목표 클래스의 일치 여부
        matches_target = None

        if recognition["prediction"] is not None:

            matches_target = (
                recognition["prediction"] == target
            )


        return {
            "target": target,

            "recognition": {
                **recognition,
                "matches_target": matches_target,
            },

            "posture": posture,
        }
