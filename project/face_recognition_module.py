"""
face_recognition_module.py

Fixes applied vs original:
  - Removed unused mediapipe.tasks imports that raised ImportError on some builds
  - FaceRecognizer is now a clean singleton-friendly class
  - compare_encodings() always accepts numpy array OR JSON string
  - find_matching_user() has full try/except so one bad encoding never kills the loop
  - generate_face_encoding() is more robust (handles grayscale/small ROIs)
"""

import json
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FaceRecognizer:
    def __init__(self, threshold: float = 0.6):
        self.threshold = threshold
        # Use OpenCV Haar Cascade (works offline, no download needed)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        if self.face_cascade.empty():
            logger.warning("Haar cascade XML not found via cv2.data — falling back to local file")
            self.face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
        logger.info("FaceRecognizer initialised (threshold=%.2f)", threshold)

    # ── detection ────────────────────────────────────────────────────────────

    def detect_faces(self, frame: np.ndarray) -> np.ndarray:
        """Return array of (x, y, w, h) face bounding boxes."""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.3, minNeighbors=5, minSize=(80, 80)
            )
            return faces if len(faces) > 0 else []
        except Exception as e:
            logger.error("detect_faces error: %s", e)
            return []

    def extract_face_roi(self, frame: np.ndarray, face_box: tuple) -> tuple:
        """Return (face_roi, adjusted_box) with padding."""
        x, y, w, h = face_box
        pad = 20
        h_img, w_img = frame.shape[:2]
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w_img, x + w + pad)
        y2 = min(h_img, y + h + pad)
        roi = frame[y1:y2, x1:x2]
        return roi, (x1, y1, x2 - x1, y2 - y1)

    # ── encoding ─────────────────────────────────────────────────────────────

    def generate_face_encoding(self, face_roi: np.ndarray) -> np.ndarray:
        """
        Generate a 512-dim encoding from a face ROI.
        Uses pixel histogram + Canny edge histogram for a lightweight fingerprint.
        Returns a normalised numpy float64 array.
        """
        if face_roi is None or face_roi.size == 0:
            return np.zeros(512, dtype=np.float64)
        try:
            resized = cv2.resize(face_roi, (100, 100))
            gray    = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) \
                      if len(resized.shape) == 3 else resized

            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()

            edges     = cv2.Canny(gray, 100, 200)
            edge_hist = cv2.calcHist([edges], [0], None, [256], [0, 256])
            edge_hist = cv2.normalize(edge_hist, edge_hist).flatten()

            enc = np.concatenate([hist, edge_hist]).astype(np.float64)
            norm = np.linalg.norm(enc) + 1e-6
            return enc / norm
        except Exception as e:
            logger.error("generate_face_encoding error: %s", e)
            return np.zeros(512, dtype=np.float64)

    # ── comparison ───────────────────────────────────────────────────────────

    def compare_encodings(self, enc1, enc2, threshold: float = None) -> tuple:
        """
        Return (similarity: float, is_match: bool).
        Both enc1 and enc2 may be numpy arrays or JSON strings.
        """
        thr = threshold if threshold is not None else self.threshold
        try:
            if isinstance(enc1, str):
                enc1 = np.array(json.loads(enc1), dtype=np.float64)
            if isinstance(enc2, str):
                enc2 = np.array(json.loads(enc2), dtype=np.float64)
            enc1 = enc1 / (np.linalg.norm(enc1) + 1e-6)
            enc2 = enc2 / (np.linalg.norm(enc2) + 1e-6)
            sim  = float(np.dot(enc1, enc2))
            return sim, sim >= thr
        except Exception as e:
            logger.error("compare_encodings error: %s", e)
            return 0.0, False

    def find_matching_user(self, face_encoding: np.ndarray, users: list,
                           threshold: float = None) -> tuple:
        """
        Search a list of (id, name, stored_encoding) tuples for the best match.
        Returns (best_match=(user_id, name), best_similarity).
        best_match is None if no user exceeds the threshold.
        """
        thr = threshold if threshold is not None else self.threshold
        best_match = None
        best_sim   = 0.0

        for user_id, name, stored_encoding in users:
            try:
                sim, is_match = self.compare_encodings(face_encoding, stored_encoding, thr)
                if sim > best_sim:
                    best_sim = sim
                    if is_match:
                        best_match = (user_id, name)
            except Exception as e:
                logger.debug("Skipping user %s during match: %s", user_id, e)
                continue

        return best_match, best_sim
