"""ORB feature matching with Hamming BFMatcher KNN and a ratio test."""

import cv2
import numpy as np


class ORBKNN:
    """Detect and match ORB features with Hamming BFMatcher KNN."""

    def __init__(self, max_keypoints: int = 512,
                 ratio_threshold: float = 0.75) -> None:
        """Configure ORB extraction and binary descriptor matching."""
        self.max_keypoints = int(max_keypoints)
        self.ratio_threshold = float(ratio_threshold)
        if self.max_keypoints < 1:
            raise ValueError("max_keypoints must be positive")
        if not 0 < self.ratio_threshold < 1:
            raise ValueError("ratio_threshold must be between 0 and 1")
        self.name = "ORB+BFMatcher/KNN"
        self._extractor = cv2.ORB_create(nfeatures=self.max_keypoints)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def __call__(self, img0: np.ndarray,
                 img1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return matched points in each input image's pixel coordinates."""
        gray0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        keypoints0, descriptors0 = self._extractor.detectAndCompute(gray0, None)
        keypoints1, descriptors1 = self._extractor.detectAndCompute(gray1, None)
        if (descriptors0 is None or descriptors1 is None
                or len(descriptors0) == 0 or len(descriptors1) < 2):
            return _empty_points(), _empty_points()
        pairs = self._matcher.knnMatch(descriptors0, descriptors1, k=2)
        good = [pair[0] for pair in pairs
                if len(pair) == 2
                and pair[0].distance < self.ratio_threshold * pair[1].distance]
        points0 = np.asarray([keypoints0[m.queryIdx].pt for m in good], dtype=np.float64)
        points1 = np.asarray([keypoints1[m.trainIdx].pt for m in good], dtype=np.float64)
        return points0.reshape(-1, 2), points1.reshape(-1, 2)


def _empty_points() -> np.ndarray:
    """Return an empty two-dimensional point array."""
    return np.empty((0, 2), dtype=np.float64)


__all__ = ["ORBKNN"]
