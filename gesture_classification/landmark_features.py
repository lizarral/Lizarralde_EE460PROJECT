"""
This file is responsible for normalizing hand landmarks, turning them into 42 input features 
for gesture classification. The landmarks are centered around the wrist (landmark 0) and scales them 
so that the largest landmark is 1 unit away from the wrist
- input: 21 (x, y) pairs corresponding to hand landmarks, both from HaGRID (for classification 
  training) and from the CNN (for SVM inference). These must be in normalized image coordinates 
  (aka. x = pixel_x/image_width, y = pixel_y/image_height) >_0
"""
import numpy as np

# function that converts input landmarks –aka 21 (x, y) pairs– into 42 input features 
# for the SVM!
def normalize_landmarks(landmarks):
    # (1) convert points into NumPy array
    try:
        points = np.asarray(landmarks, dtype=np.float32)
    except (ValueError, TypeError):
        return None
    # (2) check for valid input
    if points.shape != (21, 2) or not np.isfinite(points).all():
        return None
    # (3) center every point around the wrist
    centered = points - points[0]
    # (4) adjust for hand sizes
    scale = np.linalg.norm(centered, axis=1).max()
    if scale < 1e-8:
        return None
    # (5) pack everything into final list (42 output features for the svm!)
    return (centered / scale).reshape(42)
