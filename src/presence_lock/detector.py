import cv2
import numpy as np

class FaceDetector :
    def __init__(self, model_path, input_size, score_threshold=0.8):
        self.detector = cv2.FaceDetectorYN.create(
            model_path,
            "",
            input_size,
            score_threshold
        )
    
    def detect(self, frame):
        
        _, faces = self.detector.detect(frame)
        
        if faces is None:
            return np.empty((0, 15))
        return faces
    