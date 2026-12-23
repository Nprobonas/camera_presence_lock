import cv2
import numpy as np

class FaceRecognizer :
    def __init__(self, model_path):
        self.recognizer = cv2.FaceRecognizerSF.create(
            model_path,
            ""
        )
        
    def embed(self, frame, face):
        
        aligned = self.recognizer.alignCrop(frame, face)
        feature = self.recognizer.feature(aligned)
        return feature.flatten()
    

def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def best_score(embedding, owner_embeddings):
    scores = []
    for reference in owner_embeddings:
        score = cosine_similarity(embedding, reference)
        scores.append(score)                   
    return max(scores)                 