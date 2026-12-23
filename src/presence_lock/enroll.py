import sys
import time
import pathlib
import cv2
import numpy as np
from pathlib import Path
from presence_lock.detector import FaceDetector
from presence_lock.recognizer import FaceRecognizer


ROOT = Path(__file__).resolve().parent.parent.parent
OWNER_FILE = ROOT / "data" / "owner.npy"
MODEL = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = ROOT / "models" / "face_recognition_sface_2021dec.onnx"

def main():



    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) # Caméra par défaut

    if not cap.isOpened():
        print("Impossible d'ouvrir la caméra")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    first_frame = True
    t_time = time.perf_counter()     
    fps_smooth = 30
    alpha = 0.2
    
    detector = FaceDetector(str(MODEL), (640, 480))
    recognizer = FaceRecognizer(str(SFACE_MODEL))
    embeddings = []
    last_capture = 0.0
                                                         
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if first_frame:             
            print(frame.shape)         
            first_frame = False  
            
        faces = detector.detect(frame)
        now = time.perf_counter()
        if len(faces) == 1 and now - last_capture >= 1:
            embedding = recognizer.embed(frame, faces[0])
            embeddings.append(embedding)
            last_capture = now
            print(len(embeddings))
            if len(embeddings) >= 25:
                break
        t_actual_time = time.perf_counter()
        fps = 1 / (t_actual_time - t_time)
        fps_smooth = (1 - alpha) * fps_smooth + alpha * fps
        t_time = t_actual_time
        
        
        for face in faces:
            x,y, w, h = [int(v) for v in face[:4]]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
            score_trust = float(face[14])
            cv2.putText(frame, f"{score_trust:.2f}", (x, max(y - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            for i in range(5):
                px = int(face[4+2*i])
                py = int(face[5+2*i])
                cv2.circle(frame, (px, py), 3, (255, 0, 0), -1)
        
        cv2.putText(frame, f"FPS: {fps_smooth:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Camera', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    if len(embeddings) >= 25:
        np.save(str(OWNER_FILE), np.array(embeddings))
        print("Save reussi")
    else :
        print("sauvegarde interrompu, veuillez relancer")

if __name__ == "__main__":
    main()




