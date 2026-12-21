import cv2
import sys
import time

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

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if first_frame:             
            print(frame.shape)         
            first_frame = False  
            
        t_actual_time = time.perf_counter()
        fps = 1 / (t_actual_time - t_time)
        fps_smooth = (1 - alpha) * fps_smooth + alpha * fps
        t_time = t_actual_time   

        cv2.putText(frame, f"FPS: {fps_smooth:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Caméra', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()