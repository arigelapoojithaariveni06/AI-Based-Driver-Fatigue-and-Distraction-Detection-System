import time, cv2, numpy as np, mediapipe as mp
from ultralytics import YOLO

mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
yolo = YOLO("yolov8n.pt")  # COCO class 67 = cell phone
EYES = [(33,160,158,133,153,144), (362,385,387,263,373,380)]

def dist(a, b): return np.linalg.norm(a - b)

cap = cv2.VideoCapture(0)
closed = yawn = 0
while cap.isOpened():
    start = time.time()
    ok, frame = cap.read()
    if not ok: break
    h, w = frame.shape[:2]
    alerts = []
    res = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    phone = len(yolo(frame, classes=[67], conf=0.4, verbose=False)[0].boxes) > 0
    if res.multi_face_landmarks:
        p = np.array([(l.x*w, l.y*h) for l in res.multi_face_landmarks[0].landmark])
        ear = np.mean([(dist(p[b],p[f]) + dist(p[c],p[e])) / (2*dist(p[a],p[d])) for a,b,c,d,e,f in EYES])
        mar = dist(p[13], p[14]) / dist(p[78], p[308])
        closed = closed + 1 if ear < 0.21 else 0
        yawn = yawn + 1 if mar > 0.6 else 0
        if closed > 15: alerts.append("DROWSY")
        if yawn > 15: alerts.append("YAWNING")
    else:
        closed = yawn = 0
        alerts.append("NO FACE")
    if phone: alerts.append("PHONE")
    text = f"{', '.join(alerts) or 'OK'} | {1/(time.time()-start):.0f} FPS"
    cv2.putText(frame, text, (10,30), 0, 0.8, (0,0,255) if alerts else (0,255,0), 2)
    cv2.imshow("Driver monitor (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"): break
cap.release(); cv2.destroyAllWindows()
