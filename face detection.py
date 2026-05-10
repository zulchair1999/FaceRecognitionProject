import cv2

# Load YuNet model
model_path = r"C:\Users\izul\Desktop\Face Recognition\face_detection_yunet_2023mar.onnx"

detector = cv2.FaceDetectorYN.create(
    model=model_path,
    config="",
    input_size=(320, 320),
    score_threshold=0.8,
    nms_threshold=0.3,
    top_k=5000
)

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    # Flip horizontally (mirror effect)
    frame = cv2.flip(frame, 1)

    if not ret:
        break

    h, w, _ = frame.shape

    # IMPORTANT:
    detector.setInputSize((w, h))

    # Detect faces
    _, faces = detector.detect(frame)

    if faces is not None:
        for face in faces:
            coords = face[:-1].astype(int)

            x, y, w, h = coords[:4]

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

            # Landmark points start at index 4
            for i in range(4, 14, 2):
                px = coords[i]
                py = coords[i+1]

                cv2.circle(frame, (px, py), 3, (0,0,255), -1)

    cv2.imshow("YuNet Face Detection", frame)

    # ESC key
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()