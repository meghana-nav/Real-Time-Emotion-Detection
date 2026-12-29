
import cv2
from deepface import DeepFace

# Open webcam
cap = cv2.VideoCapture(0)

print("Real-Time Emotion Detection Started")
print("Press Q to exit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Cannot access webcam")
        break

    try:
        # Analyze facial emotion
        result = DeepFace.analyze(
            img_path=frame,
            actions=['emotion'],
            enforce_detection=False,
            detector_backend='opencv'
        )

        # Get dominant emotion
        emotion = result[0]['dominant_emotion']

        # Display emotion
        cv2.putText(
            frame,
            f"Emotion: {emotion}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    except Exception as e:
        cv2.putText(
            frame,
            "Detecting...",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

    cv2.imshow("Real-Time Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

