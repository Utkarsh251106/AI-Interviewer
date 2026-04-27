# test_emotion.py
import cv2
from modules.emotion_analyzer import EmotionAnalyser

analyser = EmotionAnalyser()
cap = cv2.VideoCapture(0)

print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    result = analyser.analyse_frame(frame, frame_index=1)
    print(
        f"Emotion: {result.dominant_emotion:<10} "
        f"Confidence: {result.confidence:.2f}  "
        f"Processing: {result.processing_ms}ms"
    )

    cv2.imshow("Emotion Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()