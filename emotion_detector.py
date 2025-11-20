import cv2
from fer.fer import FER


def interpret_emotion(emotion_name: str):
    key = emotion_name.lower()
    if key in {"happy", "surprise"}:
        return "Mutlu 😊", (0, 255, 0)
    if key in {"neutral"}:
        return "Nötr 😐", (255, 255, 0)
    return "Mutsuz 😞", (0, 0, 255)


def main():
    detector = FER(mtcnn=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Kamera açılamadı. Lütfen bağlı olduğundan emin olun.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Kare okunamadı, kamera kapatılıyor.")
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detections = detector.detect_emotions(rgb_frame)

            if not detections:
                cv2.putText(
                    frame,
                    "Yüz bulunamadı",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                for detection in detections:
                    (x, y, w, h) = detection["box"]
                    emotions = detection["emotions"]
                    emotion_name, confidence = max(emotions.items(), key=lambda item: item[1])
                    label, color = interpret_emotion(emotion_name)
                    text = f"{label} ({confidence*100:.1f}%)"

                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(
                        frame,
                        text,
                        (x, max(30, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

            cv2.imshow("Duygu Tespiti", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

