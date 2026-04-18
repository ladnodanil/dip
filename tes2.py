import cv2
from ultralytics import YOLO
import numpy as np
import matplotlib.pyplot as plt


def main():
    cap = cv2.VideoCapture('test4.mp4')
    model = YOLO('runs\\detect\\train4\\weights\\best.pt')

    weights = {
        "fire": 100,
        "smoke": 70,
        "fall": 80,          # исправлено
        "no-helmet": 50,
        "no-vest": 40,
        "helmet": -20,
        "vest": -15
    }

    i = 0
    risks = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        i += 1
        if i % 3 != 0:
            continue

        results = model(frame, imgsz=640)
        result = results[0]

        risk = 0

        for box in result.boxes:
            cls_id = int(box.cls)
            conf = float(box.conf)
            name = model.names[cls_id].lower()

            if name in weights:
                risk += conf * weights[name]

        # ограничим риск 0–100
        risk = max(0, min(100, int(risk)))

        risks.append(risk)
        annotated_frame = result.plot()

        # вывод риска на экран
        cv2.putText(
            annotated_frame,
            f"Risk: {risk}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        print("Risk:", risk)

        cv2.imshow("YOLO", annotated_frame)

        if cv2.waitKey(30) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    smoothed_risks = np.convolve(risks, np.ones(5)/5, mode='valid')
    plt.plot(smoothed_risks)
    plt.show()

# def main():
#     model = YOLO('runs\\detect\\train4\\weights\\best.pt')
#     results = model("image.jpg", imgsz=640)
#     for result in results:
#         result.show()


if __name__ == "__main__":
    main()
