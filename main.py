import cv2
import numpy as np
import tensorflow as tf
import os

model_path = "best_model.h5"
model = tf.keras.models.load_model(model_path)
model.make_predict_function()

categories = ['cut-out printouts', 'live_video', 'mask', 'mask3d', 'printouts', 'replay']

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    exit()


def preprocess_frame(frame):


    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    frame = cv2.resize(frame, (224, 224))


    frame = tf.keras.applications.mobilenet_v2.preprocess_input(frame)

    return np.expand_dims(frame, axis=0)


try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ---------- Model Prediction ----------
        img_array = preprocess_frame(frame)
        pred = model.predict(img_array, verbose=0)

        label_index = np.argmax(pred)
        label = categories[label_index]
        confidence = pred[0][label_index] * 100

        status_color = (0, 255, 0) if label == 'live_video' else (0, 0, 255)

        # ---------- HUD Overlay ----------
        overlay = frame.copy()

        # Panel background
        cv2.rectangle(overlay, (10, 10), (420, 230), (0, 0, 0), -1)

        # Transparency
        alpha = 0.45
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        # ---------- Main Status ----------
        cv2.putText(
            frame,
            f"STATUS: {label.upper()}",
            (20, 45),
            cv2.FONT_HERSHEY_DUPLEX,
            1,
            status_color,
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence:.2f}%",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # ---------- Progress Bar ----------
        bar_x, bar_y = 20, 100
        bar_w, bar_h = 350, 15

        filled = int((confidence / 100) * bar_w)

        # Background
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + bar_w, bar_y + bar_h),
            (120, 120, 120),
            -1
        )

        # Filled part
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + filled, bar_y + bar_h),
            status_color,
            -1
        )

        # ---------- All Categories ----------
        start_y = 140
        for i, c in enumerate(categories):
            conf = pred[0][i] * 100
            y = start_y + i * 25
            clr = (0, 255, 0) if c == label else (200, 200, 200)

            cv2.putText(
                frame,
                f"{c}: {conf:.1f}%",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                clr,
                2
            )

        # ---------- Window ----------
        cv2.imshow(" Fake Detection System", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()