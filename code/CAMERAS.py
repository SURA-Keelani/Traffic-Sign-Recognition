import cv2
import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model('traffic_sign_model.keras')

class_names = {
 
    20: "Stop",
    39: "Turn right",
    40: "Turn left",
    41: "Forward"
}

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not open camera.")
    exit()

try:
    while True:
        ret, frame = camera.read()
        if not ret:
            print("Failed to grab frame")
            break

        resized_frame = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_LINEAR)
        resized_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
        normalized_frame = resized_frame.astype('float32') / 255.0
        input_frame = np.expand_dims(normalized_frame, axis=0)

        predictions = model.predict(input_frame, verbose=0)
        predicted_class = np.argmax(predictions, axis=1)[0]
        confidence = np.max(predictions)

        if confidence > 0.3:
            label = class_names.get(predicted_class, "Unknown")
            cv2.putText(frame, f"Detected: {label} ({confidence:.2f})",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No clear prediction",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow('Traffic Sign Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    camera.release()
    cv2.destroyAllWindows()