import os
import cv2
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.optimizers import Adam

# Emotion Labels
emotion_labels = [
    'Angry',
    'Disgust',
    'Fear',
    'Happy',
    'Sad',
    'Surprise',
    'Neutral'
]


# ===========================
# Load FER2013 Dataset
# ===========================
def load_data(file_path="data/fer2013.csv"):

    print("Loading FER2013 dataset...")

    data = pd.read_csv(file_path)

    pixels = data["pixels"].tolist()

    faces = []

    for pixel_sequence in pixels:
        face = np.asarray(
            [int(pixel) for pixel in pixel_sequence.split()],
            dtype=np.uint8
        )

        face = face.reshape(48, 48)
        faces.append(face)

    faces = np.asarray(faces).astype("float32")
    faces = np.expand_dims(faces, -1)

    faces /= 255.0

    emotions = pd.get_dummies(data["emotion"]).values

    print("Dataset Loaded Successfully!")

    return train_test_split(
        faces,
        emotions,
        test_size=0.2,
        random_state=42
    )


# ===========================
# CNN Model
# ===========================
def build_model():

    model = Sequential()

    model.add(
        Conv2D(
            32,
            (3, 3),
            activation="relu",
            input_shape=(48, 48, 1)
        )
    )

    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.25))

    model.add(
        Conv2D(
            64,
            (3, 3),
            activation="relu"
        )
    )

    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.25))

    model.add(Flatten())

    model.add(Dense(128, activation="relu"))

    model.add(Dropout(0.5))

    model.add(Dense(7, activation="softmax"))

    model.compile(
        optimizer=Adam(),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ===========================
# Train Model
# ===========================
def train_and_save_model():

    X_train, X_test, y_train, y_test = load_data()

    print("Building CNN...")

    model = build_model()

    print("Training Started...")

    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=2,          # Increase to 10 later
        batch_size=64,
        verbose=1
    )

    print("Saving Model...")

    model.save("emotion_model.h5")

    print("Model Saved!")

    return model


# ===========================
# Real-Time Detection
# ===========================
def run_realtime(model):

    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    camera = cv2.VideoCapture(0)

    while True:

        ret, frame = camera.read()

        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        for (x, y, w, h) in faces:

            roi = gray[y:y+h, x:x+w]

            roi = cv2.resize(roi, (48, 48))

            roi = roi.astype("float32") / 255.0

            roi = img_to_array(roi)

            roi = np.expand_dims(roi, axis=0)

            prediction = model.predict(
                roi,
                verbose=0
            )[0]

            label = emotion_labels[np.argmax(prediction)]

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                label,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2
            )

        cv2.imshow(
            "Real-Time Emotion Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()

    cv2.destroyAllWindows()


# ===========================
# Main
# ===========================
if __name__ == "__main__":

    if os.path.exists("emotion_model.h5"):

        print("Loading Existing Model...")

        model = load_model("emotion_model.h5")

    else:

        print("No model found.")
        print("Training New Model...")

        model = train_and_save_model()

    print("Opening Webcam...")

    run_realtime(model)