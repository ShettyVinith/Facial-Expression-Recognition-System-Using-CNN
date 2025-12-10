# -*- coding: utf-8 -*-
"""
Created on Tue Feb 16 09:34:36 2021
@author: S Rani
Modified by ChatGPT for stability (2025)
"""

import cv2
import imutils
import numpy as np
from keras.models import load_model
from keras.preprocessing.image import img_to_array

# Paths
detection_model_path = 'haarcascade_frontalface_default.xml'
emotion_recognition_model_path = 'model.hdf5'

# Load models
face_detection = cv2.CascadeClassifier(detection_model_path)
emotion_classifier = load_model(emotion_recognition_model_path)
emotions = ['angry', 'disgust', 'scared', 'happy', 'sad', 'surprised', 'neutral']

# Open camera
cv2.namedWindow('emotion_recognition')
camera = cv2.VideoCapture(0)  # 0 = laptop camera

# Get video size
sz = (int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
      int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)))

# Video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # safer than 'mpeg'
out = cv2.VideoWriter('output_various_emotions.mp4', fourcc, 15, sz, True)

while True:
    ret, color_frame = camera.read()
    if not ret:
        print("⚠️ Camera not accessible.")
        break

    color_frame = imutils.resize(color_frame, width=min(720, color_frame.shape[1]))
    gray_frame = cv2.cvtColor(color_frame, cv2.COLOR_BGR2GRAY)

    detected_faces = face_detection.detectMultiScale(
        gray_frame,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    canvas = np.zeros((250, 300, 3), dtype="uint8")
    frameClone = color_frame.copy()

    # Default values if no face is detected
    preds = np.zeros(len(emotions))
    label = "No Face"

    if len(detected_faces) > 0:
        # Pick the largest face
        detected_faces = sorted(
            detected_faces,
            reverse=True,
            key=lambda x: (x[2] - x[0]) * (x[3] - x[1])
        )[0]

        (fx, fy, fw, fh) = detected_faces

        im = gray_frame[fy:fy + fh, fx:fx + fw]
        im = cv2.resize(im, (48, 48))
        im = im.astype("float") / 255.0
        im = img_to_array(im)
        im = np.expand_dims(im, axis=0)

        preds = emotion_classifier.predict(im)[0]
        label = emotions[preds.argmax()]

        cv2.putText(color_frame, label, (fx, fy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
        cv2.rectangle(color_frame, (fx, fy), (fx + fw, fy + fh),
                      (0, 0, 255), 2)

    # Draw probabilities bar chart
    for (i, (emotion, prob)) in enumerate(zip(emotions, preds)):
        text = "{}: {:.2f}%".format(emotion, prob * 100)
        w = int(prob * 300)

        cv2.rectangle(canvas, (7, (i * 35) + 5),
                      (w, (i * 35) + 35), (0, 50, 100), -1)
        cv2.putText(canvas, text, (10, (i * 35) + 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    # Always show the label on screen
    cv2.putText(frameClone, label, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 150, 100), 2)

    # Save and display
    out.write(frameClone)
    cv2.imshow('emotion_recognition', frameClone)
    cv2.imshow("Probabilities", canvas)

    # Quit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
camera.release()
out.release()
cv2.destroyAllWindows()
