# Real-Time Emotion Detection System (FER System)

A Python-based project that detects human emotions in real-time using **OpenCV** and a **Convolutional Neural Network (CNN)** trained on the **FER-2013 dataset**. This project integrates computer vision and deep learning to classify emotions like **Happy, Sad, Angry, Surprise, Fear, Disgust, and Neutral** using a webcam feed.

---

## Overview

The system captures real-time video input from a webcam, detects faces using **Haar Cascades**, and classifies the facial expression using a CNN model trained on the **FER-2013 dataset**.  
It can be used for **human-computer interaction**, **mood-based applications**, and **behavioral studies**.

---

## Features

- Real-time emotion detection via webcam
- Detects seven emotions: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
- Uses CNN trained on FER-2013 dataset
- Face detection with OpenCV’s Haar Cascade classifier
- Outputs emotion label and bounding box around face

---

## Tech Stack

- **Python 3.x**
- **OpenCV** – for face detection and video processing
- **TensorFlow / Keras** – for CNN model
- **NumPy** – numerical computations
- **Matplotlib** – optional visualization
- **FER-2013 dataset** – for training the model

---


# Dataset
*   **FER-2013**: 35,887 grayscale images (48x48 pixels)
*   **Classes**: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
*   **Split**: 28,709 training images, 7,178 test images

# Future Enhancements
*   Use pre-trained MobileNetV2 or EfficientNet for faster inference and better accuracy
*   Add confidence percentages for each detected emotion
*   Integrate with web dashboard using Flask or Streamlit
*   Multi-face detection for crowded scenes
*   Combine with IoT devices for mood-based applications
