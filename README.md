# 	Simple Anti-Dpoofing

##  Project Overview
This project is an AI-based real-time video classification system designed to detect whether an input video stream is Live (Real) or Fake (Spoofed / Replayed).

The system uses a deep learning model trained on labeled video frames and performs real-time inference using a webcam, displaying results with a professional HUD interface.

---

##  Features
- Real-time video capture using OpenCV
- Deep Learning model for Fake vs Live classification
- Confidence score visualization
- Professional HUD (overlay panel + progress bar)
- Clean and readable UI suitable for demos & presentations
- Easy to extend and deploy

---

##  Model & Training
- The model is trained using supervised learning
- Each frame is preprocessed before inference
- Output includes:
  - Predicted class label (live_video / fake_video)
  - Confidence score for each class

###  Kaggle Training Notebook
Model training was done on Kaggle:

https://www.kaggle.com/code/karimanwar/simple-anti-spoofing

---

## ⚙️ Technologies Used
- Python
- OpenCV
- TensorFlow / Keras
- NumPy
- Deep Learning (CNN)

"# Sipmle-Anti-Spoofing" 
