🧠 Autism Detection using MRI Images
📌 Project Overview

This project focuses on the early detection of Autism Spectrum Disorder (ASD) using structural MRI brain scans. A custom deep learning model (CNN-based, inspired by VGG) was built and trained from scratch to classify MRI slices into two categories:
Autism
Non-Autism
The goal was to explore AI/ML methods in medical imaging for assisting early-stage diagnosis, rather than achieving maximum accuracy.

⚙️ Workflow
Dataset:
Source: Autism-preprocessed dataset (Kaggle)
dataset link : https://www.kaggle.com/datasets/dswainsonsujana/autism-preprocessed?utm_source=chatgpt.com.
Two classes: autism/ and non-autism/.
Data split into train/validation/test sets.

Preprocessing & Enhancement:
Removal of empty/invalid data points.
Resizing all slices to 128x128 pixels.
Normalization of pixel intensity values (0–1 scaling).

Contrast Enhancement (Histogram Equalization) to highlight brain structure.

Model Architecture (Custom CNN):
4 Convolutional blocks (Conv2D + ReLU + MaxPooling).
Flatten → Fully Connected Dense Layers.
Dropout for regularization.
Final layer: Softmax (binary classification).

Training & Evaluation:
Trained on training set, validated on unseen data.
Loss: Categorical Cross-Entropy.

Optimizer: Adam.
Evaluation metrics: Accuracy, Precision, Recall, F1-score.

🎯 Key Results
The model successfully classifies MRI scans as Autism or Non-Autism.
Accuracy is secondary; the project mainly emphasizes pipeline building, preprocessing, and custom model design.
Can serve as a baseline for future improvements with transfer learning or 3D CNNs.

🚀 Tech Stack
Python, TensorFlow/Keras
NumPy, OpenCV, Matplotlib
Jupyter Notebook for experimentation

📂 Applications
Assisting medical professionals in early detection of ASD.
Demonstrating deep learning in medical imaging.
Foundation for advanced research (transfer learning, multimodal data).
