🩺 Stress Detection from ECG Signals using Machine Learning
📘 Overview

This project implements a Machine Learning–based Stress Detection System that analyzes ECG (Electrocardiogram) signals to classify whether a person is in a Normal or Stress state.
It demonstrates the application of signal processing, physiological feature extraction, and machine learning classification in the digital health domain, similar to how real-world wearable AI systems monitor cardiovascular and emotional conditions.

🧠 The system extracts meaningful insights such as Heart Rate (HR) and Heart Rate Variability (HRV) from ECG signals and predicts a user’s stress level using a trained ML model.

⚙️ Features

📂 Upload ECG signals directly (CSV format supported).

⚙️ Automatic preprocessing — noise removal, bandpass filtering, and signal resampling.

❤️ Feature extraction pipeline to compute Heart Rate (HR) and HRV.

🤖 Random Forest Classifier trained to detect stress vs. normal conditions.

📊 Streamlit web app for real-time ECG visualization with detected R-peaks.

🔬 Demonstrates biomedical signal processing integrated with ML prediction.

🧠 Tech Stack
Category	Tools / Libraries
Language	Python
Signal Processing	scipy, neurokit2, wfdb
Machine Learning	scikit-learn, numpy, pandas
Visualization	matplotlib
Web Framework	Streamlit
Model Persistence	pickle
🧩 Workflow
1️⃣ Data Acquisition

ECG signals were obtained from open biomedical datasets like PhysioNet DriveDB
.

The app also supports manually uploaded .csv ECG files.

2️⃣ Preprocessing

Bandpass filter (0.5–5 Hz) applied to remove baseline wander and noise.

Resampling ensures uniform frequency (default: 125 Hz).

Normalization standardizes amplitude for peak detection.

3️⃣ Feature Extraction

Using neurokit2 and scipy.signal.find_peaks, the system extracts:

Mean Heart Rate (bpm)

Standard Deviation of HR (HRV)

These physiological features are used for stress prediction.

4️⃣ Model Training

Algorithm: Random Forest Classifier

Features: [mean_hr, std_hr]

Labels:

0 → Normal

1 → Stress

5️⃣ Model Evaluation

Performance (on test samples):

Accuracy: 100%
Precision / Recall / F1: 1.0


(Demo dataset; performance improves with larger, annotated ECG datasets.)

6️⃣ Deployment (Streamlit)

Users can:

Upload an ECG CSV file

Enter the sampling frequency (Hz)

View signal processing results

Get real-time stress predictions and visual R-peaks

📸 Sample Output

✅ Features Extracted Successfully!
Mean HR: 87.45 bpm | HRV: 9.12

🧠 Prediction Result: Stress

🧬 Applications

Stress detection and monitoring using ECG signals.

Healthcare and mental well-being analytics.

Integration with wearable ECG sensors (e.g., chest straps, electrodes).

Foundation for multimodal health monitoring (ECG + PPG + EDA).

📦 Installation
# Clone this repository
git clone https://github.com/your-username/stress-detection-ecg.git
cd stress-detection-ecg

# Install dependencies
pip install -r requirements.txt

# Run Streamlit app
streamlit run app.py

📁 File Structure
stress-detection-ecg/
│
├── app.py                      # Streamlit app
├── model/
│   └── stress_detection_model.pkl  # Trained Random Forest model
├── utils.py                    # Helper functions (filtering, feature extraction)
├── requirements.txt
└── README.md

📊 Example Input Format (CSV)

Your input ECG file should contain a single column of numerical signal values:

0.002
0.004
0.005
0.003
0.001
...

📚 Dataset Reference

PhysioNet DriveDB Dataset

Sample ECG waveforms generated for testing via open datasets.

🚀 Future Improvements

Add advanced HRV features like RMSSD, pNN50, and LF/HF Ratio.

Use deep learning (CNN/LSTM) for robust ECG classification.

Extend to multi-class emotion detection (stress, calm, excitement, etc.).

Integrate real-time signal acquisition from hardware sensors.

👨‍💻 Author

Sumit Raj
🎓 B.Tech in Computer Science @ IIIT Guwahati
💼 Machine Learning & Deep Learning Enthusiast | Signal Processing Learner
📫 Email: k.rajsumit456@gmail.com

🌐 LinkedIn
 | GitHub

🧠 Keywords

ECG Signal Processing • Stress Detection • Heart Rate Variability • Machine Learning • Biomedical Signal Analysis • Streamlit App • Digital Health
