import streamlit as st
import numpy as np
import pandas as pd
import pickle
from scipy.signal import butter, filtfilt, resample, find_peaks
import matplotlib.pyplot as plt

# -------------------------
# Load Trained Model
# -------------------------
model = pickle.load(open("stress_detection_model.pkl", "rb"))

# -------------------------
# Helper Functions
# -------------------------
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low, high = lowcut / nyq, highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def filter_signal(data, lowcut=0.5, highcut=5, fs=125):
    b, a = butter_bandpass(lowcut, highcut, fs)
    return filtfilt(b, a, data)

def extract_features(ecg_signal, fs=125):
    ecg_signal = np.nan_to_num(ecg_signal)
    filtered = filter_signal(ecg_signal, fs=fs)
    filtered_resampled = resample(filtered, int(len(filtered) * (125 / fs)))
    norm_ecg = (filtered_resampled - np.min(filtered_resampled)) / (np.max(filtered_resampled) - np.min(filtered_resampled))
    
    peaks, _ = find_peaks(norm_ecg, distance=int(125 * 0.6), prominence=0.05)
    if len(peaks) < 2:
        return None, None, None, None
    rr_intervals = np.diff(peaks) / 125
    hr = 60 / rr_intervals
    return np.mean(hr), np.std(hr), filtered_resampled, peaks

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Stress Detection from ECG", layout="centered")

st.title("🩺 Stress Detection from ECG Signals")
st.write("Upload an ECG CSV file  to predict stress level using our model.")

uploaded_file = st.file_uploader("Upload ECG CSV file", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    signal = data.iloc[:, 0].values

    fs = st.number_input(
        "Enter Sampling Frequency (Hz)",
        min_value=10.0,
        max_value=500.0,
        value=125.0,
        step=5.0
    )

    # 🔮 Add Predict Button
    if st.button("🔮 Predict Output"):
        mean_hr, std_hr, filtered_resampled, peaks = extract_features(signal, fs)

        if mean_hr is None:
            st.error("Could not detect enough peaks. Please upload a clearer ECG signal.")
        else:
            st.success(f"✅ Features Extracted Successfully!\nMean HR: {mean_hr:.2f} bpm | HRV: {std_hr:.2f}")

            # Prediction
            pred = model.predict([[mean_hr, std_hr]])[0]
            label = "Normal" if pred == 0 else "Stress"

            st.subheader("🧠 Prediction Result")
            st.write(f"### The model predicts: **{label}**")

            # Plot ECG
            fig, ax = plt.subplots(figsize=(10, 3))
            ax.plot(filtered_resampled[:1250], label="Filtered ECG (10s)")
            ax.scatter(peaks[peaks < 1250], filtered_resampled[peaks[peaks < 1250]],
                       color='red', label="R-peaks")
            ax.legend()
            ax.set_title("ECG Signal with Detected R-peaks")
            st.pyplot(fig)
else:
    st.info("Please upload an ECG CSV file to begin.")
