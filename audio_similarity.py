# Audio Frequency Comparison and Voice Similarity Evaluation
# Author: Vinodha

import librosa
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Step 1: Load audio files
# -------------------------------
audio1, sr1 = librosa.load("audio1.wav", sr=None)
audio2, sr2 = librosa.load("audio2.wav", sr=None)

# -------------------------------
# Step 2: Plot Time-Domain Waveforms (Extra – Makes project unique)
# -------------------------------
plt.figure(figsize=(10, 4))
plt.plot(audio1, label="Audio 1", alpha=0.7)
plt.plot(audio2, label="Audio 2", alpha=0.7)
plt.title("Time Domain Waveform Comparison")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.legend()
plt.show()

# -------------------------------
# Step 3: Convert to Frequency Domain using FFT
# -------------------------------
fft1 = np.abs(np.fft.fft(audio1))
fft2 = np.abs(np.fft.fft(audio2))

# Take only positive frequencies
fft1 = fft1[:len(fft1)//2]
fft2 = fft2[:len(fft2)//2]

# -------------------------------
# Step 4: Plot Frequency Domain Graph (Main Requirement)
# -------------------------------
plt.figure(figsize=(10, 5))
plt.plot(fft1, label="Audio 1 Frequency", alpha=0.7)
plt.plot(fft2, label="Audio 2 Frequency", alpha=0.7)
plt.title("Frequency Domain Comparison")
plt.xlabel("Frequency Index")
plt.ylabel("Magnitude")
plt.legend()
plt.show()

# -------------------------------
# Step 5: Calculate Similarity Score (Cosine Similarity)
# -------------------------------
min_length = min(len(fft1), len(fft2))
fft1 = fft1[:min_length]
fft2 = fft2[:min_length]

similarity_score = np.dot(fft1, fft2) / (np.linalg.norm(fft1) * np.linalg.norm(fft2))

print("Similarity Score:", similarity_score)
