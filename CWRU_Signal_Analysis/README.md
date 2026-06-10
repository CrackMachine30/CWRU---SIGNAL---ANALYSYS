# 🚀 CWRU Bearing Fault Diagnosis - Phase 1: Digital Signal Processing (DSP)

This repository contains the first development phase of an industrial predictive maintenance system focused on automatic fault diagnosis in electric motors. In this section, we cover data ingestion from the **CWRU Bearing Dataset**, filtering, frequency spectrum extraction via **FFT**, and time-frequency visualization using **STFT Spectrograms**.

---

## 📂 Download Links for the Datasets Used

The analysis uses real experimental data provided by the **Bearing Data Center of Case Western Reserve University (CWRU)**. The files are in MATLAB (`.mat`) format and correspond to the Drive End sensor with a sampling rate of **$12\text{ kHz}$**:

1.  **Normal Baseline Bearing (Healthy):**
    *   File: `normal_97.mat`
    *   Direct Download Link: [97.mat (CWRU)](https://engineering.case.edu/sites/default/files/97.mat)
2.  **Bearing with Inner Race Fault (0.007" Defect):**
    *   File: `fault_105.mat`
    *   Direct Download Link: [105.mat (CWRU)](https://engineering.case.edu/sites/default/files/105.mat)

---

## 📈 Detailed Analysis of the Generated Plots

The Python script `cwru_analysis.py` automatically downloads and processes these files, generating three crucial comparison plots for diagnosis:

### 1. Time-Domain Analysis (`assets/comparacion_tiempo.png`)
Shows the physical acceleration measured in gravity ($g$) over a $0.16\text{-second}$ window ($2000$ samples).

![Time-Domain Comparison](assets/comparacion_tiempo.png)

*   **Healthy Bearing (Top Plot - Green):** The signal oscillates smoothly with very low amplitudes, barely reaching $\pm 0.1\text{ g}$. This indicates a bearing rotating freely without physical impediments or impacts.
*   **Faulty Bearing (Bottom Plot - Red):** Displays recurrent, high-energy transient spikes reaching $\pm 1.5\text{ g}$ to $\pm 2.0\text{ g}$. Each of these spikes represents the instant metallic impact that occurs when the steel balls strike the micro-crack on the inner race.

---

### 2. Frequency-Domain Analysis - FFT (`assets/comparacion_frecuencia_fft.png`)
Transforms the time signal via the FFT using a window of $8192$ samples to identify the physical vibration frequencies.

![FFT Spectrum Comparison](assets/comparacion_frecuencia_fft.png)

*   **Healthy Bearing (Top Plot - Green):** Shows a spectrum with very low overall energy. Small peaks below $500\text{ Hz}$ represent the motor's natural rotation and residual electrical noise.
*   **Faulty Bearing (Bottom Plot - Red):** Displays massive energy peaks concentrated in specific frequency bands (especially between $500\text{ Hz}$ and $1500\text{ Hz}$). These peaks represent the structural vibration of the motor as it is periodically excited by the inner race fault.

---

### 3. Time-Frequency Domain Analysis - Spectrogram (`assets/comparacion_espectrograma.png`)
Represents the Power Spectral Density ($dB$) combining time (X-axis) and frequency (Y-axis) via a Short-Time Fourier Transform (STFT).

![Spectrogram Comparison](assets/comparacion_espectrograma.png)

*   **Normal Spectrogram (Left):** The background is dominantly dark (purple), indicating low spectral power. Clear, stable, and continuous horizontal lines are visible (e.g., at $1000\text{ Hz}$ and $2100\text{ Hz}$), corresponding to the steady-state natural resonance of the motor operating in a healthy state.
*   **Faulty Spectrogram (Right):**
    *   **Periodic Vertical Striations:** Repetitive vertical lines are visible over time. Each line represents the instantaneous wideband energy release caused by the balls hitting the defect.
    *   **High-Frequency Clouds:** High-density yellow clouds of energy concentrated between $2500\text{ Hz}$ and $3700\text{ Hz}$. This indicates that the repetitive impacts are exciting the high-frequency resonances of the bearing's metallic housing.

---

## 💻 Signal Processing Python Code

This is the complete `cwru_analysis.py` script implemented for signal preprocessing:

```python
import os
import urllib.request
import scipy.io
import numpy as np
import scipy.fft
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

# Load MATLAB (.mat) files
normal_data = scipy.io.loadmat('normal_97.mat')
fault_data = scipy.io.loadmat('fault_105.mat')

# Extract Drive End (DE) acceleration signals
sig_normal = normal_data['X097_DE_time'].flatten()
sig_fault = fault_data['X105_DE_time'].flatten()
fs = 12000  # Sampling frequency (12 kHz)

# Compute FFT (8192 points)
N_fft = 8192
normal_fft = scipy.fft.fft(sig_normal[:N_fft])
fault_fft = scipy.fft.fft(sig_fault[:N_fft])
freqs = scipy.fft.fftfreq(N_fft, 1/fs)

# Keep positive frequencies
pos_mask = freqs >= 0
freqs = freqs[pos_mask]
normal_mag = (2.0 / N_fft) * np.abs(normal_fft[pos_mask])
fault_mag = (2.0 / N_fft) * np.abs(fault_fft[pos_mask])
```

---

## 🗺️ Next Steps in the Study Roadmap

Once the spectra are validated and the signal physics are understood, the next sessions in our schedule consist of:
1.  **Digital Filter Design:** Implementing specific bandpass filters to eliminate external noise and focus the analysis solely on the excited resonance bands.
2.  **Segmentation for Machine Learning:** Slicing the signals into uniform time windows to generate the final tensor dataset that will feed the classifiers.
