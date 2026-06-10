import os
import urllib.request
import scipy.io
import numpy as np
import scipy.fft
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

# Setup Directories
work_dir = r"c:\Users\sallu\Desktop\Estudios\Estudios\CICLO 9\IA\UNIDAD 3\CWRU_Signal_Analysis"
os.makedirs(work_dir, exist_ok=True)
os.chdir(work_dir)

# 1. DOWNLOAD FILES
files_to_download = {
    'normal_97.mat': 'https://engineering.case.edu/sites/default/files/97.mat',
    'fault_105.mat': 'https://engineering.case.edu/sites/default/files/105.mat'
}

print("--- 1. DESCARGA DE DATASETS DE LA CWRU ---")
headers = {'User-Agent': 'Mozilla/5.0'}
for filename, url in files_to_download.items():
    if not os.path.exists(filename):
        print(f"Descargando {filename} desde la CWRU...")
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as response, open(filename, 'wb') as out_file:
            out_file.write(response.read())
        print(f"{filename} descargado exitosamente.")
    else:
        print(f"El archivo {filename} ya existe localmente.")

# 2. LOAD DATA
print("\n--- 2. CARGANDO ARCHIVOS DE MAT/MATLAB ---")
normal_data = scipy.io.loadmat('normal_97.mat')
fault_data = scipy.io.loadmat('fault_105.mat')

# Inspect variables in MAT files
print("\nVariables en normal_97.mat:")
print([k for k in normal_data.keys() if not k.startswith('__')])
print("\nVariables en fault_105.mat:")
print([k for k in fault_data.keys() if not k.startswith('__')])

# Extract time-series acceleration signal (Drive End)
# Normally: 'X097_DE_time' for normal, 'X105_DE_time' for fault
sig_normal = normal_data['X097_DE_time'].flatten()
sig_fault = fault_data['X105_DE_time'].flatten()

# CWRU Drive End fault data sampling rate is 12000 Hz (12 kHz)
fs = 12000 

# 3. TIME DOMAIN COMPARISON
print("\n--- 3. GENERANDO GRÁFICO EN EL DOMINIO DEL TIEMPO ---")
N_samples = 2000  # Number of samples to plot (~0.16 seconds)
t = np.arange(N_samples) / fs

plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.plot(t, sig_normal[:N_samples], color='green', linewidth=1)
plt.title("Rodamiento Normal (Sano) - Dominio del Tiempo")
plt.ylabel("Aceleración (g)")
plt.grid(True, alpha=0.3)

plt.subplot(2, 1, 2)
plt.plot(t, sig_fault[:N_samples], color='red', linewidth=1)
plt.title("Rodamiento Defectuoso (Falla de Pista Interna) - Dominio del Tiempo")
plt.xlabel("Tiempo (s)")
plt.ylabel("Aceleración (g)")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('comparacion_tiempo.png', dpi=150)
plt.close()
print("Gráfico 'comparacion_tiempo.png' guardado.")

# 4. FREQUENCY DOMAIN (FFT)
print("\n--- 4. CALCULANDO LA FFT DE AMBAS SEÑALES ---")
# Apply FFT to a larger chunk for better frequency resolution
N_fft = 8192
normal_fft = scipy.fft.fft(sig_normal[:N_fft])
fault_fft = scipy.fft.fft(sig_fault[:N_fft])
freqs = scipy.fft.fftfreq(N_fft, 1/fs)

# Positive frequencies only
pos_mask = freqs >= 0
freqs = freqs[pos_mask]
normal_mag = (2.0 / N_fft) * np.abs(normal_fft[pos_mask])
fault_mag = (2.0 / N_fft) * np.abs(fault_fft[pos_mask])

plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.plot(freqs, normal_mag, color='green', linewidth=1)
plt.title("Espectro de Frecuencia (FFT) - Rodamiento Normal")
plt.ylabel("Magnitud")
plt.xlim(0, 3000)  # CWRU signals are low-frequency rich
plt.grid(True, alpha=0.3)

plt.subplot(2, 1, 2)
plt.plot(freqs, fault_mag, color='red', linewidth=1)
plt.title("Espectro de Frecuencia (FFT) - Falla de Pista Interna")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Magnitud")
plt.xlim(0, 3000)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('comparacion_frecuencia_fft.png', dpi=150)
plt.close()
print("Gráfico 'comparacion_frecuencia_fft.png' guardado.")

# 5. SPECTROGRAM (STFT)
print("\n--- 5. CALCULANDO ESPECTROGRAMAS DE AMBAS SEÑALES ---")
# Use a window size of 256 and overlap of 128
f_norm, t_norm, Sxx_norm = spectrogram(sig_normal[:fs*2], fs, nperseg=256, noverlap=128)
f_fault, t_fault, Sxx_fault = spectrogram(sig_fault[:fs*2], fs, nperseg=256, noverlap=128)

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.pcolormesh(t_norm, f_norm, 10 * np.log10(Sxx_norm + 1e-8), shading='gouraud', cmap='viridis')
plt.title("Espectrograma - Rodamiento Normal")
plt.ylabel("Frecuencia (Hz)")
plt.xlabel("Tiempo (s)")
plt.ylim(0, 4000)
plt.colorbar(label="Potencia (dB)")

plt.subplot(1, 2, 2)
plt.pcolormesh(t_fault, f_fault, 10 * np.log10(Sxx_fault + 1e-8), shading='gouraud', cmap='plasma')
plt.title("Espectrograma - Falla Pista Interna")
plt.xlabel("Tiempo (s)")
plt.ylim(0, 4000)
plt.colorbar(label="Potencia (dB)")

plt.tight_layout()
plt.savefig('comparacion_espectrograma.png', dpi=150)
plt.close()
print("Gráfico 'comparacion_espectrograma.png' guardado.")

print("\n--- ¡SESIÓN 1 DSP FINALIZADA CON ÉXITO! ---")
print("Puedes verificar las imágenes en la carpeta CWRU_Signal_Analysis.")
