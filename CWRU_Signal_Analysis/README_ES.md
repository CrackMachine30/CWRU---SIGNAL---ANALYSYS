# 🚀 Diagnóstico de Fallas en Rodamientos (CWRU) - Fase 1: Procesamiento de Señales (DSP)

Este repositorio contiene la primera fase del desarrollo de un sistema industrial de mantenimiento predictivo enfocado en el diagnóstico automático de fallas en motores eléctricos. En esta sección se aborda la ingesta de datos del **dataset de rodamientos de la CWRU**, el filtrado, la extracción de espectros mediante **FFT** y la visualización en tiempo-frecuencia usando **Espectrogramas (STFT)**.

---

## 📂 Enlaces de los Datasets Utilizados

El análisis se realiza con datos experimentales reales provistos por el **Bearing Data Center de la Case Western Reserve University (CWRU)**. Los archivos están en formato MATLAB (`.mat`) y corresponden al sensor del extremo del acoplamiento (Drive End) con una frecuencia de muestreo de **$12\text{ kHz}$**:

1.  **Rodamiento en Estado Normal (Sano):**
    *   Archivo: `normal_97.mat`
    *   Enlace de descarga directa: [97.mat (CWRU)](https://engineering.case.edu/sites/default/files/97.mat)
2.  **Rodamiento con Falla en Pista Interna (0.007 pulgadas):**
    *   Archivo: `fault_105.mat`
    *   Enlace de descarga directa: [105.mat (CWRU)](https://engineering.case.edu/sites/default/files/105.mat)

---

## 📈 Análisis Detallado de los Gráficos Generados

El script de Python `cwru_analysis.py` carga de forma automatizada estos archivos y genera tres gráficos comparativos cruciales para el análisis de fallas:

### 1. Análisis en el Dominio del Tiempo (`assets/comparacion_tiempo.png`)
Muestra la aceleración física medida en gravedades ($g$) a lo largo de un intervalo de $0.16\text{ segundos}$ ($2000$ muestras).

![Comparación en el Dominio del Tiempo](assets/comparacion_tiempo.png)

*   **Rodamiento Sano (Gráfico Superior - Verde):** La señal oscila de forma suave y controlada con amplitudes muy bajas que apenas alcanzan los $\pm 0.1\text{ g}$. Esto denota un rodamiento girando libremente sin restricciones físicas ni impactos.
*   **Rodamiento Defectuoso (Gráfico Inferior - Rojo):** Muestra picos transitorios recurrentes de alta energía que alcanzan los $\pm 1.5\text{ g}$ a $\pm 2.0\text{ g}$. Cada uno de estos picos representa el impacto metálico instantáneo que ocurre cuando las bolas de acero golpean la micro-grieta en la pista interna.

---

### 2. Análisis en el Dominio de la Frecuencia - FFT (`assets/comparacion_frecuencia_fft.png`)
Transforma la señal temporal mediante la FFT con una ventana de $8192$ muestras para identificar las frecuencias físicas de vibración.

![Comparación de Espectros FFT](assets/comparacion_frecuencia_fft.png)

*   **Rodamiento Sano (Gráfico Superior - Verde):** Muestra un espectro con muy poca energía general. Se observan pequeñas crestas por debajo de los $500\text{ Hz}$ que representan el giro natural del motor y el ruido eléctrico residual.
*   **Rodamiento Defectuoso (Gráfico Inferior - Rojo):** Presenta picos masivos de energía concentrados en bandas de frecuencia específicas (especialmente entre $500\text{ Hz}$ y $1500\text{ Hz}$). Estos picos representan la vibración estructural del motor al ser excitado periódicamente por la falla de la pista interna.

---

### 3. Análisis en Tiempo-Frecuencia - Espectrograma (`assets/comparacion_espectrograma.png`)
Representa la densidad de potencia espectral ($dB$) combinando el tiempo (eje X) y la frecuencia (eje Y) mediante una Transformada de Fourier de Tiempo Corto (STFT).

![Comparación de Espectrogramas](assets/comparacion_espectrograma.png)

*   **Espectrograma Normal (Izquierda):** El fondo es dominantemente oscuro (morado), indicando baja potencia espectral. Se aprecian líneas horizontales estables y continuas (ej. a los $1000\text{ Hz}$ y $2100\text{ Hz}$) que corresponden a la resonancia natural del motor operando en un estado saludable y constante.
*   **Espectrograma con Falla (Derecha):**
    *   **Estriaciones Verticales Periódicas:** Se observan líneas verticales repetitivas a lo largo del tiempo. Cada línea representa la liberación instantánea de energía en banda ancha causada por los impactos de las bolas contra la falla.
    *   **Nubes de Alta Frecuencia:** Nubes amarillas de alta densidad de energía concentradas entre los $2500\text{ Hz}$ y $3700\text{ Hz}$. Esto indica que la vibración de los impactos repetitivos está excitando las resonancias de alta frecuencia de la carcasa metálica del rodamiento.

---

## 💻 Código de Procesamiento en Python

Este es el script completo `cwru_analysis.py` implementado para el preprocesamiento de las señales:

```python
import os
import urllib.request
import scipy.io
import numpy as np
import scipy.fft
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

# Cargar archivos de MATLAB (.mat)
normal_data = scipy.io.loadmat('normal_97.mat')
fault_data = scipy.io.loadmat('fault_105.mat')

# Extraer señales de aceleración del extremo de acoplamiento (DE)
sig_normal = normal_data['X097_DE_time'].flatten()
sig_fault = fault_data['X105_DE_time'].flatten()
fs = 12000  # Frecuencia de muestreo (12 kHz)

# Calcular FFT (8192 puntos)
N_fft = 8192
normal_fft = scipy.fft.fft(sig_normal[:N_fft])
fault_fft = scipy.fft.fft(sig_fault[:N_fft])
freqs = scipy.fft.fftfreq(N_fft, 1/fs)

# Filtrar frecuencias positivas
pos_mask = freqs >= 0
freqs = freqs[pos_mask]
normal_mag = (2.0 / N_fft) * np.abs(normal_fft[pos_mask])
fault_mag = (2.0 / N_fft) * np.abs(fault_fft[pos_mask])
```

---

## 🗺️ Siguientes Pasos de la Ruta de Estudio

Una vez validados los espectros y comprendida la física de la señal, la siguiente sesión del calendario consiste en:
1.  **Diseño de Filtros Digitales:** Implementar filtros pasa-bandas específicos para eliminar ruidos externos y centrar el análisis únicamente en las bandas de resonancia excitadas.
2.  **Segmentación para Machine Learning:** Cortar las señales en ventanas temporales uniformes para generar el conjunto final de tensores que alimentará a los clasificadores.
