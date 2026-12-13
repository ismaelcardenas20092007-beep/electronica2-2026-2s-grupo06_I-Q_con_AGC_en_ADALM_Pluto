import numpy as np
import matplotlib.pyplot as plt

# Parámetros del proyecto
fs = 2.5e6          # 2.5 MSPS
N = 5000            # Número de muestras
t = np.arange(N) / fs

# Señal I/Q sintética (banda base compleja con cambio de amplitud y ruido)
f_bb = 50e3         # Frecuencia en banda base (50 kHz)
amp = np.where(t < 1e-3, 0.5, 2.0)  # Escalón de amplitud a 1 ms
ruido = 0.1 * (np.random.randn(N) + 1j * np.random.randn(N))

x = amp * np.exp(1j * 2 * np.pi * f_bb * t) + ruido
I = np.real(x)
Q = np.imag(x)

# Objetivo 1: Detector de potencia instantánea P = I^2 + Q^2
P_inst = I**2 + Q**2

plt.figure(figsize=(10, 4))
plt.plot(t * 1e3, P_inst, label="Potencia instantánea P = I² + Q²", alpha=0.8)
plt.xlabel("Tiempo (ms)")
plt.ylabel("Potencia (u.a.)")
plt.title("Semana 1: Detector de potencia sobre señal I/Q sintética (2.5 MSPS)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("semana1_potencia.png", dpi=150)
plt.show()
