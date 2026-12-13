import numpy as np
import matplotlib.pyplot as plt

# Parámetros del proyecto
fs = 2.5e6          # 2.5 MSPS
N = 10000
t = np.arange(N) / fs

# Señal I/Q sintética con escalón de amplitud
f_bb = 50e3
amp = np.where(t < 1.5e-3, 0.4, 2.0)
ruido = 0.08 * (np.random.randn(N) + 1j * np.random.randn(N))
x = amp * np.exp(1j * 2 * np.pi * f_bb * t) + ruido

# Objetivo 2: Filtro IIR de primer orden y[n] = alpha*x[n] + (1-alpha)*y[n-1]
alpha = 0.01

# Objetivo 3: AGC con potencia de referencia
P_ref = 1.0         # Potencia objetivo
mu = 0.02           # Paso de adaptación del AGC
gain = 1.0          # Ganancia inicial

y_agc = np.zeros(N, dtype=complex)
P_iir = np.zeros(N)
gains = np.zeros(N)
p_est = 0.0

for n in range(N):
    # Aplicar ganancia actual
    y_agc[n] = gain * x[n]
    # Detector de potencia
    p_inst = (y_agc[n].real ** 2) + (y_agc[n].imag ** 2)
    # Filtro IIR
    p_est = alpha * p_inst + (1 - alpha) * p_est
    P_iir[n] = p_est
    # Actualización de ganancia (control proporcional en escala logarítmica)
    error = np.log(P_ref) - np.log(p_est + 1e-12)
    gain = gain * np.exp(mu * error)
    gain = np.clip(gain, 0.05, 20.0)  # Límites de seguridad
    gains[n] = gain

plt.figure(figsize=(10, 6))
plt.subplot(2, 1, 1)
plt.plot(t * 1e3, P_iir, label="Potencia filtrada IIR (P_est)")
plt.axhline(P_ref, color="r", linestyle="--", label="Referencia (P_ref = 1.0)")
plt.ylabel("Potencia")
plt.title("Semana 2: Respuesta del filtro IIR y convergencia del AGC")
plt.grid(True)
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(t * 1e3, gains, color="g", label="Ganancia del AGC")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Ganancia lineal")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig("semana2_iir_agc.png", dpi=150)
plt.show()
