import numpy as np
import matplotlib.pyplot as plt

# Semilla para reproducibilidad de resultados en el repositorio
np.random.seed(42)

# Parámetros del proyecto (ADALM-Pluto @ 2.45 GHz, fs = 2.5 MSPS)
fs = 2.5e6          # Frecuencia de muestreo: 2.5 MSPS
N = 5000            # Número de muestras (ventana total de 2 ms)
t = np.arange(N) / fs

# Señal I/Q sintética (banda base compleja con 3 escalones de amplitud y ruido AWGN)
f_bb = 50e3         # Frecuencia del tono en banda base (50 kHz)
# Escalones de amplitud: baja (0.5), alta (2.0) y media (1.0)
amp = np.piecewise(
    t,
    [t < 0.6e-3, (t >= 0.6e-3) & (t < 1.4e-3), t >= 1.4e-3],
    [0.5, 2.0, 1.0]
)
ruido = 0.1 * (np.random.randn(N) + 1j * np.random.randn(N))

x = amp * np.exp(1j * 2 * np.pi * f_bb * t) + ruido
I = np.real(x)
Q = np.imag(x)

# Objetivo 1: Detector de potencia instantánea P[n] = I[n]^2 + Q[n]^2
P_inst = I**2 + Q**2

# Suavizado mediante promedio móvil (ventana de 25 muestras = 10 us)
ventana = 25
P_prom = np.convolve(P_inst, np.ones(ventana) / ventana, mode="same")

# Potencia teórica esperada: A^2 + 2*sigma^2 (varianza de ruido complejo)
sigma_sq = 2 * (0.1**2)
P_teorica = amp**2 + sigma_sq

# Métricas cuantitativas por tramo en consola
tramo1 = t < 0.6e-3
tramo2 = (t >= 0.6e-3) & (t < 1.4e-3)
tramo3 = t >= 1.4e-3

print("=== MÉTRICAS SEMANA 1: DETECTOR DE POTENCIA I/Q ===")
print(f"Tramo 1 (A=0.5) -> Media medida: {np.mean(P_inst[tramo1]):.4f} | Teórica: {0.5**2 + sigma_sq:.4f}")
print(f"Tramo 2 (A=2.0) -> Media medida: {np.mean(P_inst[tramo2]):.4f} | Teórica: {2.0**2 + sigma_sq:.4f}")
print(f"Tramo 3 (A=1.0) -> Media medida: {np.mean(P_inst[tramo3]):.4f} | Teórica: {1.0**2 + sigma_sq:.4f}")

# Gráfica comparativa en 2 paneles
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

# Panel 1: Componentes en fase (I) y cuadratura (Q)
ax1.plot(t * 1e3, I, label="Componente I (En fase)", color="#1f77b4", alpha=0.85, linewidth=0.9)
ax1.plot(t * 1e3, Q, label="Componente Q (Cuadratura)", color="#ff7f0e", alpha=0.75, linewidth=0.9)
ax1.set_ylabel("Amplitud (u.a.)")
ax1.set_title("Semana 1: Señal I/Q Sintética y Detector de Potencia (2.5 MSPS)")
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(loc="upper right")

# Panel 2: Potencia instantánea, promediada y teórica
ax2.plot(t * 1e3, P_inst, label="Potencia instantánea $P[n] = I^2 + Q^2$", color="#9467bd", alpha=0.45, linewidth=0.8)
ax2.plot(t * 1e3, P_prom, label=f"Potencia promediada (N={ventana})", color="#d62728", linewidth=1.6)
ax2.plot(t * 1e3, P_teorica, "--", label="Potencia teórica esperada", color="#2ca02c", linewidth=1.4)
ax2.set_xlabel("Tiempo (ms)")
ax2.set_ylabel("Potencia (u.a.)")
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.legend(loc="upper right")

plt.tight_layout()
plt.savefig("semana1_potencia_garrido.png", dpi=150)
plt.show()
