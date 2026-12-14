import numpy as np
import matplotlib.pyplot as plt

# Semilla para reproducibilidad en el repositorio
np.random.seed(42)

# Parámetros del proyecto (ADALM-Pluto @ 2.45 GHz, fs = 2.5 MSPS)
fs = 2.5e6          # Frecuencia de muestreo: 2.5 MSPS
N = 10000           # Número de muestras (ventana de 4 ms)
t = np.arange(N) / fs

# Señal I/Q sintética con escalones de subida (0.4 -> 2.0) y bajada (2.0 -> 0.8)
f_bb = 50e3         # Frecuencia en banda base (50 kHz)
amp = np.piecewise(
    t,
    [t < 1.2e-3, (t >= 1.2e-3) & (t < 2.8e-3), t >= 2.8e-3],
    [0.4, 2.0, 0.8]
)
ruido = 0.08 * (np.random.randn(N) + 1j * np.random.randn(N))
x = amp * np.exp(1j * 2 * np.pi * f_bb * t) + ruido

# Objetivo 2: Filtro IIR de primer orden y[n] = alpha*P[n] + (1-alpha)*y[n-1]
alpha = 0.015       # Constante de tiempo tau ~ 1/(alpha*fs) = 26.7 us

# Objetivo 3: Lazo AGC con potencia de referencia
P_ref = 1.0         # Potencia objetivo
mu = 0.015          # Paso de adaptación amortiguado para evitar sobreimpulsos
gain = 1.0          # Ganancia inicial

y_agc = np.zeros(N, dtype=complex)
P_inst_arr = np.zeros(N)
P_iir = np.zeros(N)
gains = np.zeros(N)

# Inicialización con la potencia inicial para evitar transitorio artificial en t=0
p_est = abs(gain * x[0]) ** 2

for n in range(N):
    # 1. Aplicar ganancia actual del AGC
    y_agc[n] = gain * x[n]

    # 2. Detector de potencia instantánea
    p_inst = (y_agc[n].real ** 2) + (y_agc[n].imag ** 2)
    P_inst_arr[n] = p_inst

    # 3. Filtro IIR de primer orden
    p_est = alpha * p_inst + (1.0 - alpha) * p_est
    P_iir[n] = p_est

    # 4. Actualización de ganancia (control proporcional en escala logarítmica)
    error = np.log(P_ref) - np.log(p_est + 1e-12)
    gain = np.clip(gain * np.exp(mu * error), 0.05, 20.0)
    gains[n] = gain

# Métricas cuantitativas en régimen estacionario
tramo1 = (t >= 0.4e-3) & (t < 1.2e-3)
tramo2 = (t >= 1.6e-3) & (t < 2.8e-3)
tramo3 = (t >= 3.2e-3)

idx_s1 = int(1.2e-3 * fs)
idx_e1 = int(2.8e-3 * fs)
fuera_t2 = np.where(np.abs(P_iir[idx_s1:idx_e1] - P_ref) > 0.05 * P_ref)[0]
t_settle_t2 = (fuera_t2[-1] / fs) * 1e3 if len(fuera_t2) > 0 else 0.0

fuera_t3 = np.where(np.abs(P_iir[idx_e1:] - P_ref) > 0.05 * P_ref)[0]
t_settle_t3 = (fuera_t3[-1] / fs) * 1e3 if len(fuera_t3) > 0 else 0.0

print("=== MÉTRICAS SEMANA 2: FILTRO IIR + LAZO AGC ===")
print(f"Tramo 1 (A=0.4) -> P_iir media: {np.mean(P_iir[tramo1]):.4f} | Ganancia media: {np.mean(gains[tramo1]):.4f}")
print(f"Tramo 2 (A=2.0) -> P_iir media: {np.mean(P_iir[tramo2]):.4f} | Ganancia media: {np.mean(gains[tramo2]):.4f}")
print(f"Tramo 3 (A=0.8) -> P_iir media: {np.mean(P_iir[tramo3]):.4f} | Ganancia media: {np.mean(gains[tramo3]):.4f}")
print(f"Tiempo establecimiento (+-5%) subida A=0.4->2.0: {t_settle_t2:.3f} ms")
print(f"Tiempo establecimiento (+-5%) bajada A=2.0->0.8: {t_settle_t3:.3f} ms")
print(f"Reducción de varianza de potencia (Tramo 2): {(1 - np.var(P_iir[tramo2])/np.var(P_inst_arr[tramo2]))*100:.2f}%")

# Gráfica comparativa de 3 paneles
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)

ax1.plot(t * 1e3, y_agc.real, label="Componente I regulada ($I_{AGC}$)", color="#1f77b4", alpha=0.85, linewidth=0.8)
ax1.plot(t * 1e3, y_agc.imag, label="Componente Q regulada ($Q_{AGC}$)", color="#ff7f0e", alpha=0.7, linewidth=0.8)
ax1.set_ylabel("Amplitud (u.a.)")
ax1.set_title("Semana 2: Filtro IIR de Primer Orden y Lazo AGC (2.5 MSPS)")
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(loc="upper right")

ax2.plot(t * 1e3, P_inst_arr, label="Potencia instantánea $P[n]$", color="#9467bd", alpha=0.35, linewidth=0.7)
ax2.plot(t * 1e3, P_iir, label=f"Potencia filtrada IIR ($\\alpha={alpha}$)", color="#0052cc", linewidth=1.7)
ax2.axhline(P_ref, color="#d62728", linestyle="--", linewidth=1.3, label="Referencia ($P_{ref} = 1.0$)")
ax2.set_ylabel("Potencia (u.a.)")
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.legend(loc="upper right")

ax3.plot(t * 1e3, gains, color="#2ca02c", linewidth=1.7, label=f"Ganancia lineal del AGC ($\\mu={mu}$)")
ax3.set_xlabel("Tiempo (ms)")
ax3.set_ylabel("Ganancia lineal")
ax3.grid(True, linestyle="--", alpha=0.5)
ax3.legend(loc="upper right")

plt.tight_layout()
plt.savefig("semana2_iir_agc_garrido.png", dpi=150)
plt.show()   
