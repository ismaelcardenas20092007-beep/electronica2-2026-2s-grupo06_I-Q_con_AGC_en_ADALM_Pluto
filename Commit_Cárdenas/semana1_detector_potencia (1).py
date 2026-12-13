"""
Semana 1 - Detector de potencia sobre señal I/Q sintética (plan alterno, sin ADALM-Pluto).
Objetivo 1 de la guía: P[n] = I[n]^2 + Q[n]^2  (fs = 2,5 MSPS, portadora de prueba 2,45 GHz).

Mejoras respecto a una versión básica:
  - Semilla fija (resultados reproducibles) y parámetros agrupados en constantes.
  - Funciones separadas (generar_iq, detector_potencia) reutilizables en la semana 2.
  - Validación numérica: potencia medida vs. potencia teórica A^2 + 2*sigma^2.
  - Gráficas: potencia en el tiempo (con niveles teóricos) y espectro (verifica el tono).
"""
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------- Parámetros -----------------------------
FS = 2.5e6            # Frecuencia de muestreo [Hz] (2,5 MSPS)
N = 5000              # Muestras (2 ms)
F_BB = 100e3          # Tono complejo en banda base [Hz]
A1, A2 = 0.5, 2.0     # Amplitud antes / después del escalón
T_STEP = 1e-3         # Instante del escalón [s]
SIGMA = 0.1           # Desviación estándar del ruido por componente (I y Q)
SEED = 42


def generar_iq(fs=FS, n=N, f_bb=F_BB, a1=A1, a2=A2, t_step=T_STEP, sigma=SIGMA, seed=SEED):
    """Devuelve (t, x) con x[n] = I[n] + jQ[n]: tono complejo con escalón de amplitud y AWGN."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    amp = np.where(t < t_step, a1, a2)
    ruido = sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return t, amp * np.exp(1j * 2 * np.pi * f_bb * t) + ruido


def detector_potencia(x):
    """Potencia instantánea P[n] = I^2 + Q^2 (sin raíz cuadrada)."""
    return x.real ** 2 + x.imag ** 2


if __name__ == "__main__":
    t, x = generar_iq()
    P = detector_potencia(x)

    # --- Validación: P_teórica = A^2 + 2*sigma^2 (el ruido aporta sigma^2 en I y en Q)
    k = int(T_STEP * FS)
    for nombre, tramo, A in (("Antes del escalón", P[:k], A1), ("Después del escalón", P[k:], A2)):
        p_teo = A ** 2 + 2 * SIGMA ** 2
        print(f"{nombre:22s}: P_media = {tramo.mean():.4f} | P_teórica = {p_teo:.4f} | "
              f"desv. est. = {tramo.std():.4f}")

    # --- Gráficas
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.5))
    ax[0].plot(t * 1e3, P, lw=0.8, label=r"Potencia instantánea $P=I^2+Q^2$")
    ax[0].hlines([A1**2 + 2*SIGMA**2], 0, T_STEP*1e3, colors="k", ls=":", label="Nivel teórico")
    ax[0].hlines([A2**2 + 2*SIGMA**2], T_STEP*1e3, t[-1]*1e3, colors="k", ls=":")
    ax[0].axvline(T_STEP * 1e3, color="r", ls="--", label="Escalón de amplitud (1,0 ms)")
    ax[0].set(xlabel="Tiempo (ms)", ylabel="Potencia (u.a.)",
              title="Detector de potencia sobre señal I/Q sintética (2,5 MSPS)")
    ax[0].grid(alpha=0.4); ax[0].legend(loc="center right")

    f = np.fft.fftshift(np.fft.fftfreq(N, 1 / FS)) / 1e3
    S = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(x * np.hanning(N)))) / N + 1e-12)
    ax[1].plot(f, S, lw=0.8)
    ax[1].set(xlabel="Frecuencia (kHz)", ylabel="Magnitud (dB)",
              title="Espectro de x[n]: tono en banda base de 100 kHz")
    ax[1].grid(alpha=0.4)

    plt.tight_layout()
    plt.savefig("semana1_potencia.png", dpi=150)
    plt.show()
