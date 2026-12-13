"""
Semana 2 - Filtro IIR de primer orden (Obj. 2) y AGC con potencia de referencia (Obj. 3).

Filtro IIR:  y[n] = alpha*x[n] + (1-alpha)*y[n-1]
  - constante de tiempo  tau ~ 1/(alpha*fs)
  - reducción de varianza del ruido blanco  var(y)/var(x) = alpha/(2-alpha)

AGC (lazo en escala logarítmica, el IIR queda DENTRO del lazo):
  p_inst = |g*x|^2 ;  p_est = IIR(p_inst) ;  g <- g*exp(mu*(ln P_ref - ln p_est))
  Aproximando en tiempo continuo el lazo es de 2º orden:
      s^2 + alpha*s + 2*mu*alpha = 0  ->  wn = sqrt(2*mu*alpha),  zeta = sqrt(alpha/(8*mu))
  Es solo un modelo de pequeña señal: explica el "ringing" (zeta < 1), pero el escalón de 23 dB
  es un fenómeno de gran señal, así que alpha y mu se eligen con un barrido numérico (sección 2).

Mejoras: semilla fija, funciones reutilizables, barrido de alpha y de (alpha, mu), métricas (tiempo de convergencia ±5 %, sobreimpulso, error en régimen)
y promedio de Monte Carlo para que el tiempo de convergencia no dependa de una sola realización de ruido.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter

FS = 2.5e6
N = 10000
F_BB = 50e3
A1, A2 = 0.4, 2.0
T_STEP = 1.5e-3
SIGMA = 0.08
P_REF = 1.0
G_MIN, G_MAX = 0.05, 20.0
BANDA = 0.05          # ±5 % alrededor de P_REF
SEED = 7


def generar_iq(rng, n=N):
    t = np.arange(n) / FS
    amp = np.where(t < T_STEP, A1, A2)
    ruido = SIGMA * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return t, amp * np.exp(1j * 2 * np.pi * F_BB * t) + ruido


def iir(p, alpha):
    """y[n] = alpha*p[n] + (1-alpha)*y[n-1] (lfilter, condición inicial 0)."""
    return lfilter([alpha], [1, -(1 - alpha)], p)


def agc(x, alpha, mu, p_ref=P_REF):
    """Lazo AGC. Devuelve (y_agc, p_est, ganancia)."""
    n = len(x)
    y = np.empty(n, dtype=complex); p_est = np.empty(n); g_hist = np.empty(n)
    g, pe = 1.0, 0.0
    for k in range(n):
        y[k] = g * x[k]
        pe = alpha * (y[k].real ** 2 + y[k].imag ** 2) + (1 - alpha) * pe
        g = np.clip(g * np.exp(mu * (np.log(p_ref) - np.log(pe + 1e-12))), G_MIN, G_MAX)
        p_est[k], g_hist[k] = pe, g
    return y, p_est, g_hist


def t_convergencia(p_est, t, t0=T_STEP, p_ref=P_REF, banda=BANDA):
    """Tiempo desde t0 tras el cual p_est permanece dentro de ±banda*p_ref hasta el final."""
    k0 = int(t0 * FS)
    fuera = np.abs(p_est[k0:] / p_ref - 1) > banda
    if not fuera.any():
        return 0.0
    ult = np.nonzero(fuera)[0][-1]
    return np.nan if ult + 1 >= len(fuera) else t[k0 + ult + 1] - t0


def metricas(p_est, t):
    k0 = int(T_STEP * FS)
    return dict(t_conv=t_convergencia(p_est, t),
                sobreimpulso=(p_est[k0:].max() / P_REF - 1) * 100,
                err_ss=(p_est[-2000:].mean() / P_REF - 1) * 100)


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    t, x = generar_iq(rng)
    p_inst = x.real ** 2 + x.imag ** 2

    # ---------- 1) Barrido de alpha (lazo abierto, sin AGC): ruido vs rapidez ----------
    print("=== Filtro IIR en lazo abierto (tramo de amplitud constante A2) ===")
    print(f"{'alpha':>7} {'tau [us]':>9} {'f-3dB [kHz]':>12} {'var. out/in (teo)':>18} {'var. out/in (med)':>18}")
    k_ss = slice(int(2.5e-3 * FS), N)           # régimen permanente
    alphas = [0.2, 0.05, 0.01, 0.002]
    for a in alphas:
        y = iir(p_inst, a)
        tau = 1 / (a * FS) * 1e6
        f3 = -np.log(1 - a) * FS / (2 * np.pi) / 1e3          # frecuencia de corte -3 dB exacta
        print(f"{a:7.3f} {tau:9.1f} {f3:12.2f} {a/(2-a):18.4f} {y[k_ss].var()/p_inst[k_ss].var():18.4f}")

    # ---------- 2) Barrido (alpha, mu) del AGC: compromiso rapidez / rizado de ganancia ----------
    print("\n=== Barrido AGC (una realización) ===")
    print(f"{'alpha':>6} {'mu':>6} {'t_conv [ms]':>12} {'pico P_est [%]':>15} {'rizado g [%]':>13}")
    for a in (0.01, 0.02, 0.05):
        for mu in (0.005, 0.01, 0.02, 0.05):
            _, pe, g = agc(x, a, mu); m = metricas(pe, t)
            print(f"{a:6.2f} {mu:6.3f} {m['t_conv']*1e3:12.3f} {m['sobreimpulso']:15.1f} "
                  f"{g[-2000:].std()/g[-2000:].mean()*100:13.2f}")

    # ---------- 3) Comparación y Monte Carlo (200 realizaciones de ruido) ----------
    casos = {"α=0,01  μ=0,02": (0.01, 0.02), "α=0,02  μ=0,02": (0.02, 0.02)}
    res = {}
    print("\n=== Comparación (una realización) ===")
    for nombre, (a, mu) in casos.items():
        _, pe, g = agc(x, a, mu); res[nombre] = (pe, g); m = metricas(pe, t)
        print(f"{nombre}: t_conv = {m['t_conv']*1e3:.3f} ms | pico = {m['sobreimpulso']:.0f} % | "
              f"error ss = {m['err_ss']:+.2f} % | g antes/después = {g[int(1.4e-3*FS)]:.3f} / {g[-1]:.3f}")
    print("\n=== Monte Carlo (200 realizaciones) ===")
    for nombre, (a, mu) in casos.items():
        tc = np.array([t_convergencia(agc(generar_iq(np.random.default_rng(1000 + s))[1], a, mu)[1], t)
                       for s in range(200)]) * 1e3
        print(f"{nombre}: t_conv medio = {np.nanmean(tc):.3f} ms | desv = {np.nanstd(tc):.3f} ms | "
              f"máx = {np.nanmax(tc):.3f} ms | sin converger: {np.isnan(tc).sum()}")

    # ---------- Gráficas ----------
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    ax[0].plot(t * 1e3, p_inst, lw=0.5, alpha=0.5, label="Potencia instantánea (entrada)")
    ax[0].plot(t * 1e3, iir(p_inst, 0.01), "k", lw=1.2, label="IIR α=0,01 (lazo abierto)")
    ax[0].set_ylabel("Potencia (u.a.)"); ax[0].set_title("Entrada y filtrado IIR sin AGC"); ax[0].legend(); ax[0].grid(alpha=.4)
    for nombre, (pe, g) in res.items():
        ax[1].plot(t * 1e3, pe, label=nombre)
        ax[2].plot(t * 1e3, g, label=nombre)
    ax[1].axhline(P_REF, color="r", ls="--", label="P_ref = 1,0")
    ax[1].axhspan(P_REF*(1-BANDA), P_REF*(1+BANDA), color="r", alpha=.1, label="Banda ±5 %")
    ax[1].set_ylim(0, 5); ax[1].set_ylabel("P_est (u.a.)"); ax[1].set_title("Potencia estimada a la salida del AGC")
    ax[2].set_ylabel("Ganancia lineal"); ax[2].set_xlabel("Tiempo (ms)"); ax[2].set_title("Ganancia del AGC")
    for a_ in ax[1:]: a_.legend(); a_.grid(alpha=.4)
    for a_ in ax: a_.axvline(T_STEP * 1e3, color="gray", ls=":")
    plt.tight_layout(); plt.savefig("semana2_iir_agc.png", dpi=150); plt.show()
