"""
sim_fidac_ganancia_skew_ruido.py

Efecto de la ganancia, el skew y el ruido de los sub-DACs en la salida del
FI-DAC (fidac.py), en punto flotante. Se compara la salida nominal contra la
salida con cada efecto por separado y con todos juntos, y se imprime la SNR
respecto del nominal.

Uso:
    python sim_fidac_ganancia_skew_ruido.py
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np
import matplotlib.pyplot as plt
from fidac import fidac, sortear_ganancias, sortear_skews  # type: ignore
from fidac import FS_FINO, N_SUB  # type: ignore

GAIN_MIS = 0.05                   # desvío de la ganancia de los sub-DACs
TIME_SKEW = 0.2                   # skew máximo, en puntos de la grilla fina
SNR_RUIDO_DB = 50                 # SNR del ruido de entrada de los sub-DACs
SEMILLA = 1

B = 18.75e9                       # ancho de banda nominal de los sub-DACs
ORDEN = 2                         # orden del Butterworth de los sub-DACs
N_MUESTRAS = 1024                 # muestras de la señal de prueba (72 GS/s)


def snr_db(y, y_nominal):
    """SNR de y respecto de la salida nominal [dB]."""
    return 10 * np.log10(np.sum(y_nominal ** 2) / np.sum((y - y_nominal) ** 2))


if __name__ == "__main__":
    # Señal de prueba: la misma que usa sim_fidac.py (uniforme entre -0.5 y 0.5)
    x = np.random.default_rng(1).uniform(-0.5, 0.5, N_MUESTRAS)
    sigma = np.std(x) * 10 ** (-SNR_RUIDO_DB / 20)

    B_sub = [B] * N_SUB
    ganancia = {"baja": sortear_ganancias(GAIN_MIS, SEMILLA),
                "alta": sortear_ganancias(GAIN_MIS, SEMILLA + 1)}
    skew = {"baja": sortear_skews(TIME_SKEW, SEMILLA + 2),
            "alta": sortear_skews(TIME_SKEW, SEMILLA + 3)}

    # Cada caso: qué efectos se prenden
    casos = {
        "nominal": dict(),
        "ganancia": dict(ganancia_baja=ganancia["baja"], ganancia_alta=ganancia["alta"]),
        "skew": dict(skew_baja=skew["baja"], skew_alta=skew["alta"]),
        "ruido": dict(sigma_ruido=sigma, semilla_ruido=SEMILLA + 4),
    }
    casos["todos"] = {**casos["ganancia"], **casos["skew"], **casos["ruido"]}

    salidas = {nombre: fidac(x, B_sub, B_sub, ORDEN, **efectos)
               for nombre, efectos in casos.items()}

    print(f"Ganancia (desvío {GAIN_MIS}), skew (máx. {TIME_SKEW} pts finos), "
          f"ruido ({SNR_RUIDO_DB} dB de SNR de entrada)")
    print("SNR respecto del nominal:")
    for nombre in casos:
        if nombre != "nominal":
            print(f"  {nombre:9s}: {snr_db(salidas[nombre], salidas['nominal']):6.1f} dB")

    # Una sola figura: salidas arriba, diferencia con el nominal abajo
    t_ns = np.arange(len(salidas["nominal"])) / FS_FINO * 1e9
    zoom = slice(len(t_ns) // 2, len(t_ns) // 2 + 400)       # ya sin el arranque

    color = {nombre: f"C{k}" for k, nombre in enumerate(salidas)}   # un color por caso

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(9, 7))
    for nombre, y in salidas.items():
        if nombre in ("nominal", "todos"):
            ax1.plot(t_ns[zoom], y[zoom], color=color[nombre], label=nombre)
        if nombre != "nominal":
            ax2.plot(t_ns[zoom], (y - salidas["nominal"])[zoom], color=color[nombre],
                     label=f"{nombre}: SNR {snr_db(y, salidas['nominal']):.1f} dB")
    ax1.set_ylabel("amplitud")
    ax1.set_title("Salida del FI-DAC: nominal y con todos los efectos")
    ax1.legend(fontsize=8)
    ax1.grid(True)
    ax2.set_xlabel("tiempo [ns]")
    ax2.set_ylabel("diferencia con el nominal")
    ax2.legend(fontsize=8)
    ax2.grid(True)
    plt.show()
