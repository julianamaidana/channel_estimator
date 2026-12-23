"""
sim_fidac_taps.py

Cuántos taps hacen falta para aproximar el FI-DAC con un FIR, y qué cambia
ese número.

La tarea del plan: obtener aproximaciones FIR de las respuestas del FI-DAC y
estudiar el efecto de su largo L.

Palabras que se usan acá
    tap      : un coeficiente del FIR. Acá los taps se cuentan SIEMPRE a
               72 GS/s, la tasa de las muestras x[n] (un tap cada 13.9 ps).
    kernel   : una lista de L taps. El FI-DAC repite su comportamiento cada
               16 muestras (8 sub-DACs x 2 bandas), así que el FIR que lo
               copia tiene 16 kernels: la salida y[n] usa el kernel n mod 16.
    L        : taps de cada kernel.
    criterio : se corta donde lo que el FIR deja afuera es menor que el ruido
               de cuantización del DAC:
                   ENOB 7  -> -43.9 dB  (Tabla I)
                   8 bits  -> -49.9 dB  (el del marco teórico)
                   12 bits -> -74.0 dB
    Ojo: los filtros de adentro de fidac.py (en la grilla de 288 GS/s) son
    otra cosa y no se miden acá.

Dos formas de medir L, que tienen que dar lo mismo
    Método 1, impulso: se pone un 1 en x[m] y se mira cuánto dura la salida.
    Método 2, señal al azar: se ajusta por mínimos cuadrados un FIR de 16
        kernels de L taps (más una constante por kernel) y se mide cuánto
        error queda. Sirve también con ruido, cuantización y offset, donde el
        impulso no sirve.

Pruebas
    1. La respuesta al impulso: qué sale con un 1 en x[0] y en x[1].
    2. Dónde cortar: energía que queda afuera según L, y el L de cada criterio.
    3. Las 16 posiciones: el L de cada una; manda la peor.
    4. Método 2 contra método 1: con una señal al azar sale el mismo L.
    5. Distorsiones de a una: ancho de banda, ganancia, skew y offset; y
       todas más fuertes. L casi no cambia.
    6. Kernels: sin distorsiones alcanzan 4 kernels distintos; con
       distorsiones hacen falta los 16. Un FIR de un solo kernel no copia al
       FI-DAC con ningún L.
    7. Ruido y cuantización: no alargan la respuesta, ponen el piso.
    8. Qué mueve L de verdad: el criterio (bits) y el orden de los filtros.
    9. Defectos del LO: fase, amplitud, armónico y fuga. No suman taps; la
       fuga la copia la constante por kernel.

Uso
    python sim_fidac_taps.py            corre las pruebas y muestra los gráficos
    python sim_fidac_taps.py --guardar  además guarda los gráficos en docs/img/analog_channel
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np
import matplotlib.pyplot as plt
from fidac import fidac, submuestrear, N_SUB, OS  # type: ignore
from fidac import sortear_anchos_de_banda, sortear_ganancias, sortear_skews, sortear_offsets  # type: ignore


# ---------------------------------------------------------------------------
# Parámetros
# ---------------------------------------------------------------------------
B = 18.75e9                 # ancho de banda nominal de los sub-DACs (Tabla I)
ORDEN = 2                   # orden de los Butterworth, como el MATLAB
N_POS = 2 * N_SUB           # 16 posiciones: 8 sub-DACs x 2 bandas
LARGO = 256                 # muestras de entrada para el impulso (sobran)
N_AZAR = 2 ** 14            # muestras de la señal al azar
L_MAX = 25                  # L más grande que se prueba
LSB = 1 / 2 ** 8            # un LSB de 8 bits, con la señal entre -0.5 y 0.5
SNR_RUIDO_DB = 50           # ruido de los sub-DACs, como sim_fidac_ganancia_skew_ruido.py

AZUL, NARANJA, GRIS = "#257de0", "#f47230", "0.45"


def criterio_db(bits):
    """Ruido de cuantización de un DAC de esos bits, en dB respecto de la señal."""
    return -(6.02 * bits + 1.76)


CRITERIOS = {"ENOB 7": criterio_db(7), "8 bits": criterio_db(8), "12 bits": criterio_db(12)}


# ---------------------------------------------------------------------------
# Distorsiones de los sub-DACs, con semillas fijas (las del LO, más abajo)
# ---------------------------------------------------------------------------
def anchos_de_banda(desajuste):
    """Ancho de banda de cada sub-DAC, sorteado en ±desajuste (0.15 es ±15 %)."""
    return dict(B_sub_baja=sortear_anchos_de_banda(B, desajuste, semilla=2),
                B_sub_alta=sortear_anchos_de_banda(B, desajuste, semilla=5))


def ganancias(desvio):
    """Error de ganancia de cada sub-DAC, gaussiano con ese desvío (0.05 es 5 %)."""
    return dict(ganancia_baja=sortear_ganancias(desvio, semilla=1),
                ganancia_alta=sortear_ganancias(desvio, semilla=2))


def skews(maximo):
    """Skew de cada sub-DAC, entre 0 y maximo puntos finos (un punto fino son 3.5 ps)."""
    return dict(skew_baja=sortear_skews(maximo, semilla=3),
                skew_alta=sortear_skews(maximo, semilla=4))


def offsets(maximo):
    """Offset de cada sub-DAC, entre -maximo y +maximo."""
    return dict(offset_baja=sortear_offsets(maximo, semilla=3),
                offset_alta=sortear_offsets(maximo, semilla=4))


def todas_las_distorsiones(fuerte=False):
    """
    Todas juntas. Valores normales:
        anchos de banda ±15 %      (Bonetti 2025)
        ganancia 5 %               (Galetto 2023)
        skew hasta 0.2 puntos finos, 0.7 ps
        offset hasta 1 LSB         (Bonetti 2025)
    Con fuerte=True, todo exagerado: ±25 %, 10 %, 0.9 puntos finos y 2 LSB.
    """
    if fuerte:
        return {**anchos_de_banda(0.25), **ganancias(0.10), **skews(0.9), **offsets(2 * LSB)}
    return {**anchos_de_banda(0.15), **ganancias(0.05), **skews(0.2), **offsets(LSB)}


def defectos_del_lo():
    """
    Los defectos del LO de mixer() en fidac.py:
        fase 0.3 rad               (Bonetti 2025 la sortea entre 0 y 2π)
        amplitud 5 %
        armónico 0.01              (término cúbico; solo da unos -34 dB de error)
        fuga 0.1                   (20 dB de aislación LO-RF, Bonetti 2025)
    La fuga entra como continua_mezclador: (x + c)·LO deja c·LO, un tono de
    18 GHz que sale aunque la entrada sea cero.
    """
    return dict(fase_lo=0.3, amplitud_lo=0.05, armonico_lo=0.01, continua_mezclador=0.1)


# ---------------------------------------------------------------------------
# Pasar una señal por el FI-DAC
# ---------------------------------------------------------------------------
def pasar_por_fidac(x, efectos=None, orden=ORDEN, orden_diplexor=2, grilla_fina=False):
    """
    Pasa x por fidac.py con esos efectos y devuelve la salida a 72 GS/s (o en
    la grilla fina de 288 GS/s, si grilla_fina=True).
    """
    efectos = dict(efectos or {})
    B_baja = efectos.pop("B_sub_baja", [B] * N_SUB)
    B_alta = efectos.pop("B_sub_alta", [B] * N_SUB)
    y = fidac(x, B_baja, B_alta, orden, orden_diplexor=orden_diplexor, **efectos)
    return y if grilla_fina else submuestrear(y)


# ---------------------------------------------------------------------------
# Método 1: respuesta al impulso
# ---------------------------------------------------------------------------
def respuesta_al_impulso(m, efectos=None, orden=ORDEN, orden_diplexor=2):
    """
    Pone un 1 en x[m] y devuelve la salida a 72 GS/s desde el arranque del
    turno de esa muestra. Una muestra impar (banda alta) se convierte en el
    mismo turno que la par anterior, así que se cuenta desde m - 1.
    """
    x = np.zeros(LARGO)
    x[m] = 1
    r = pasar_por_fidac(x, efectos, orden, orden_diplexor)
    arranque = m - m % 2
    return r[arranque:]


def energia_afuera_db(resp):
    """
    energia_afuera_db[L] = energía de resp[L:] respecto de la energía total, en
    dB. Es lo que queda afuera si el FIR tiene L taps.
    """
    energia_cola = np.cumsum(resp[::-1] ** 2)[::-1]
    return 10 * np.log10(np.maximum(energia_cola / energia_cola[0], 1e-30))


def taps_por_impulso(resp, criterio):
    """Primer L para el que lo que queda afuera es menor que el criterio [dB]."""
    return int(np.argmax(energia_afuera_db(resp) < criterio))


def taps_peor_posicion(criterio, efectos=None, orden=ORDEN, orden_diplexor=2):
    """Método 1 en las 16 posiciones. Devuelve el L de la peor y la lista de las 16."""
    lista = [taps_por_impulso(respuesta_al_impulso(m, efectos, orden, orden_diplexor), criterio)
             for m in range(N_POS)]
    return max(lista), lista


# ---------------------------------------------------------------------------
# Método 2: ajustar un FIR con una señal al azar
# ---------------------------------------------------------------------------
def senal_al_azar():
    """Señal de prueba: uniforme entre -0.5 y 0.5, como sim_fidac.py."""
    return np.random.default_rng(21).uniform(-0.5, 0.5, N_AZAR)


def error_fir_db(x, r, L, n_kernels=N_POS, constante=True):
    """
    Ajusta por mínimos cuadrados un FIR que copia r a partir de x:

        r[n] ≈ h[p,0]·x[n+1] + h[p,1]·x[n] + ... + h[p,L-1]·x[n-L+2] + c[p]

    con p = n mod n_kernels (n_kernels listas de coeficientes que se turnan) y
    una constante c[p] por kernel, para el offset (constante=False la saca). Arranca en
    x[n+1] por lo mismo que el método 1: la impar sale en el turno de la par.

    Devuelve el error que queda en la peor de las 16 posiciones, en dB
    respecto de la potencia de r en esa posición.
    """
    n = np.arange(L + 2, len(x) - 2)        # salidas que tienen todas sus entradas
    peor = -np.inf
    for p in range(n_kernels):
        q = n[n % n_kernels == p]
        columnas = [x[q + 1 - k] for k in range(L)] + ([np.ones(len(q))] if constante else [])
        X = np.stack(columnas, axis=1)
        h, *_ = np.linalg.lstsq(X, r[q], rcond=None)
        error = r[q] - X @ h
        # El error se mira en cada una de las 16 posiciones que cubre este kernel
        for posicion in range(N_POS):
            sel = q % N_POS == posicion
            if sel.any():
                e = 10 * np.log10(np.mean(error[sel] ** 2) / np.mean(r[q][sel] ** 2))
                peor = max(peor, e)
    return peor


def curva_de_error(x, r, n_kernels=N_POS):
    """Error del FIR para L = 1, 2, ..., L_MAX."""
    return np.array([error_fir_db(x, r, L, n_kernels) for L in range(1, L_MAX + 1)])


def primer_L_bajo(curva, criterio):
    """Primer L con error menor que el criterio (None si no llega)."""
    debajo = np.where(curva < criterio)[0]
    return int(debajo[0]) + 1 if len(debajo) else None


def L_hasta_el_piso(curva):
    """Con ruido, el error no baja de un piso: primer L a menos de 3 dB de ese piso."""
    piso = curva[-1]
    return int(np.argmax(curva < piso + 3)) + 1, piso


def lineas_de_criterio(ax, cuales=("ENOB 7", "8 bits", "12 bits"), x_texto=0):
    """
    Dibuja las líneas de los criterios de corte, con su rótulo a la izquierda
    (x_texto). El de 8 bits va abajo de su línea para no pisar al de ENOB 7.
    """
    estilos = {"ENOB 7": "--", "8 bits": "-.", "12 bits": ":"}
    for nombre in cuales:
        valor = CRITERIOS[nombre]
        ax.axhline(valor, color="black", linewidth=0.8, linestyle=estilos[nombre])
        abajo = nombre == "8 bits"
        ax.text(x_texto, valor - 1.5 if abajo else valor + 1.5, f"{nombre}: {valor:.1f} dB",
                ha="left", va="top" if abajo else "bottom", fontsize="small")


# ---------------------------------------------------------------------------
# Pruebas
# ---------------------------------------------------------------------------
def prueba_1_respuesta_al_impulso():
    print("\n=== 1. La respuesta al impulso: un 1 en x[0] y en x[1] ===")
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)

    for ax, m, color, banda in ((ejes[0], 0, AZUL, "baja"), (ejes[1], 1, NARANJA, "alta")):
        resp = respuesta_al_impulso(m)
        L = taps_por_impulso(resp, CRITERIOS["ENOB 7"])
        pico = np.max(np.abs(resp))
        print(f"  x[{m}] (banda {banda}): el pico sale en la muestra {np.argmax(np.abs(resp))} "
              f"y con {L} taps lo que queda afuera ya está bajo ENOB 7")

        # La misma salida en la grilla fina, para ver la forma "analógica"
        x = np.zeros(LARGO)
        x[m] = 1
        fino = pasar_por_fidac(x, grilla_fina=True)
        t_fino = np.arange(len(fino)) / OS - (m - m % 2)
        visible = (t_fino >= -0.5) & (t_fino <= 15.5)

        ax.axvspan(-0.5, L - 0.5, color=color, alpha=0.12)
        ax.plot(t_fino[visible], fino[visible] / pico, color="0.6", linewidth=1, label="grilla fina (288 GS/s)")
        ax.stem(np.arange(16), resp[:16] / pico, linefmt=color, markerfmt="o", basefmt=" ",
                label="a 72 GS/s (los taps)")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.text(-0.3, 1.08, f"{L} taps", ha="left", color=color)
        ax.set_title(f"Un 1 en x[{m}] (banda {banda})")
        ax.set_xlabel("muestra a 72 GS/s, desde el arranque del turno")
        ax.set_ylim(-1.1, 1.25)
        ax.grid(True, alpha=0.3)
    ejes[0].set_ylabel("salida / pico")
    ejes[1].legend(loc="lower right", fontsize="small")
    fig.tight_layout()
    return fig


def prueba_2_donde_cortar():
    print("\n=== 2. Dónde cortar: lo que queda afuera según L ===")
    fig, ax = plt.subplots(figsize=(12, 4.6))
    L_eje = np.arange(0, 21)
    L_por_criterio = {}
    for m, color, banda in ((0, AZUL, "baja"), (1, NARANJA, "alta")):
        resp = respuesta_al_impulso(m)
        afuera = energia_afuera_db(resp)
        ax.plot(L_eje, afuera[:21], "o-", color=color, markersize=4, label=f"un 1 en x[{m}] (banda {banda})")
        L_por_criterio[m] = {nombre: taps_por_impulso(resp, c) for nombre, c in CRITERIOS.items()}
        print(f"  x[{m}]: " + ", ".join(f"{nombre} -> {L} taps" for nombre, L in L_por_criterio[m].items()))

    # Cuanto más exigente el criterio, más taps
    for m in (0, 1):
        Ls = list(L_por_criterio[m].values())
        assert Ls == sorted(Ls)
    print("  cuanto más bajo el criterio, más taps: OK")

    lineas_de_criterio(ax, x_texto=-0.3)
    ax.set_xlim(-0.5, 20.5)
    ax.set_ylim(-110, 5)
    ax.set_xticks(range(0, 21, 2))
    ax.set_xlabel("L: taps del FIR (dónde se corta)")
    ax.set_ylabel("energía que queda afuera [dB]")
    ax.set_title("Se corta en el primer L donde lo que queda afuera es menor que el ruido del DAC")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def prueba_3_las_16_posiciones():
    print("\n=== 3. Las 16 posiciones: manda la peor ===")
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ancho = 0.27
    for i, (nombre, color) in enumerate(zip(CRITERIOS, ("#9cc3ef", AZUL, "#0c447c"))):
        peor, lista = taps_peor_posicion(CRITERIOS[nombre])
        ax.bar(np.arange(N_POS) + (i - 1) * ancho, lista, width=ancho, color=color, label=f"{nombre}: peor {peor}")
        print(f"  {nombre:8s}: {lista}  -> peor {peor}")
    ax.set_xticks(range(N_POS))
    ax.set_xticklabels([f"x[{m}]" for m in range(N_POS)])
    ax.set_xlabel("dónde está el 1 (pares: banda baja, impares: banda alta)")
    ax.set_ylabel("taps")
    ax.set_title("Cada posición pasa por otro sub-DAC: se mide en las 16 y manda la peor")
    ax.legend(loc="upper left", ncol=3)
    ax.set_ylim(0, 17)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def prueba_4_metodo_2():
    print("\n=== 4. Método 2: ajustar un FIR con una señal al azar ===")
    x = senal_al_azar()
    r = pasar_por_fidac(x)
    curva = curva_de_error(x, r)

    # Método 1, peor de las 16 posiciones, para cada L
    afuera = np.array([energia_afuera_db(respuesta_al_impulso(m))[:L_MAX + 1] for m in range(N_POS)])
    peor_impulso = afuera.max(axis=0)

    for nombre, c in CRITERIOS.items():
        L1 = taps_peor_posicion(c)[0]
        L2 = primer_L_bajo(curva, c)
        print(f"  {nombre:8s}: método 1 (impulso) {L1} taps, método 2 (señal al azar) {L2} taps")
        assert abs(L1 - L2) <= 2
    print("  los dos métodos dan lo mismo (±2 taps): OK")

    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.plot(range(0, L_MAX + 1), peor_impulso, "o-", color=AZUL, markersize=4,
            label="método 1: impulso (peor posición)")
    ax.plot(range(1, L_MAX + 1), curva, "s--", color=NARANJA, markersize=4, markerfacecolor="white",
            label="método 2: FIR ajustado (peor posición)")
    lineas_de_criterio(ax, x_texto=-0.3)
    ax.set_xlim(-0.5, L_MAX + 0.5)
    ax.set_ylim(-110, 5)
    ax.set_xlabel("L: taps de cada kernel")
    ax.set_ylabel("lo que el FIR no copia [dB]")
    ax.set_title("Las dos formas de medir dan la misma curva")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def prueba_5_distorsiones():
    print("\n=== 5. Distorsiones de a una (método 2, 16 kernels) ===")
    x = senal_al_azar()
    escalones = [("ninguna", {}),
                 ("+ anchos de banda ±15 %", anchos_de_banda(0.15)),
                 ("+ ganancia 5 %", ganancias(0.05)),
                 ("+ skew 0.2 puntos finos", skews(0.2)),
                 ("+ offset 1 LSB", offsets(LSB))]
    efectos = {}
    curvas = {}
    for nombre, extra in escalones:
        efectos = {**efectos, **extra}                   # se van sumando
        curvas[nombre] = curva_de_error(x, pasar_por_fidac(x, efectos))
    curvas["todas, más fuertes"] = curva_de_error(x, pasar_por_fidac(x, todas_las_distorsiones(fuerte=True)))

    for nombre, curva in curvas.items():
        print(f"  {nombre:34s} ENOB 7: {primer_L_bajo(curva, CRITERIOS['ENOB 7'])} taps, "
              f"8 bits: {primer_L_bajo(curva, CRITERIOS['8 bits'])} taps")
    sin = primer_L_bajo(curvas["ninguna"], CRITERIOS["8 bits"])
    con = primer_L_bajo(curvas["todas, más fuertes"], CRITERIOS["8 bits"])
    assert con - sin <= 3          # aun exageradas, suman pocos taps (3 con 8 bits)
    print(f"  sumar todas las distorsiones (aun exageradas) agrega {con - sin} taps: OK")

    fig, ax = plt.subplots(figsize=(12, 4.8))
    tonos = plt.cm.Blues(np.linspace(0.35, 0.95, len(curvas) - 1))
    for (nombre, curva), color in zip(curvas.items(), list(tonos) + [NARANJA]):
        ax.plot(range(1, L_MAX + 1), curva, "o-", color=color, markersize=3, label=nombre)
    lineas_de_criterio(ax, ("ENOB 7", "8 bits"), x_texto=0.7)
    ax.set_xlim(0.5, L_MAX + 0.5)
    ax.set_ylim(-110, 5)
    ax.set_xlabel("L: taps de cada kernel")
    ax.set_ylabel("lo que el FIR no copia [dB]")
    ax.set_title("Sumar distorsiones casi no alarga el FIR")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.82), fontsize="small",
              title="distorsiones (se van sumando)", title_fontsize="small")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def prueba_6_kernels():
    print("\n=== 6. Las distorsiones van a los kernels, no a los taps (L = 15) ===")
    x = senal_al_azar()
    L = 15
    casos = {"sin distorsiones": {}, "con todas las distorsiones": todas_las_distorsiones(),
             "con todas, más fuertes": todas_las_distorsiones(fuerte=True)}
    cantidades = (1, 2, 4, 8, 16)
    errores = {}
    for nombre, efectos in casos.items():
        r = pasar_por_fidac(x, efectos)
        errores[nombre] = [error_fir_db(x, r, L, k) for k in cantidades]
        print(f"  {nombre:28s} " + ", ".join(f"{k} kernel{'s' if k > 1 else ''}: {e:6.1f} dB" for k, e in zip(cantidades, errores[nombre])))

    un_kernel_largo = error_fir_db(x, pasar_por_fidac(x), 40, 1)
    print(f"  un solo kernel, sin distorsiones y con 40 taps: {un_kernel_largo:.1f} dB")

    c8 = CRITERIOS["8 bits"]
    assert errores["sin distorsiones"][2] < c8                     # 4 kernels alcanzan
    assert errores["con todas las distorsiones"][2] > c8           # con distorsiones, 4 no
    assert all(e[-1] < c8 for e in errores.values())               # 16 kernels alcanzan siempre
    assert un_kernel_largo > -10                                   # un kernel no copia
    print("  sin distorsiones alcanzan 4 kernels, con distorsiones hacen falta 16, uno solo no copia: OK")

    fig, ax = plt.subplots(figsize=(12, 4.4))
    for (nombre, e), color in zip(errores.items(), (GRIS, AZUL, NARANJA)):
        ax.plot(range(len(cantidades)), e, "o-", color=color, markersize=6, linewidth=1.8, label=nombre)
    lineas_de_criterio(ax, ("8 bits",), x_texto=-0.15)
    ax.set_xticks(range(len(cantidades)))
    ax.set_xticklabels([str(k) for k in cantidades])
    ax.set_xlim(-0.2, len(cantidades) - 0.8)
    ax.set_ylim(-110, 8)
    ax.set_xlabel(f"kernels: listas de coeficientes que se turnan (cada una con L = {L} taps)")
    ax.set_ylabel("lo que el FIR no copia [dB]")
    ax.set_title("Las distorsiones se representan con más kernels, no con más taps")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def prueba_7_ruido_y_cuantizacion():
    print("\n=== 7. Ruido y cuantización: ponen el piso ===")
    x = senal_al_azar()
    efectos = todas_las_distorsiones()
    sigma = np.std(x) * 10 ** (-SNR_RUIDO_DB / 20)
    sin_ruido = curva_de_error(x, pasar_por_fidac(x, efectos))
    con_ruido = curva_de_error(x, pasar_por_fidac(x, {**efectos, "sigma_ruido": sigma, "semilla_ruido": 7, "bits": 8}))

    L_ruido, piso = L_hasta_el_piso(con_ruido)
    L_sin = primer_L_bajo(sin_ruido, piso)
    print(f"  con ruido de {SNR_RUIDO_DB} dB y 8 bits, el error no baja de {piso:.1f} dB "
          f"(ENOB {(-piso - 1.76) / 6.02:.1f})")
    print(f"  la curva deja de bajar en L = {L_ruido}; sin ruido, cruzar ese mismo nivel pide {L_sin} taps")
    assert con_ruido.min() > piso - 1                  # nada baja del piso
    assert L_ruido <= L_sin + 1                        # el ruido no agrega taps
    print("  el ruido no alarga: pone el piso: OK")

    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.plot(range(1, L_MAX + 1), sin_ruido, "o-", color=AZUL, markersize=4, label="todas las distorsiones, sin ruido")
    ax.plot(range(1, L_MAX + 1), con_ruido, "o-", color=NARANJA, markersize=4,
            label=f"+ ruido ({SNR_RUIDO_DB} dB) y cuantización (8 bits)")
    ax.axhline(piso, color=NARANJA, linewidth=0.8, linestyle=":")
    ax.annotate(f"piso: {piso:.1f} dB, L = {L_ruido}", xy=(L_ruido, con_ruido[L_ruido - 1]),
                xytext=(L_ruido + 3, piso + 14), color=NARANJA,
                arrowprops=dict(arrowstyle="-", color=NARANJA))
    lineas_de_criterio(ax, ("ENOB 7", "8 bits"), x_texto=0.7)
    ax.set_xlim(0.5, L_MAX + 0.5)
    ax.set_ylim(-110, 5)
    ax.set_xlabel("L: taps de cada kernel")
    ax.set_ylabel("lo que el FIR no copia [dB]")
    ax.set_title("El ruido no se puede copiar: pone un piso, y ahí se corta")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def prueba_8_que_mueve_L():
    print("\n=== 8. Qué mueve L de verdad: el criterio y el orden de los filtros ===")
    bits = np.arange(4, 15)
    modelos = {"filtros de orden 2 (como el MATLAB)": dict(orden=2, orden_diplexor=2),
               "sub-DACs y diplexor de orden 4": dict(orden=4, orden_diplexor=4)}
    resultados = {}
    for nombre, kw in modelos.items():
        resultados[nombre] = [taps_peor_posicion(criterio_db(b), **kw)[0] for b in bits]
        print(f"  {nombre:36s} " + ", ".join(f"{b}b: {L}" for b, L in zip(bits, resultados[nombre])))

    orden_2, orden_4 = resultados.values()
    assert list(orden_2) == sorted(orden_2) and list(orden_4) == sorted(orden_4)   # más bits, más taps
    assert all(a <= b for a, b in zip(orden_2, orden_4))                           # más orden, más taps
    print("  más bits o filtros más abruptos, más taps: OK")

    fig, ax = plt.subplots(figsize=(12, 4.4))
    for (nombre, Ls), color in zip(resultados.items(), (AZUL, NARANJA)):
        ax.plot(bits, Ls, "o-", color=color, markersize=5, linewidth=1.8, label=nombre)
    ax.set_ylim(0, 27)
    for b, nombre in ((7, "ENOB 7"), (8, "8 bits"), (12, "12 bits")):
        ax.axvline(b, color="black", linewidth=0.6, linestyle=":")
        ax.text(b + 0.08, 25.5, nombre, fontsize="small")
    ax.set_xlabel("bits del criterio")
    ax.set_ylabel("taps (peor de las 16 posiciones)")
    ax.set_title("Más bits o filtros más abruptos: más taps")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def prueba_9_defectos_del_lo():
    print("\n=== 9. Defectos del LO: cuántos taps suman (método 2, 16 kernels) ===")
    x = senal_al_azar()
    base = todas_las_distorsiones()
    lo = defectos_del_lo()
    casos = [("todas las distorsiones", {}),
             (f"+ fase del LO {lo['fase_lo']} rad", {"fase_lo": lo["fase_lo"]}),
             ("+ fase del LO π/2", {"fase_lo": np.pi / 2}),
             (f"+ amplitud del LO {lo['amplitud_lo']:.0%}", {"amplitud_lo": lo["amplitud_lo"]}),
             (f"+ armónico del LO {lo['armonico_lo']}", {"armonico_lo": lo["armonico_lo"]}),
             (f"+ fuga del LO {lo['continua_mezclador']} (20 dB)", {"continua_mezclador": lo["continua_mezclador"]}),
             ("+ los cuatro juntos", lo)]
    curvas = {nombre: curva_de_error(x, pasar_por_fidac(x, {**base, **extra})) for nombre, extra in casos}

    # Cada defecto se suma solo a todas las distorsiones (no se van acumulando)
    L_base = {k: primer_L_bajo(curvas["todas las distorsiones"], c) for k, c in CRITERIOS.items()}
    print(f"  {'':36s}" + "".join(f"{k:>9s}" for k in CRITERIOS))
    for nombre, curva in curvas.items():
        Ls = {k: primer_L_bajo(curva, c) for k, c in CRITERIOS.items()}
        print(f"  {nombre:36s}" + "".join(f"{L:>9d}" for L in Ls.values()))
        # ±1 tap es lo que se mueve el cruce del umbral (pasa para los dos lados)
        assert all(Ls[k] - L_base[k] <= 1 for k in CRITERIOS)
    print("  ningún defecto del LO suma más de 1 tap: OK")

    # La fuga es un tono de 18 GHz que sale aunque x sea cero. Los taps no la
    # pueden copiar (multiplican a x): la copia la constante de cada kernel,
    # igual que al offset. Sin offset, para ver solo la fuga.
    sin_offset = {k: v for k, v in base.items() if not k.startswith("offset")}
    L = 15
    fuga = {}
    print(f"  fuga del LO con L = {L}, sin offset:")
    for c in (0.01, lo["continua_mezclador"]):
        r = pasar_por_fidac(x, {**sin_offset, "continua_mezclador": c})
        fuga[c] = (error_fir_db(x, r, L), error_fir_db(x, r, L, constante=False))
        print(f"    fuga {c:4}: con la constante {fuga[c][0]:6.1f} dB, sin la constante {fuga[c][1]:6.1f} dB")
    assert all(con < CRITERIOS["12 bits"] for con, _ in fuga.values())      # con la constante se copia entera
    assert all(sin > -35 for _, sin in fuga.values())                        # sin la constante, se traba
    print("  la fuga la copia la constante por kernel, no los taps: OK")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=(2, 1)))
    tonos = plt.cm.Blues(np.linspace(0.35, 0.95, len(curvas) - 2))
    for (nombre, curva), color in zip(curvas.items(), [GRIS] + list(tonos) + [NARANJA]):
        ax1.plot(range(1, L_MAX + 1), curva, "o-", color=color, markersize=3, label=nombre)
    lineas_de_criterio(ax1, x_texto=0.7)
    ax1.set_xlim(0.5, L_MAX + 0.5)
    ax1.set_ylim(-110, 5)
    ax1.set_xlabel("L: taps de cada kernel")
    ax1.set_ylabel("lo que el FIR no copia [dB]")
    ax1.set_title("Los defectos del LO no alargan el FIR: las curvas se pisan")
    ax1.legend(loc="upper right", fontsize="small")
    ax1.grid(True, alpha=0.3)

    niveles = list(fuga)
    pos = np.arange(len(niveles))
    ancho = 0.35
    ax2.bar(pos - ancho / 2, [fuga[c][1] for c in niveles], ancho, color=NARANJA, label="sin la constante")
    ax2.bar(pos + ancho / 2, [fuga[c][0] for c in niveles], ancho, color=AZUL, label="con la constante")
    for i, c in enumerate(niveles):
        ax2.text(i - ancho / 2, fuga[c][1] - 2, f"{fuga[c][1]:.0f}", ha="center", va="top", fontsize="small")
        ax2.text(i + ancho / 2, fuga[c][0] - 2, f"{fuga[c][0]:.0f}", ha="center", va="top", fontsize="small")
    ax2.set_xticks(pos)
    ax2.set_xticklabels([f"fuga {c}\n({-20 * np.log10(c):.0f} dB)" for c in niveles])
    ax2.set_ylim(-140, 5)
    ax2.axhline(0, color="black", linewidth=0.6)
    ax2.set_ylabel("lo que el FIR no copia [dB]")
    ax2.set_title(f"La fuga la copia la constante (L = {L})")
    ax2.legend(loc="lower center", ncol=2, fontsize="small")
    ax2.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def resumen():
    """Tabla final: L con cada criterio, sin y con distorsiones (método 2)."""
    print("\n=== Resumen: taps por kernel (16 kernels, método 2) ===")
    x = senal_al_azar()
    curvas = {"sin distorsiones": curva_de_error(x, pasar_por_fidac(x)),
              "con todas las distorsiones": curva_de_error(x, pasar_por_fidac(x, todas_las_distorsiones()))}
    print(f"  {'':28s}" + "".join(f"{nombre:>10s}" for nombre in CRITERIOS))
    for nombre, curva in curvas.items():
        print(f"  {nombre:28s}" + "".join(f"{primer_L_bajo(curva, c):>10d}" for c in CRITERIOS.values()))


if __name__ == "__main__":
    figuras = {
        "fidac_taps_1_impulso": prueba_1_respuesta_al_impulso(),
        "fidac_taps_2_donde_cortar": prueba_2_donde_cortar(),
        "fidac_taps_3_posiciones": prueba_3_las_16_posiciones(),
        "fidac_taps_4_metodo_2": prueba_4_metodo_2(),
        "fidac_taps_5_distorsiones": prueba_5_distorsiones(),
        "fidac_taps_6_kernels": prueba_6_kernels(),
        "fidac_taps_7_ruido": prueba_7_ruido_y_cuantizacion(),
        "fidac_taps_8_que_mueve": prueba_8_que_mueve_L(),
        "fidac_taps_9_lo": prueba_9_defectos_del_lo(),
    }
    resumen()

    if "--guardar" in sys.argv:
        carpeta = Path(__file__).resolve().parents[3] / "docs" / "img" / "analog_channel"
        carpeta.mkdir(parents=True, exist_ok=True)
        for nombre, fig in figuras.items():
            fig.savefig(carpeta / f"{nombre}.png", dpi=150)
        print(f"\nGráficos guardados en {carpeta}")

    plt.show()
