"""
sim_retardo_bandas_taps.py

Cuántos taps L por kernel necesita el FIR de 16 kernels que copia al FI-DAC
cuando las dos bandas tienen un retardo entre sí (retardo_bandas de fidac.py),
mirando el peor caso entre muchos sorteos de desajuste y no una sola
realización.

L se cuenta como en sim_fidac_taps.py (método 1): un impulso en cada una de
las 16 posiciones, manda la peor, contado desde el arranque del turno. Las
funciones son las de ese archivo. Por cada realización se miden una sola vez
las 16 respuestas al impulso y de ahí sale L para cada criterio.

Cada realización sortea los desajustes con semillas distintas para cada banda
y cada efecto, con los valores normales de todas_las_distorsiones(): anchos de
banda ±15 %, ganancia 5 % y skew 0.2 puntos finos.

El offset no se incluye: con offset la salida a un impulso no vuelve a cero, y
el método 1 no sirve (la cola nunca baja del criterio). Tampoco cambia L: el
offset se copia con una constante por kernel, sin taps de más.

Barridos (para cada orden de los filtros)
    a) retardo_bandas de -8 a +8 puntos finos (positivo retrasa la banda alta,
       negativo la baja), con ±15 % de ancho de banda.
    b) desajuste de ancho de banda de 5 a 30 %, sin retardo.
    c) retardo_bandas de -8 a +8 puntos finos, con ±30 % de ancho de banda: el
       peor caso conjunto. Usa las mismas semillas que a), así que se compara
       punto a punto.

Para cada punto: mediana, percentil 95 y máximo de L entre las semillas. Al
final, el resumen del peor caso conjunto: el máximo de L entre los tres
barridos, y en qué punto aparece.

Uso
    python sim_retardo_bandas_taps.py            tabla y gráficos
    python sim_retardo_bandas_taps.py --guardar  además guarda los gráficos en docs/img/analog_channel
"""
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import matplotlib.pyplot as plt
from fidac import sortear_anchos_de_banda, sortear_ganancias, sortear_skews  # type: ignore
from sim_fidac_taps import B, N_POS, CRITERIOS, AZUL, NARANJA  # type: ignore
from sim_fidac_taps import respuesta_al_impulso, taps_por_impulso  # type: ignore


# ---------------------------------------------------------------------------
# Parámetros
# ---------------------------------------------------------------------------
N_SEMILLAS = 50                        # realizaciones de desajuste por punto
ORDENES = [(2, 2), (4, 4)]             # (orden de los sub-DACs, orden del diplexor)
RETARDOS = list(range(-8, 9, 2))       # barrido a): puntos finos (1 punto fino = 3.47 ps)
DESAJUSTES = [0.05, 0.10, 0.15, 0.20, 0.30]   # barrido b): ancho de banda ±desajuste

# Valores normales de los desajustes, como todas_las_distorsiones() de sim_fidac_taps.py
DESAJUSTE_BW = 0.15
DESAJUSTE_BW_PEOR = 0.30               # el más grande del barrido b), para el barrido c)
GANANCIA = 0.05
SKEW = 0.2


# ---------------------------------------------------------------------------
# Una realización
# ---------------------------------------------------------------------------
def efectos_de_la_semilla(s, desajuste_bw, retardo):
    """
    Sortea los desajustes de la realización s. Son 6 semillas distintas
    (3 efectos x 2 bandas), y cambian con s. El mismo s da el mismo sorteo en
    todos los puntos de un barrido.
    """
    k = 6 * s
    return dict(B_sub_baja=sortear_anchos_de_banda(B, desajuste_bw, k),
                B_sub_alta=sortear_anchos_de_banda(B, desajuste_bw, k + 1),
                ganancia_baja=sortear_ganancias(GANANCIA, k + 2),
                ganancia_alta=sortear_ganancias(GANANCIA, k + 3),
                skew_baja=sortear_skews(SKEW, k + 4),
                skew_alta=sortear_skews(SKEW, k + 5),
                retardo_bandas=retardo)


def taps_de_una_realizacion(efectos, orden, orden_diplexor):
    """
    L para cada criterio de CRITERIOS: el de la peor de las 16 posiciones. Las
    16 respuestas al impulso se miden una vez y se reusan para todos los criterios.
    """
    respuestas = [respuesta_al_impulso(m, efectos, orden, orden_diplexor) for m in range(N_POS)]
    L = []
    for nombre, criterio in CRITERIOS.items():
        taps = [taps_por_impulso(r, criterio) for r in respuestas]
        # taps_por_impulso devuelve 0 si la cola nunca baja del criterio
        if min(taps) == 0:
            raise ValueError(f"La cola de la respuesta nunca baja del criterio {nombre}")
        L.append(max(taps))
    return L


# ---------------------------------------------------------------------------
# Barridos
# ---------------------------------------------------------------------------
def barrer(valores, efectos_de, orden, orden_diplexor):
    """
    Mide L en cada valor del barrido y en cada semilla.

    Entradas
        valores : valores del parámetro que se barre
        efectos_de : función (s, valor) -> efectos de fidac() de esa realización
        orden, orden_diplexor : orden de los filtros
    Salida
        L : array [valor, semilla, criterio]
    """
    L = np.zeros((len(valores), N_SEMILLAS, len(CRITERIOS)), dtype=int)
    for i, valor in enumerate(valores):
        for s in range(N_SEMILLAS):
            L[i, s] = taps_de_una_realizacion(efectos_de(s, valor), orden, orden_diplexor)
    return L


def barrido_retardo():
    """a) L contra el retardo entre bandas, con ±15 % de ancho de banda."""
    return {orden: barrer(RETARDOS, lambda s, r: efectos_de_la_semilla(s, DESAJUSTE_BW, r), *orden)
            for orden in ORDENES}


def barrido_desajuste():
    """b) L contra el desajuste de ancho de banda, sin retardo."""
    return {orden: barrer(DESAJUSTES, lambda s, d: efectos_de_la_semilla(s, d, 0), *orden)
            for orden in ORDENES}


def barrido_retardo_peor():
    """c) L contra el retardo entre bandas, con ±30 % de ancho de banda (peor caso conjunto)."""
    return {orden: barrer(RETARDOS, lambda s, r: efectos_de_la_semilla(s, DESAJUSTE_BW_PEOR, r), *orden)
            for orden in ORDENES}


def estadisticas(L):
    """Mediana, percentil 95 y máximo entre semillas: tres arrays [valor, criterio]."""
    return np.median(L, axis=1), np.percentile(L, 95, axis=1, method="higher"), L.max(axis=1)


# ---------------------------------------------------------------------------
# Salida
# ---------------------------------------------------------------------------
def imprimir_tabla(titulo, nombre_valor, valores, resultados, formato):
    """Tabla de L: para cada orden, cada valor y cada criterio, mediana / p95 / máx."""
    print(f"\n=== {titulo} ({N_SEMILLAS} semillas) ===")
    for (orden, orden_diplexor), L in resultados.items():
        mediana, p95, maximo = estadisticas(L)
        print(f"\n  sub-DACs de orden {orden}, diplexor de orden {orden_diplexor}   (L = mediana / p95 / máx)")
        print(f"  {nombre_valor:>14s}" + "".join(f"{nombre:>16s}" for nombre in CRITERIOS))
        for i, valor in enumerate(valores):
            fila = "".join(f"{f'{mediana[i, j]:.0f} / {p95[i, j]:.0f} / {maximo[i, j]:.0f}':>16s}"
                           for j in range(len(CRITERIOS)))
            print(f"  {formato(valor):>14s}{fila}")


def resumen_peor_caso(barridos):
    """
    Para cada orden y cada criterio: el máximo de L entre todos los barridos y
    en qué punto aparece.

    Entradas
        barridos : lista de (nombre, puntos, resultados), con puntos = lista de
            (retardo, desajuste de ancho de banda) en el orden de los valores
    """
    print("\n=== Peor caso conjunto: el máximo de L entre los tres barridos ===")
    for orden in ORDENES:
        print(f"\n  sub-DACs de orden {orden[0]}, diplexor de orden {orden[1]}")
        for j, criterio in enumerate(CRITERIOS):
            # (L, barrido, retardo, desajuste) de cada punto, con el máximo entre semillas
            candidatos = [(resultados[orden].max(axis=1)[i, j], nombre, retardo, desajuste)
                          for nombre, puntos, resultados in barridos
                          for i, (retardo, desajuste) in enumerate(puntos)]
            peor = max(c[0] for c in candidatos)
            empates = [c for c in candidatos if c[0] == peor]
            _, nombre, retardo, desajuste = empates[0]
            mas = f" (y {len(empates) - 1} puntos más con el mismo L)" if len(empates) > 1 else ""
            print(f"    {criterio:>8s}: L = {peor}, en el barrido {nombre}: "
                  f"retardo {retardo:+d} pf, ±{100 * desajuste:.0f} %{mas}")


def graficar(titulo, xlabel, valores, resultados, referencia=None):
    """
    Un gráfico por criterio: la mediana como línea y el máximo como marcas, una
    curva por orden. Si se pasa referencia (otros resultados), se dibujan sus
    medianas en línea punteada.
    """
    fig, ejes = plt.subplots(1, len(CRITERIOS), figsize=(14, 4.4), sharey=True)
    for (orden, orden_diplexor), color in zip(resultados, (AZUL, NARANJA)):
        mediana, _, maximo = estadisticas(resultados[(orden, orden_diplexor)])
        for j, ax in enumerate(ejes):
            ax.plot(valores, mediana[:, j], "-", color=color, label=f"orden {orden}/{orden_diplexor}: mediana")
            ax.plot(valores, maximo[:, j], "^", color=color, markerfacecolor="none",
                    label=f"orden {orden}/{orden_diplexor}: máximo")
            if referencia is not None:
                mediana_ref = np.median(referencia[(orden, orden_diplexor)], axis=1)
                ax.plot(valores, mediana_ref[:, j], ":", color=color,
                        label=f"orden {orden}/{orden_diplexor}: mediana con ±15 %")
    for ax, (nombre, criterio) in zip(ejes, CRITERIOS.items()):
        ax.set_title(f"{nombre} ({criterio:.1f} dB)")
        ax.set_xlabel(xlabel)
        ax.grid(True, alpha=0.3)
    ejes[0].set_ylabel("L: taps de cada kernel (peor de las 16 posiciones)")
    ejes[0].legend(fontsize="small", loc="upper left")
    fig.suptitle(titulo)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    inicio = time.time()
    por_retardo = barrido_retardo()
    por_desajuste = barrido_desajuste()
    por_retardo_peor = barrido_retardo_peor()

    imprimir_tabla("a) L contra el retardo entre bandas, ancho de banda ±15 %", "retardo [pf]",
                   RETARDOS, por_retardo, lambda r: f"{r:+d}")
    imprimir_tabla("b) L contra el desajuste de ancho de banda, sin retardo", "desajuste BW",
                   DESAJUSTES, por_desajuste, lambda d: f"±{100 * d:.0f} %")
    imprimir_tabla("c) L contra el retardo entre bandas, ancho de banda ±30 %", "retardo [pf]",
                   RETARDOS, por_retardo_peor, lambda r: f"{r:+d}")
    resumen_peor_caso([("a", [(r, DESAJUSTE_BW) for r in RETARDOS], por_retardo),
                       ("b", [(0, d) for d in DESAJUSTES], por_desajuste),
                       ("c", [(r, DESAJUSTE_BW_PEOR) for r in RETARDOS], por_retardo_peor)])
    print(f"\nTiempo: {(time.time() - inicio) / 60:.1f} min")

    figuras = {
        "retardo_bandas_taps_1_retardo": graficar(
            "L contra el retardo entre bandas (ancho de banda ±15 %)",
            "retardo_bandas [puntos finos]; positivo retrasa la banda alta", RETARDOS, por_retardo),
        "retardo_bandas_taps_2_desajuste": graficar(
            "L contra el desajuste de ancho de banda (sin retardo)",
            "desajuste de ancho de banda ±", DESAJUSTES, por_desajuste),
        "retardo_bandas_taps_3_retardo_30": graficar(
            "L contra el retardo entre bandas (ancho de banda ±30 %; punteada: mediana con ±15 %)",
            "retardo_bandas [puntos finos]; positivo retrasa la banda alta", RETARDOS, por_retardo_peor,
            referencia=por_retardo),
    }

    if "--guardar" in sys.argv:
        carpeta = Path(__file__).resolve().parents[3] / "docs" / "img" / "analog_channel"
        carpeta.mkdir(parents=True, exist_ok=True)
        for nombre, fig in figuras.items():
            fig.savefig(carpeta / f"{nombre}.png", dpi=150)
        print(f"\nGráficos guardados en {carpeta}")

    plt.show()
