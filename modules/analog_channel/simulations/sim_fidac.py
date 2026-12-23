"""
sim_fidac.py

Pruebas del modelo del FI-DAC (fidac.py), en punto flotante.

1. Impulso en el TI-DAC: un 1 en la muestra m de la banda tiene que salir
   solo por el sub-DAC m % 8, en su turno y filtrado con su ancho de banda.
2. Impulso en el FI-DAC: un 1 en x[m] tiene que salir solo por el sub-DAC que
   lo convierte. Si se cambia el ancho de banda de los otros 15 sub-DACs, la
   salida no cambia; si se cambia el de ese, sí.
3. Efecto del ancho de banda: el pulso de un sub-DAC con B nominal y con ±15 %.
4. Enviado vs convertido: las muestras de una banda y la salida del TI-DAC,
   con los sub-DACs iguales y con desajuste.
5. Orden 2 vs orden 4: cómo cambia la salida y cuántos taps hacen falta con
   ±15 % de ancho de banda, midiendo la cadena completa a 72 GS/s.
6. Offset: con entrada nula, la salida es el patrón de los offsets, que se
   repite cada 8 turnos y en frecuencia cae en múltiplos de 4.5 GHz.
7. Las dos bandas en frecuencia: tres tonos en cada banda. Los de la baja salen
   donde entraron; los de la alta salen corridos 18 GHz por el mezclador. Se
   grafica el espectro antes del mezclador, después y a la salida.
8. Filtros FIR: los coeficientes tienen que ser los mismos de low_pass_filter.m
   y high_pass_filter.m. Después se achica la cantidad de taps de los filtros
   y se mira cuánto cambia la salida, para ver cuántos taps necesitan.
9. Defectos del LO: con todo en cero el mezclador multiplica justo por
   2·cos(18 GHz). La fase gira los tonos de la banda alta, la amplitud los
   escala, el término cúbico agrega copias en 54 ± f y la continua deja un
   tono solo en 18 GHz.

Uso:
    python sim_fidac.py
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from fidac import tidac, fidac, mixer, diplexor, submuestrear, sortear_anchos_de_banda, sortear_offsets  # type: ignore
from fidac import FS_FINO, N_BANDAS, OS, N_SUB, F_LO, F_BORDE, F_TOPE, ARRANQUE_ESCALON  # type: ignore
from fidac import fir_pasabajos, fir_pasaaltos, filtrar_fir, N_TAPS  # type: ignore

B = 18.75e9                       # ancho de banda nominal de los sub-DACs
DESAJUSTE = 0.15                  # ±15 %
ORDEN = 2                         # orden del Butterworth de los sub-DACs
UMBRAL_DB = -(6.02 * 7 + 1.76)    # -43.9 dB, ruido de cuantización con ENOB = 7
LSB = 1 / 2 ** 8                  # 8 bits, con la señal entre -0.5 y 0.5
TURNO = N_BANDAS * OS             # puntos finos que dura un turno

# Anchos de banda sorteados para los 8 sub-DACs, dentro de ±15 %
B_DESAJUSTE = sortear_anchos_de_banda(B, DESAJUSTE, semilla=2)


def eje_turnos(y):
    """Eje de tiempo en turnos para una señal de la grilla fina."""
    return np.arange(len(y)) / TURNO


def taps_necesarios(resp):
    """
    Cuenta cuántas muestras de la respuesta hacen falta para que la energía que
    queda afuera sea menor que el umbral.

    Entradas
        resp : respuesta al impulso a 72 GS/s
    Salida
        L : cantidad de taps
        cola_db : energía que queda afuera si se corta en cada L [dB]
    """
    energia_cola = np.cumsum(resp[::-1] ** 2)[::-1]     # energia_cola[L] = energía de resp[L:]
    cola_db = 10 * np.log10(np.maximum(energia_cola / energia_cola[0], 1e-30))
    L = int(np.argmax(cola_db < UMBRAL_DB))
    return L, cola_db


def respuesta_cadena(m, B_sub, orden):
    """
    Pasa un 1 por todo el FI-DAC en la muestra m y devuelve la salida a
    72 GS/s, desde el turno en que se convierte esa muestra.
    """
    x = np.zeros(64)
    x[m] = 1
    r = submuestrear(fidac(x, B_sub, B_sub, orden))

    # Las dos bandas convierten a la vez: la muestra impar (banda alta) arranca
    # en el mismo turno que la par anterior, así que se cuenta desde ahí.
    arranque = m - m % 2
    return r[arranque:]


def prueba_1_impulso_tidac():
    print("\n=== 1. Impulso en el TI-DAC: cada sub-DAC responde en su turno ===")
    plt.figure()

    for m in range(N_SUB):
        x_banda = np.zeros(16)
        x_banda[m] = 1
        y = tidac(x_banda, B_DESAJUSTE, ORDEN)

        # Lo que debería salir: un escalón en el turno m, filtrado con el B del sub-DAC m
        escalon = np.zeros(len(y))
        escalon[m * TURNO:(m + 1) * TURNO] = 1
        esperado = filtrar_fir(escalon, fir_pasabajos(B_DESAJUSTE[m], ORDEN))

        assert np.allclose(y, esperado)
        print(f"  sub-DAC {m} (B = {B_DESAJUSTE[m] / 1e9:.2f} GHz): OK")
        plt.plot(eje_turnos(y), y, label=f"sub-DAC {m}: {B_DESAJUSTE[m] / 1e9:.1f} GHz")

    plt.xlabel("tiempo [turnos]")
    plt.ylabel("amplitud")
    plt.title("Un 1 en cada muestra: cada sub-DAC responde en su turno")
    plt.legend(fontsize=8, loc="upper right")
    plt.grid(True)


def prueba_2_impulso_fidac():
    print("\n=== 2. Impulso en el FI-DAC: la salida viene solo del sub-DAC que lo convierte ===")
    # Sin offset: con offset, todos los sub-DACs dan salida aunque no les llegue señal
    B_sub = {"baja": sortear_anchos_de_banda(B, DESAJUSTE, semilla=5),
             "alta": sortear_anchos_de_banda(B, DESAJUSTE, semilla=6)}
    plt.figure()

    for m in range(N_BANDAS * N_SUB):
        # La muestra m va a la banda baja si es par y a la alta si es impar.
        # Dentro de la banda la convierte el sub-DAC (m // 2) % 8.
        banda = "baja" if m % 2 == 0 else "alta"
        i = (m // 2) % N_SUB

        x = np.zeros(64)
        x[m] = 1
        y = fidac(x, B_sub["baja"], B_sub["alta"], ORDEN)

        # Si cambio el ancho de banda de todos los demás sub-DACs, la salida no cambia
        otros = {"baja": B_sub["baja"] * 0.7, "alta": B_sub["alta"] * 0.7}
        otros[banda][i] = B_sub[banda][i]
        assert np.allclose(fidac(x, otros["baja"], otros["alta"], ORDEN), y)

        # Si cambio el de este sub-DAC, sí cambia
        este = {"baja": B_sub["baja"].copy(), "alta": B_sub["alta"].copy()}
        este[banda][i] = 0.7 * B_sub[banda][i]
        assert not np.allclose(fidac(x, este["baja"], este["alta"], ORDEN), y)

        print(f"  x[{m:2d}] -> sub-DAC {i} de la banda {banda}: OK")

        if m < 2:
            plt.plot(eje_turnos(y), y, label=f"x[{m}] = 1: sub-DAC {i} de la banda {banda}")

    plt.xlim(0, 5)
    plt.xlabel("tiempo [turnos]")
    plt.ylabel("amplitud")
    plt.title("Un 1 en x[0] y en x[1]: mismo turno, distinta banda")
    plt.legend()
    plt.grid(True)


def prueba_3_ancho_de_banda():
    print("\n=== 3. Efecto del ancho de banda en el pulso de un sub-DAC ===")
    x_banda = np.zeros(6)
    x_banda[0] = 1                      # lo convierte el sub-DAC 0
    escalon = np.repeat(x_banda, TURNO)

    plt.figure()
    plt.step(eje_turnos(escalon), escalon, where="post", color="gray", label="escalón")

    for factor in (1 - DESAJUSTE, 1, 1 + DESAJUSTE):
        y = tidac(x_banda, [B * factor] * N_SUB, ORDEN)

        # Cuánto vale a la mitad de su turno y a la mitad del siguiente
        propio = y[TURNO // 2]
        siguiente = y[TURNO + TURNO // 2]
        print(f"  B = {B * factor / 1e9:5.2f} GHz: en su turno {propio:.2f}, en el siguiente {siguiente:.2f}")

        plt.plot(eje_turnos(y), y, label=f"B = {B * factor / 1e9:.2f} GHz")

    plt.xlabel("tiempo [turnos]")
    plt.ylabel("amplitud")
    plt.title("Pulso de un sub-DAC con B nominal y ±15 %")
    plt.legend()
    plt.grid(True)


def prueba_4_enviado_vs_convertido():
    print("\n=== 4. Enviado vs convertido (una banda) ===")
    x_banda = np.random.default_rng(1).uniform(-0.5, 0.5, 24)
    escalones = np.repeat(x_banda, TURNO)

    y_nominal = tidac(x_banda, [B] * N_SUB, ORDEN)
    y_desajuste = tidac(x_banda, B_DESAJUSTE, ORDEN)

    # Cuánto cambia la salida por el desajuste, comparado con la señal
    diferencia = y_desajuste - y_nominal
    error_db = 20 * np.log10(np.std(diferencia) / np.std(y_nominal))
    print(f"  el desajuste cambia la salida en {error_db:.1f} dB respecto de la señal")

    plt.figure()
    plt.step(eje_turnos(escalones), escalones, where="post", color="gray", label="enviado (escalones)")
    plt.plot(eje_turnos(y_nominal), y_nominal, label="convertido, sub-DACs iguales")
    plt.plot(eje_turnos(y_desajuste), y_desajuste, label="convertido, con desajuste ±15 %")
    plt.xlabel("tiempo [turnos]")
    plt.ylabel("amplitud")
    plt.title("Enviado vs convertido en una banda")
    plt.legend(fontsize=8)
    plt.grid(True)


def prueba_5_orden_2_vs_4():
    print("\n=== 5. Orden 2 vs orden 4 ===")

    # Enviado vs convertido con los dos órdenes
    x_banda = np.random.default_rng(1).uniform(-0.5, 0.5, 24)
    escalones = np.repeat(x_banda, TURNO)

    plt.figure()
    plt.step(eje_turnos(escalones), escalones, where="post", color="gray", label="enviado (escalones)")
    for orden in (2, 4):
        y = tidac(x_banda, [B] * N_SUB, orden)
        plt.plot(eje_turnos(y), y, label=f"convertido, orden {orden}")
    plt.xlabel("tiempo [turnos]")
    plt.ylabel("amplitud")
    plt.title("Enviado vs convertido: orden 2 y orden 4")
    plt.legend(fontsize=8)
    plt.grid(True)

    # Taps con ±15 %: se pone a todos los sub-DACs en cada extremo y se pasa un 1
    # por cada una de las 16 fases. Con sorteos al azar dentro de ±15 % no salió
    # ningún caso peor que los extremos.
    print(f"  Taps a 72 GS/s para que la cola quede por debajo de {UMBRAL_DB:.1f} dB:")
    plt.figure()

    for orden in (2, 4):
        L_peor = 0
        for factor in (1 - DESAJUSTE, 1 + DESAJUSTE):
            L_extremo = 0
            for m in range(16):
                L, cola_db = taps_necesarios(respuesta_cadena(m, [B * factor] * N_SUB, orden))
                L_extremo = max(L_extremo, L)
                if L > L_peor:
                    L_peor, cola_peor = L, cola_db
            print(f"    orden {orden}, B = {B * factor / 1e9:5.2f} GHz: {L_extremo} taps")
        print(f"    orden {orden}: hacen falta L = {L_peor} taps")

        plt.plot(np.arange(25), cola_peor[:25], marker="o", label=f"orden {orden}: L = {L_peor}")

    plt.axhline(UMBRAL_DB, color="gray", linestyle="--", label=f"umbral ({UMBRAL_DB:.1f} dB)")
    plt.ylim(-100, 5)
    plt.xlabel("L [taps a 72 GS/s]")
    plt.ylabel("energía que queda afuera [dB]")
    plt.title("Taps necesarios con ±15 % de ancho de banda (cadena completa)")
    plt.legend()
    plt.grid(True)


def prueba_6_offset():
    print("\n=== 6. Offset con entrada nula ===")
    offset_sub = sortear_offsets(LSB, semilla=3)

    # Una banda: 4 vueltas de los 8 sub-DACs sin señal
    x_banda = np.zeros(4 * N_SUB)
    y = tidac(x_banda, [B] * N_SUB, ORDEN, offset_sub)

    # La salida no es cero: es el patrón de los offsets, que se repite cada
    # vuelta de los sub-DACs (8 turnos). Se compara la vuelta 2 con la 3 para
    # que el arranque del filtro no moleste.
    vuelta = N_SUB * TURNO
    assert np.allclose(y[2 * vuelta:3 * vuelta], y[3 * vuelta:4 * vuelta])
    print("  con entrada nula, la salida se repite cada 8 turnos: OK")

    escalones = np.repeat(np.tile(offset_sub, 4), TURNO)
    plt.figure()
    plt.step(eje_turnos(escalones), escalones / LSB, where="post", color="gray", label="offset de cada sub-DAC")
    plt.plot(eje_turnos(y), y / LSB, label="salida del TI-DAC")
    plt.xlabel("tiempo [turnos]")
    plt.ylim(-1.3, 1.3)
    plt.ylabel("amplitud [LSB]")
    plt.title("Offset con entrada nula: el patrón se repite cada 8 turnos")
    plt.legend()
    plt.grid(True)

    # Todo el FI-DAC, sin señal y con offset en las dos bandas
    x = np.zeros(1024)
    y = fidac(x, [B] * N_SUB, [B] * N_SUB, ORDEN,
              offset_baja=offset_sub, offset_alta=sortear_offsets(LSB, semilla=4))

    # Espectro de la segunda mitad (ya sin el arranque de los filtros)
    y = y[len(y) // 2:]
    amplitud = np.abs(np.fft.rfft(y)) / len(y) * 2
    amplitud[0] = amplitud[0] / 2                       # la continua no se duplica
    f_ghz = np.fft.rfftfreq(len(y), 1 / FS_FINO) / 1e9

    hay_tono = amplitud > 0.01 * LSB
    print(f"  tonos del offset en la salida del FI-DAC [GHz]: {np.round(f_ghz[hay_tono], 1)}")

    plt.figure()
    plt.stem(f_ghz[hay_tono], amplitud[hay_tono] / LSB, basefmt=" ")
    plt.xlim(-1, 50)
    plt.xlabel("frecuencia [GHz]")
    plt.ylabel("amplitud [LSB]")
    plt.title("Offset con entrada nula: tonos en múltiplos de 4.5 GHz (FI-DAC completo)")
    plt.grid(True)


def espectro_tonos(y):
    """Amplitud de cada línea del espectro de y, en la segunda mitad (ya sin el arranque)."""
    y = y[len(y) // 2:]
    f = np.fft.rfftfreq(len(y), 1 / FS_FINO)
    return f, 2 * np.abs(np.fft.rfft(y)) / len(y)


def prueba_7_bandas_en_frecuencia():
    print("\n=== 7. Las dos bandas en frecuencia ===")
    B_sub = [B] * N_SUB
    fs_banda = FS_FINO / TURNO                 # 36 GS/s, la tasa de cada banda

    # Tres tonos por banda, cada uno en la tasa de su banda. Elegidos para que
    # ninguna copia caiga encima de otro tono.
    tonos_baja = np.array([2, 6, 11]) * 1e9
    tonos_alta = np.array([4, 8, 13]) * 1e9    # después del mezclador: 22, 26, 31 GHz
    m = np.arange(720)
    x = np.zeros(2 * len(m))
    x[0::2] = sum(np.cos(2 * np.pi * f / fs_banda * m) for f in tonos_baja) / 3   # pares: banda baja
    x[1::2] = sum(np.cos(2 * np.pi * f / fs_banda * m) for f in tonos_alta) / 3   # impares: banda alta

    # Cada etapa por separado (el diplexor es lineal, así que se puede separar
    # lo que aporta cada banda a la salida)
    y_baja = tidac(x[0::2], B_sub, ORDEN)
    y_alta = tidac(x[1::2], B_sub, ORDEN)
    y_alta_mezclada = mixer(y_alta)
    salida_baja = diplexor(y_baja, np.zeros_like(y_alta))
    salida_alta = diplexor(np.zeros_like(y_baja), y_alta_mezclada)
    salida = fidac(x, B_sub, B_sub, ORDEN)
    assert np.allclose(salida, salida_baja + salida_alta)

    f, a_salida = espectro_tonos(salida)
    amplitud = lambda f0: a_salida[int(round(f0 / f[1]))]
    pico = max(amplitud(f0) for f0 in [*tonos_baja, *(F_LO + tonos_alta)])

    # La banda baja no se corre: sus tonos salen donde entraron
    assert all(amplitud(f0) > 0.1 * pico for f0 in tonos_baja)
    assert all(amplitud(F_LO + f0) < 1e-6 * pico and amplitud(F_LO - f0) < 1e-6 * pico for f0 in tonos_baja)
    print("  banda baja: los tonos de 2, 6 y 11 GHz salen en 2, 6 y 11 GHz: OK")

    # La banda alta se corre 18 GHz: cada tono f sale en 18 + f, y en f no queda nada
    assert all(amplitud(F_LO + f0) > 0.1 * pico for f0 in tonos_alta)
    assert all(amplitud(f0) < 1e-6 * pico for f0 in tonos_alta)
    print("  banda alta: los tonos de 4, 8 y 13 GHz salen en 22, 26 y 31 GHz (18 + f): OK")

    # El mezclador también deja una copia espejo en 18 - f, que el diplexor atenúa
    for f0 in tonos_alta:
        espejo = 20 * np.log10(amplitud(F_LO - f0) / amplitud(F_LO + f0))
        print(f"  espejo de {f0 / 1e9:.0f} GHz en {(F_LO - f0) / 1e9:.0f} GHz: {abs(espejo):.1f} dB abajo")

    # Gráfico: las tres etapas
    azul, naranja = "#257de0", "#f47230"
    ref = espectro_tonos(y_baja)[1].max()

    def lineas(ax, y, color, etiqueta, alpha=1.0):
        f, a = espectro_tonos(y)
        db = 20 * np.log10(a / ref + 1e-30)
        hay = db > -60
        ax.vlines(f[hay] / 1e9, -60, db[hay], color=color, linewidth=2, alpha=alpha)
        ax.plot(f[hay] / 1e9, db[hay], "o", color=color, markersize=4, alpha=alpha, label=etiqueta)

    fig, ejes = plt.subplots(3, 1, sharex=True, figsize=(9, 8.8))
    lineas(ejes[0], y_baja, azul, "banda baja")
    lineas(ejes[0], y_alta, naranja, "banda alta")
    ejes[0].text(27, 2, "líneas chicas: imágenes del ZOH, en 36 − f", color="gray", fontsize=8, ha="center", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
    ejes[0].set_title("1. Antes del mezclador: las dos bandas están en 0 a 18 GHz")

    lineas(ejes[1], y_alta, naranja, "banda alta antes del mezclador", alpha=0.3)
    lineas(ejes[1], y_alta_mezclada, naranja, "")
    for f0, altura in zip(tonos_alta, (3, 6.5, 10)):
        ejes[1].annotate("", xy=((F_LO + f0) / 1e9, altura), xytext=(f0 / 1e9, altura),
                         arrowprops=dict(arrowstyle="->", color="gray", lw=1))
    ejes[1].text(33, 7, "+18 GHz", color="gray")
    ejes[1].set_title("2. El mezclador corre la banda alta 18 GHz (y deja un espejo en 18 − f)", pad=8)

    lineas(ejes[2], salida_baja, azul, "")
    lineas(ejes[2], salida_alta, naranja, "")
    ejes[2].axvspan(0, F_BORDE / 1e9, color=azul, alpha=0.06)
    ejes[2].axvspan(F_BORDE / 1e9, F_TOPE / 1e9, color=naranja, alpha=0.06)
    ejes[2].text(9.5, -50, "espejos de la alta que\nel diplexor no saca del todo", color="gray", fontsize=8, ha="center", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
    ejes[2].text(29, -50, "imágenes de la baja", color="gray", fontsize=8, ha="center", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
    ejes[2].set_title("3. Salida del FI-DAC: la baja en 0–18 GHz y la alta en 18–36 GHz")
    ejes[2].set_xlabel("frecuencia [GHz]")

    for ax in ejes:
        ax.axvline(F_BORDE / 1e9, color="gray", linewidth=0.8)
        ax.set_xlim(0, 40)
        ax.set_ylim(-60, 13)
        ax.set_ylabel("amplitud [dB]")
        ax.grid(True, alpha=0.4)
    manijas = [plt.Line2D([], [], color=azul, marker="o", label="banda baja (TI-DAC 1)"),
               plt.Line2D([], [], color=naranja, marker="o", label="banda alta (TI-DAC 2)"),
               plt.Line2D([], [], color=naranja, marker="o", alpha=0.3, label="banda alta antes del mezclador")]
    fig.legend(handles=manijas, loc="upper center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))


def prueba_8_filtros_fir():
    print("\n=== 8. Filtros FIR: los mismos del MATLAB, y cuántos taps necesitan ===")

    # Los coeficientes de low_pass_filter.m y high_pass_filter.m (orden 2). En el
    # MATLAB el ancho de banda va en unidades de 36 GHz (fs fina / 8).
    def pasabajos_matlab(fc):
        g = fc / 36e9
        t = np.arange(1, N_TAPS + 1)
        return (g * np.pi * np.sqrt(2) / 4) * np.exp(-g * np.pi * t / 4 / np.sqrt(2)) * np.sin(g * np.pi * t / 4 / np.sqrt(2))

    def pasaaltos_matlab(fc):
        g = fc / 36e9
        t = np.arange(N_TAPS)
        cola = (g * np.pi * np.sqrt(2) / 4) * np.exp(-g * np.pi * t / 4 / np.sqrt(2)) * np.cos(g * np.pi * t / 4 / np.sqrt(2))
        h = -cola
        h[0] += np.sum(cola)
        return h

    for fc in (B, F_BORDE, F_TOPE):
        assert np.allclose(fir_pasabajos(fc, 2), pasabajos_matlab(fc), rtol=0, atol=1e-12)
    assert np.allclose(fir_pasaaltos(F_BORDE, 2), pasaaltos_matlab(F_BORDE), rtol=0, atol=1e-12)
    print("  pasabajos de 18.75, 18 y 36 GHz y pasaaltos de 18 GHz iguales a los del MATLAB: OK")

    # Cuántos taps necesitan: se achica n_taps en todos los filtros a la vez y
    # se compara la salida del FI-DAC con la de 256 taps
    x = np.random.default_rng(3).uniform(-0.5, 0.5, 2048)
    referencia = fidac(x, [B] * N_SUB, [B] * N_SUB, ORDEN)
    n_lista = np.arange(4, 65)
    error_db = []
    for n in n_lista:
        y = fidac(x, [B] * N_SUB, [B] * N_SUB, ORDEN, n_taps=n)
        error_db.append(10 * np.log10(np.sum((y - referencia) ** 2) / np.sum(referencia ** 2)))
    error_db = np.array(error_db)

    umbral_12 = -(6.02 * 12 + 1.76)        # -74 dB, ruido de cuantización con 12 bits
    n_7 = n_lista[np.argmax(error_db < UMBRAL_DB)]
    n_12 = n_lista[np.argmax(error_db < umbral_12)]
    print(f"  taps por filtro para que el error quede bajo el ruido: ENOB 7 -> {n_7}, 12 bits -> {n_12} (hoy {N_TAPS})")

    plt.figure()
    plt.plot(n_lista, error_db, "o-", markersize=3)
    plt.axhline(UMBRAL_DB, color="gray", linestyle="--", label=f"ENOB 7 ({UMBRAL_DB:.1f} dB): {n_7} taps")
    plt.axhline(umbral_12, color="gray", linestyle=":", label=f"12 bits ({umbral_12:.1f} dB): {n_12} taps")
    plt.xlabel("taps de cada filtro FIR")
    plt.ylabel("cambio de la salida contra 256 taps [dB]")
    plt.title("Cuántos taps necesitan los filtros del FI-DAC")
    plt.legend()
    plt.grid(True)


def prueba_9_defectos_del_lo():
    print("\n=== 9. Defectos del LO ===")
    # Un tono de 4 GHz en la grilla fina; la mitad que se analiza tiene 2880
    # puntos, así que 4, 14, 22, 50 y 58 GHz caen justo en un bin de 100 MHz
    n = np.arange(2 * 2880)
    f0 = 4e9
    x = np.cos(2 * np.pi * f0 / FS_FINO * n)
    lo_ideal = 2 * np.cos(2 * np.pi * F_LO / FS_FINO * (n + ARRANQUE_ESCALON))

    # Con los cuatro defectos en cero, multiplica justo por 2·cos
    assert np.array_equal(mixer(x), x * lo_ideal)
    print("  sin defectos, el mezclador multiplica justo por 2·cos(18 GHz): OK")

    def linea(y, f):
        y = y[len(y) // 2:]
        return np.fft.rfft(y)[int(round(f / (FS_FINO / len(y))))] * 2 / len(y)

    # Fase: el tono que sale en 18 + f gira lo mismo que el LO
    fase = 0.3
    giro = np.angle(linea(mixer(x, fase=fase), F_LO + f0) / linea(mixer(x), F_LO + f0))
    assert abs(giro - fase) < 1e-9
    print(f"  fase de {fase} rad: el tono en 22 GHz gira {giro:.3f} rad: OK")

    # Amplitud: el tono en 18 + f se escala por (1 + amplitud)
    amp = 0.05
    escala = abs(linea(mixer(x, amplitud=amp), F_LO + f0)) / abs(linea(mixer(x), F_LO + f0))
    assert abs(escala - (1 + amp)) < 1e-9
    print(f"  amplitud +{amp:.0%}: el tono en 22 GHz sale {escala:.3f} veces más grande: OK")

    # Término cúbico: 8·cos³ = 6·cos + 2·cos(3·), así que el LO queda
    # (2 + 6g)·cos + 2g·cos(3·) y aparecen copias en 54 ± f, 2g/(2 + 6g) del tono
    g = 0.01
    y = mixer(x, armonico=g)
    relacion = abs(linea(y, 3 * F_LO + f0)) / abs(linea(y, F_LO + f0))
    assert abs(relacion - 2 * g / (2 + 6 * g)) < 1e-9
    print(f"  término cúbico {g}: copia en 58 GHz {20 * np.log10(relacion):.1f} dB bajo el tono: OK")

    # Continua: sin señal, sale solo un tono de 18 GHz, de amplitud 2·continua
    c = 0.01
    y = mixer(np.zeros_like(x), continua=c)
    assert abs(abs(linea(y, F_LO)) - 2 * c) < 1e-12
    resto = y[len(y) // 2:] - 2 * c * np.cos(2 * np.pi * F_LO / FS_FINO * (n[len(n) // 2:] + ARRANQUE_ESCALON))
    assert np.max(np.abs(resto)) < 1e-12
    print(f"  continua {c}: sin señal sale solo un tono de 18 GHz de amplitud {2 * c}: OK")

    # Toda la cadena: los defectos llegan a la salida del FI-DAC
    B_sub = [B] * N_SUB
    xr = np.random.default_rng(1).uniform(-0.5, 0.5, 2048)
    nominal = fidac(xr, B_sub, B_sub, ORDEN)
    for nombre, valor in (("fase_lo", 0.3), ("amplitud_lo", 0.05), ("armonico_lo", 0.01), ("continua_mezclador", 0.01)):
        con = fidac(xr, B_sub, B_sub, ORDEN, **{nombre: valor})
        error_db = 10 * np.log10(np.mean((con - nominal) ** 2) / np.mean(nominal ** 2))
        assert error_db > -200
        print(f"  {nombre} = {valor}: error respecto de la salida nominal {error_db:.1f} dB")


if __name__ == "__main__":
    prueba_1_impulso_tidac()
    prueba_2_impulso_fidac()
    prueba_3_ancho_de_banda()
    prueba_4_enviado_vs_convertido()
    prueba_5_orden_2_vs_4()
    prueba_6_offset()
    prueba_7_bandas_en_frecuencia()
    prueba_8_filtros_fir()
    prueba_9_defectos_del_lo()
    plt.show()
