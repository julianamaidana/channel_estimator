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

Uso:
    python sim_fidac.py
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from fidac import tidac, fidac, submuestrear, sortear_anchos_de_banda, sortear_offsets  # type: ignore
from fidac import FS_FINO, N_BANDAS, OS, N_SUB  # type: ignore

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
        b, a = signal.butter(ORDEN, B_DESAJUSTE[m], fs=FS_FINO)
        esperado = signal.lfilter(b, a, escalon)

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


if __name__ == "__main__":
    prueba_1_impulso_tidac()
    prueba_2_impulso_fidac()
    prueba_3_ancho_de_banda()
    prueba_4_enviado_vs_convertido()
    prueba_5_orden_2_vs_4()
    prueba_6_offset()
    plt.show()
