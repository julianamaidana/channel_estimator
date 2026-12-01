"""
fidac.py

Modelo del FI-DAC del sistema reducido (2 bandas, 72 GS/s), en punto flotante.
Está basado en el SimulatorTx de MATLAB (fidac.m, tidac.m, dac.m, mixer.m y
combiner1.m), pasado de 4 bandas a 2.

La parte analógica se simula en una grilla fina de 288 GS/s, o sea 4 puntos por
cada muestra de 72 GS/s. El turno de cada sub-DAC dura 1/36 GHz, que en la
grilla fina son 8 puntos.

Funciones
    tidac        : TI-DAC de una banda, con sus 8 sub-DACs
    mixer        : mezclador de la banda alta (LO de 18 GHz)
    diplexor     : filtra cada banda y las suma
    fidac        : cadena completa, devuelve la salida analógica en la grilla fina
    submuestrear : toma 1 de cada 4 puntos para volver a 72 GS/s

Para sortear los parámetros de los sub-DACs
    sortear_anchos_de_banda : 8 anchos de banda alrededor del nominal
    sortear_offsets         : 8 offsets

Implementado
    - S/P de pares e impares, los dos TI-DACs, el mezclador y el diplexor.
    - En cada sub-DAC: el escalón de su turno (ZOH rectangular) y el filtro.
    - Ancho de banda y offset de cada sub-DAC.
    - Fase y fuga del LO.

Falta
    - Cuantización y saturación, ruido, ganancia y skew de cada sub-DAC (Misael).
    - Conectar el ADC de calibración de verdad (submuestreo, jitter, front-end),
      que está en modules/cal_adc. Acá submuestrear() solo vuelve a 72 GS/s.
    - Del MATLAB no están: los drivers de cada banda, el armónico del LO
      (gamma en mixer.m) y los flancos del ZOH (zero_order_hold.m).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

FS = 72e9              # frecuencia de muestreo del DSP
OS = 4                 # sobremuestreo de la grilla fina
FS_FINO = OS * FS      # 288 GS/s
N_BANDAS = 2
N_SUB = 8              # sub-DACs por banda
F_LO = 18e9            # LO de la banda alta
F_BORDE = FS / 4       # 18 GHz, borde entre las dos bandas
F_TOPE = FS / 2        # 36 GHz, tope de la banda alta


def tidac(x_banda, B_sub, orden, offset_sub=None):
    """
    TI-DAC de una banda: 8 sub-DACs que se turnan para convertir las muestras.

    Entradas
        x_banda : muestras de la banda (36 GS/s)
        B_sub : ancho de banda de cada sub-DAC [Hz], 8 valores
        orden : orden del Butterworth de los sub-DACs
        offset_sub : offset de cada sub-DAC, 8 valores (si no se pasa, cero)
    Salida
        y : salida de la banda en la grilla fina, de largo len(x_banda) * 8
    """
    if offset_sub is None:
        offset_sub = np.zeros(N_SUB)
    if len(B_sub) != N_SUB or len(offset_sub) != N_SUB:
        raise ValueError(f"B_sub y offset_sub tienen que tener {N_SUB} valores")

    turno = N_BANDAS * OS          # puntos finos que dura el turno de un sub-DAC
    largo = len(x_banda) * turno
    y = np.zeros(largo)

    for i in range(N_SUB):
        # Todavía no: cuantización y saturación y ruido (van antes del escalón),
        # ganancia y skew (van en el filtro). Los agrega Misael.

        # El sub-DAC i convierte las muestras i, i+8, i+16, ...
        # Cada una, con el offset del sub-DAC sumado, queda como un escalón
        # que dura su turno (como en dac.m, el offset entra antes del ZOH).
        escalones = np.zeros(largo)
        for m in range(i, len(x_banda), N_SUB):
            inicio = m * turno
            escalones[inicio:inicio + turno] = x_banda[m] + offset_sub[i]

        # Filtro del sub-DAC, con su propio ancho de banda
        b, a = signal.butter(orden, B_sub[i], fs=FS_FINO)
        salida_sub_dac = signal.lfilter(b, a, escalones)

        # Se suma a la salida del TI-DAC
        y = y + salida_sub_dac

    return y


def mixer(x_fino, fase=0.0, fuga=0.0):
    """
    Mezclador de la banda alta. Multiplica por 2*cos(2*pi*F_LO*t + fase), igual
    que mixer.m. La fuga del LO se suma antes de multiplicar, así que sale como
    un tono en 18 GHz.

    Entradas
        x_fino : señal en la grilla fina
        fase : fase del LO [rad]
        fuga : fuga del LO
    Salida
        y : señal mezclada, mismo largo que x_fino
    """
    n = np.arange(len(x_fino))
    lo = 2 * np.cos(2 * np.pi * F_LO / FS_FINO * n + fase)
    return (x_fino + fuga) * lo


def diplexor(y_baja, y_alta, orden=2):
    """
    Junta las dos bandas, como combiner1.m. La banda baja pasa por un pasabajos
    en 18 GHz. La alta pasa por un pasabajos en 36 GHz y un pasaaltos en 18 GHz,
    que es el que saca la copia de abajo que deja el mezclador.

    Entradas
        y_baja : salida de la banda baja, en la grilla fina
        y_alta : salida de la banda alta ya mezclada, en la grilla fina
        orden : orden de los filtros (2 en el MATLAB)
    Salida
        y : suma de las dos bandas filtradas
    """
    # Banda baja
    b, a = signal.butter(orden, F_BORDE, fs=FS_FINO)
    baja = signal.lfilter(b, a, y_baja)

    # Banda alta
    b, a = signal.butter(orden, F_TOPE, fs=FS_FINO)
    alta = signal.lfilter(b, a, y_alta)
    b, a = signal.butter(orden, F_BORDE, btype="highpass", fs=FS_FINO)
    alta = signal.lfilter(b, a, alta)

    return baja + alta


def fidac(x, B_sub_baja, B_sub_alta, orden, offset_baja=None, offset_alta=None,
          orden_diplexor=2, fase_lo=0.0, fuga_lo=0.0):
    """
    FI-DAC completo: reparte x en las dos bandas, pasa cada una por su TI-DAC,
    sube la banda alta con el mezclador y las junta en el diplexor.

    Entradas
        x : señal de entrada a 72 GS/s (largo par)
        B_sub_baja : ancho de banda de los 8 sub-DACs de la banda baja [Hz]
        B_sub_alta : ancho de banda de los 8 sub-DACs de la banda alta [Hz]
        orden : orden del Butterworth de los sub-DACs
        offset_baja : offset de los 8 sub-DACs de la banda baja (si no se pasa, cero)
        offset_alta : offset de los 8 sub-DACs de la banda alta (si no se pasa, cero)
        orden_diplexor : orden de los filtros del diplexor
        fase_lo : fase del LO [rad]
        fuga_lo : fuga del LO
    Salida
        y : salida analógica en la grilla fina, de largo len(x) * 4
    """
    if len(x) % N_BANDAS != 0:
        raise ValueError("El largo de x tiene que ser par")

    # Pares a la banda baja, impares a la alta
    banda_baja = x[0::2]
    banda_alta = x[1::2]

    y_baja = tidac(banda_baja, B_sub_baja, orden, offset_baja)
    y_alta = tidac(banda_alta, B_sub_alta, orden, offset_alta)
    y_alta = mixer(y_alta, fase_lo, fuga_lo)

    return diplexor(y_baja, y_alta, orden_diplexor)


def submuestrear(y_fino, fase=0):
    """
    Toma 1 de cada 4 puntos de la grilla fina para volver a 72 GS/s, como
    subsampler.m. Es un ADC ideal a 72 GS/s: el ADC de calibración de verdad
    está en modules/cal_adc y todavía no está conectado.

    Entradas
        y_fino : señal en la grilla fina
        fase : en cuál de los 4 puntos arranca (0 a 3)
    Salida
        r : señal a 72 GS/s
    """
    return y_fino[fase::OS]


def sortear_anchos_de_banda(B, desajuste, semilla):
    """
    Sortea el ancho de banda de los 8 sub-DACs de una banda, uniforme entre
    B·(1 - desajuste) y B·(1 + desajuste).

    Entradas
        B : ancho de banda nominal [Hz]
        desajuste : desajuste máximo (0.15 es ±15 %)
        semilla : semilla del generador de números aleatorios
    Salida
        B_sub : 8 anchos de banda [Hz]
    """
    rng = np.random.default_rng(semilla)
    return B * rng.uniform(1 - desajuste, 1 + desajuste, N_SUB)


def sortear_offsets(maximo, semilla):
    """
    Sortea el offset de los 8 sub-DACs de una banda, uniforme entre -maximo
    y +maximo.

    Entradas
        maximo : offset máximo, en las mismas unidades que la señal
        semilla : semilla del generador de números aleatorios
    Salida
        offset_sub : 8 offsets
    """
    rng = np.random.default_rng(semilla)
    return rng.uniform(-maximo, maximo, N_SUB)


if __name__ == "__main__":
    # Prueba rápida del TI-DAC: 96 muestras al azar (12 vueltas de los 8 sub-DACs)
    x_banda = np.random.default_rng(1).uniform(-0.5, 0.5, 96)
    B_sub = [18.75e9] * N_SUB      # los 8 sub-DACs con el ancho de banda nominal
    y = tidac(x_banda, B_sub, orden=2)

    # Salida del TI-DAC sobre los escalones que entran al filtro
    turno = N_BANDAS * OS
    t_ns = np.arange(len(y)) / FS_FINO * 1e9
    escalones = np.repeat(x_banda, turno)

    plt.step(t_ns, escalones, where="post", label="escalones (antes del filtro)")
    plt.plot(t_ns, y, label="salida de tidac")
    plt.xlabel("tiempo [ns]")
    plt.ylabel("amplitud")
    plt.title("TI-DAC con los 8 sub-DACs a 18.75 GHz")
    plt.legend()
    plt.grid(True)
    plt.show()
