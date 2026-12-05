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
    sortear_ganancias       : 8 errores de ganancia
    sortear_skews           : 8 skews

Implementado
    - S/P de pares e impares, los dos TI-DACs, el mezclador y el diplexor.
    - En cada sub-DAC: el escalón de su turno (ZOH rectangular) y el filtro.
    - Ancho de banda y offset de cada sub-DAC.
    - Ganancia, skew (Lagrange de 4 taps) y ruido gaussiano de cada sub-DAC,
      opcionales: por defecto no cambian nada.
    - Fase y fuga del LO.

Falta
    - Cuantización y saturación de cada sub-DAC.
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


def retardo_lagrange(y, tau):
    """
    Retarda y un tau fraccional de punto fino (0 <= tau < 1) con un filtro de
    Lagrange de 4 taps. Los taps se calculan para un retardo 1 + tau, que cae
    en el tramo central del interpolador (el más preciso), y después se
    adelanta 1 punto, así el retardo neto es tau (con tau = 0 no cambia nada).
    """
    D = 1 + tau
    h = np.ones(4)
    for k in range(4):
        for j in range(4):
            if j != k:
                h[k] *= (D - j) / (k - j)
    # Se agrega un 0 al final y se descarta la primera salida (adelanta 1 punto):
    # y_ret[n] = h0*y[n+1] + h1*y[n] + h2*y[n-1] + h3*y[n-2]
    return signal.lfilter(h, 1, np.append(y, 0))[1:]


def tidac(x_banda, B_sub, orden, offset_sub=None, ganancia_sub=None,
          skew_sub=None, sigma_ruido=0.0, semilla_ruido=0):
    """
    TI-DAC de una banda: 8 sub-DACs que se turnan para convertir las muestras.

    Entradas
        x_banda : muestras de la banda (36 GS/s)
        B_sub : ancho de banda de cada sub-DAC [Hz], 8 valores
        orden : orden del Butterworth de los sub-DACs
        offset_sub : offset de cada sub-DAC, 8 valores (si no se pasa, cero)
        ganancia_sub : error de ganancia G de cada sub-DAC, 8 valores; la salida
            del filtro se multiplica por (1 + G) (si no se pasa, cero)
        skew_sub : retardo de cada sub-DAC en puntos de la grilla fina, 8 valores
            con 0 <= tau < 1 (si no se pasa, cero)
        sigma_ruido : desvío del ruido gaussiano que se suma a cada muestra
            antes del escalón (cero: sin ruido)
        semilla_ruido : semilla del ruido
    Salida
        y : salida de la banda en la grilla fina, de largo len(x_banda) * 8
    """
    if offset_sub is None:
        offset_sub = np.zeros(N_SUB)
    if ganancia_sub is None:
        ganancia_sub = np.zeros(N_SUB)
    if skew_sub is None:
        skew_sub = np.zeros(N_SUB)
    if any(len(v) != N_SUB for v in (B_sub, offset_sub, ganancia_sub, skew_sub)):
        raise ValueError(f"B_sub, offset_sub, ganancia_sub y skew_sub tienen que tener {N_SUB} valores")
    if np.any(np.asarray(skew_sub) < 0) or np.any(np.asarray(skew_sub) >= 1):
        raise ValueError("skew_sub tiene que estar en [0, 1) puntos finos")

    turno = N_BANDAS * OS          # puntos finos que dura el turno de un sub-DAC
    largo = len(x_banda) * turno
    y = np.zeros(largo)

    # Ruido independiente por muestra (la muestra m entra al sub-DAC m % 8)
    ruido = np.zeros(len(x_banda))
    if sigma_ruido > 0:
        ruido = np.random.default_rng(semilla_ruido).normal(0, sigma_ruido, len(x_banda))

    for i in range(N_SUB):
        # Pendiente: cuantización y saturación (van antes del escalón).

        # El sub-DAC i convierte las muestras i, i+8, i+16, ...
        # Muestra + offset + ruido, sostenida un turno (como en dac.m, antes del ZOH).
        escalones = np.zeros(largo)
        for m in range(i, len(x_banda), N_SUB):
            inicio = m * turno
            escalones[inicio:inicio + turno] = x_banda[m] + offset_sub[i] + ruido[m]

        # Filtro del sub-DAC, con su propio ancho de banda
        b, a = signal.butter(orden, B_sub[i], fs=FS_FINO)
        salida_sub_dac = signal.lfilter(b, a, escalones)

        # Ganancia y skew del sub-DAC, sobre la salida del filtro
        salida_sub_dac = salida_sub_dac * (1 + ganancia_sub[i])
        if skew_sub[i] != 0:
            salida_sub_dac = retardo_lagrange(salida_sub_dac, skew_sub[i])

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
          orden_diplexor=2, fase_lo=0.0, fuga_lo=0.0,
          ganancia_baja=None, ganancia_alta=None, skew_baja=None, skew_alta=None,
          sigma_ruido=0.0, semilla_ruido=0):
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
        ganancia_baja, ganancia_alta : error de ganancia de los 8 sub-DACs de
            cada banda (si no se pasa, cero)
        skew_baja, skew_alta : skew de los 8 sub-DACs de cada banda, en puntos
            finos, 0 <= tau < 1 (si no se pasa, cero)
        sigma_ruido : desvío del ruido gaussiano de entrada de los sub-DACs
        semilla_ruido : semilla del ruido (la banda alta usa semilla + 1)
    Salida
        y : salida analógica en la grilla fina, de largo len(x) * 4
    """
    if len(x) % N_BANDAS != 0:
        raise ValueError("El largo de x tiene que ser par")

    # Pares a la banda baja, impares a la alta
    banda_baja = x[0::2]
    banda_alta = x[1::2]

    y_baja = tidac(banda_baja, B_sub_baja, orden, offset_baja, ganancia_baja,
                   skew_baja, sigma_ruido, semilla_ruido)
    y_alta = tidac(banda_alta, B_sub_alta, orden, offset_alta, ganancia_alta,
                   skew_alta, sigma_ruido, semilla_ruido + 1)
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


def sortear_ganancias(gain_mis, semilla):
    """
    Sortea el error de ganancia G de los 8 sub-DACs de una banda, gaussiano de
    media cero y desvío gain_mis (como Gmis = gain_mis * randn de dac.m).
    La salida de cada sub-DAC se multiplica por (1 + G).

    Entradas
        gain_mis : desvío de la ganancia (0.05 es 5 %)
        semilla : semilla del generador de números aleatorios
    Salida
        ganancia_sub : 8 errores de ganancia
    """
    rng = np.random.default_rng(semilla)
    return rng.normal(0, gain_mis, N_SUB)


def sortear_skews(time_skew, semilla):
    """
    Sortea el skew de los 8 sub-DACs de una banda, uniforme entre 0 y time_skew
    (como Tskew = time_skew * rand de dac.m).

    Entradas
        time_skew : skew máximo en puntos de la grilla fina (menor que 1)
        semilla : semilla del generador de números aleatorios
    Salida
        skew_sub : 8 skews
    """
    rng = np.random.default_rng(semilla)
    return rng.uniform(0, time_skew, N_SUB)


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
