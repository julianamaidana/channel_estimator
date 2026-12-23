"""
fidac.py

Modelo del FI-DAC del sistema reducido (2 bandas, 72 GS/s), en punto flotante.
Está basado en el SimulatorTx de MATLAB (fidac.m, tidac.m, dac.m, mixer.m y
combiner1.m), pasado de 4 bandas a 2.

La parte analógica se simula en una grilla fina de 288 GS/s, o sea 4 puntos por
cada muestra de 72 GS/s. El turno de cada sub-DAC dura 1/36 GHz, que en la
grilla fina son 8 puntos.

Funciones
    retardar      : retarda una señal un número cualquiera de puntos finos
    cuantizar     : satura y cuantiza las muestras, como quant_and_sat.m
    fir_pasabajos : FIR de N taps de un Butterworth pasabajos, como low_pass_filter.m
    fir_pasaaltos : FIR de N taps de un Butterworth pasaaltos, como high_pass_filter.m
    tidac         : TI-DAC de una banda, con sus 8 sub-DACs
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
    - Todos los filtros (sub-DACs y diplexor) son FIR de n_taps coeficientes
      (256 por defecto, como el MATLAB), sacados de la respuesta al impulso del
      Butterworth analógico (invarianza al impulso).
    - Ancho de banda y offset de cada sub-DAC.
    - Ganancia, skew (Lagrange de 4 taps) y ruido gaussiano de cada sub-DAC,
      opcionales: por defecto no cambian nada.
    - Cuantización y saturación de los sub-DACs, opcional: por defecto no
      cuantiza.
    - Retardo entre bandas (diferencia de camino analógico), opcional: se
      aplica después del mezclador y antes del diplexor. No es el skew de los
      sub-DACs: es un único valor por banda y puede ser de cualquier tamaño.
    - Referencia del LO: arranca 7 puntos finos antes que el primer escalón,
      como en el MATLAB (ver ARRANQUE_ESCALON).
    - Defectos del LO, como mixer.m: fase (phi), término cúbico que agrega el
      armónico de 54 GHz (gamma) y continua a la entrada del mezclador
      (alpha). Además, error de amplitud del LO, que mixer.m no tiene. Todos
      opcionales: por defecto no cambian nada.

Falta
    - Conectar el ADC de calibración de verdad (submuestreo, jitter, front-end),
      que está en modules/cal_adc. Acá submuestrear() solo vuelve a 72 GS/s.
    - Del MATLAB no están: los drivers de cada banda y los flancos del ZOH
      (zero_order_hold.m).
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
N_TAPS = 256           # taps de cada filtro FIR, como en el MATLAB

# En el MATLAB el escalón de cada muestra arranca un turno menos un punto fino
# después del origen del LO: 15 puntos con los turnos de 16 de
# zero_order_hold.m, 7 con los turnos de 8 de la versión de 2 bandas. Acá el
# escalón arranca en el punto 0, así que el LO se corre esos mismos 7 puntos
# para que la banda alta salga con la misma fase que en el MATLAB. Sin esto, la
# salida no coincide con la del MATLAB: la banda alta sale girada 157.5 grados.
ARRANQUE_ESCALON = 7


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


def retardar(y, d):
    """
    Retarda y en d puntos finos, con d >= 0 y no necesariamente entero. La parte
    entera corre la señal agregando ceros al principio (el largo no cambia); la
    fraccional usa retardo_lagrange.

    Entradas
        y : señal en la grilla fina
        d : retardo en puntos finos (1 punto fino = 3.47 ps)
    Salida
        y_ret : señal retardada, mismo largo que y
    """
    if d < 0:
        raise ValueError("d tiene que ser mayor o igual que cero")
    entero = int(np.floor(d))
    fraccion = d - entero
    y_ret = np.concatenate((np.zeros(entero), y))[:len(y)]
    if fraccion != 0:
        y_ret = retardo_lagrange(y_ret, fraccion)
    return y_ret


def cuantizar(x, bits, rango=1.0):
    """
    Satura y cuantiza como quant_and_sat.m: recorta la señal a ±rango/2 y la
    redondea al múltiplo de LSB = rango / 2^bits más cercano. Hay dos
    diferencias con el MATLAB:
      - la salida queda en las mismas unidades que la entrada (el MATLAB la
        pasa a ±1);
      - el código más alto es 2^(bits-1) - 1, como en un DAC de verdad (el
        MATLAB deja llegar a 2^(bits-1), un nivel de más).

    Entradas
        x : muestras
        bits : bits del sub-DAC (si es None, no cuantiza)
        rango : rango de entrada, de -rango/2 a +rango/2
    Salida
        xq : muestras cuantizadas
    """
    x = np.asarray(x, dtype=float)
    if bits is None:
        return x
    lsb = rango / 2 ** bits
    codigo = np.clip(np.round(x / lsb), -2 ** (bits - 1), 2 ** (bits - 1) - 1)
    return codigo * lsb


def _polos_y_residuos(orden, btype):
    """
    Polos y residuos del Butterworth analógico normalizado (corte en 1 rad/s).
    Se trabaja normalizado para que los coeficientes no sean números enormes.
    """
    b, a = signal.butter(orden, 1.0, btype=btype, analog=True)
    r, p, _ = signal.residue(b, a)
    return r, p


def fir_pasabajos(fc, orden, n_taps=N_TAPS):
    """
    FIR de un Butterworth pasabajos analógico, como low_pass_filter.m: se toma
    la respuesta al impulso analógica en los puntos de la grilla fina y se
    multiplica por el paso (invarianza al impulso). Igual que el MATLAB, el
    primer coeficiente es el de t = 1 punto fino.

    Entradas
        fc : frecuencia de corte [Hz]
        orden : orden del Butterworth
        n_taps : cantidad de taps del FIR
    Salida
        h : coeficientes del FIR, n_taps valores
    """
    r, p = _polos_y_residuos(orden, "lowpass")
    wc_t = 2 * np.pi * fc * (np.arange(n_taps) + 1) / FS_FINO    # wc·t, normalizado
    return 2 * np.pi * fc / FS_FINO * np.real(np.exp(np.outer(wc_t, p)) @ r)


def fir_pasaaltos(fc, orden, n_taps=N_TAPS):
    """
    FIR de un Butterworth pasaaltos analógico, como high_pass_filter.m. El
    pasaaltos es un impulso menos una cola que se va apagando. La cola se toma
    desde t = 0 y el impulso se ajusta para que la ganancia en continua dé
    exactamente cero (en el MATLAB: h(1) = h(1) + sum(B)).

    Entradas
        fc : frecuencia de corte [Hz]
        orden : orden del Butterworth
        n_taps : cantidad de taps del FIR
    Salida
        h : coeficientes del FIR, n_taps valores
    """
    r, p = _polos_y_residuos(orden, "highpass")
    wc_t = 2 * np.pi * fc * np.arange(n_taps) / FS_FINO
    h = 2 * np.pi * fc / FS_FINO * np.real(np.exp(np.outer(wc_t, p)) @ r)
    h[0] -= np.sum(h)
    return h


def filtrar_fir(x, h):
    """Pasa x por el FIR h; es lo mismo que signal.lfilter(h, 1, x), pero más rápido."""
    return signal.oaconvolve(x, h)[:len(x)]


def tidac(x_banda, B_sub, orden, offset_sub=None, ganancia_sub=None,
          skew_sub=None, sigma_ruido=0.0, semilla_ruido=0, bits=None, rango=1.0,
          n_taps=N_TAPS):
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
        bits : bits de los sub-DACs (None: no cuantiza)
        rango : rango de entrada de los sub-DACs, de -rango/2 a +rango/2
        n_taps : taps del FIR de cada sub-DAC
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

    # Cuantización y saturación. Va primero, antes de sumar offset y ruido, como
    # en dac.m. Los 8 sub-DACs tienen los mismos bits, así que se hace una vez.
    x_cuant = cuantizar(x_banda, bits, rango)

    for i in range(N_SUB):
        # El sub-DAC i convierte las muestras i, i+8, i+16, ...
        # Muestra cuantizada + offset + ruido, sostenida un turno (como en dac.m,
        # antes del ZOH).
        escalones = np.zeros(largo)
        for m in range(i, len(x_banda), N_SUB):
            inicio = m * turno
            escalones[inicio:inicio + turno] = x_cuant[m] + offset_sub[i] + ruido[m]

        # Filtro del sub-DAC, con su propio ancho de banda: FIR de n_taps
        salida_sub_dac = filtrar_fir(escalones, fir_pasabajos(B_sub[i], orden, n_taps))

        # Ganancia y skew del sub-DAC, sobre la salida del filtro
        salida_sub_dac = salida_sub_dac * (1 + ganancia_sub[i])
        if skew_sub[i] != 0:
            salida_sub_dac = retardo_lagrange(salida_sub_dac, skew_sub[i])

        # Se suma a la salida del TI-DAC
        y = y + salida_sub_dac

    return y


def mixer(x_fino, fase=0.0, amplitud=0.0, armonico=0.0, continua=0.0):
    """
    Mezclador de la banda alta, como mixer.m:

        lo1 = 2*(1 + amplitud)*cos(2*pi*F_LO*t + fase)
        lo  = lo1 + armonico*lo1**3
        y   = (x + continua)*lo

    con t contado desde ARRANQUE_ESCALON puntos finos antes del primer
    escalón, como en el MATLAB. Con los cuatro defectos en cero queda
    y = x*2*cos(2*pi*F_LO*t).

    Entradas
        x_fino : señal en la grilla fina
        fase : fase del LO [rad] (phi en mixer.m)
        amplitud : error relativo de amplitud del LO (mixer.m no lo tiene)
        armonico : peso del término cúbico del LO (gamma en mixer.m); agrega
            el armónico de 54 GHz y copias en 54 ± f
        continua : continua a la entrada del mezclador (alpha en mixer.m); sale
            como un tono de 18 GHz
    Salida
        y : señal mezclada, mismo largo que x_fino
    """
    n = np.arange(len(x_fino))
    lo1 = 2 * (1 + amplitud) * np.cos(2 * np.pi * F_LO / FS_FINO * (n + ARRANQUE_ESCALON) + fase)
    lo = lo1 + armonico * lo1 ** 3
    return (x_fino + continua) * lo


def diplexor(y_baja, y_alta, orden=2, n_taps=N_TAPS):
    """
    Junta las dos bandas, como combiner1.m. La banda baja pasa por un pasabajos
    en 18 GHz. La alta pasa por un pasabajos en 36 GHz y un pasaaltos en 18 GHz,
    que es el que saca la copia de abajo que deja el mezclador. Los tres son
    FIR de n_taps.

    Entradas
        y_baja : salida de la banda baja, en la grilla fina
        y_alta : salida de la banda alta ya mezclada, en la grilla fina
        orden : orden de los filtros (2 en el MATLAB)
        n_taps : taps de cada FIR
    Salida
        y : suma de las dos bandas filtradas
    """
    # Banda baja
    baja = filtrar_fir(y_baja, fir_pasabajos(F_BORDE, orden, n_taps))

    # Banda alta
    alta = filtrar_fir(y_alta, fir_pasabajos(F_TOPE, orden, n_taps))
    alta = filtrar_fir(alta, fir_pasaaltos(F_BORDE, orden, n_taps))

    return baja + alta


def fidac(x, B_sub_baja, B_sub_alta, orden, offset_baja=None, offset_alta=None,
          orden_diplexor=2, fase_lo=0.0, amplitud_lo=0.0, armonico_lo=0.0,
          continua_mezclador=0.0,
          ganancia_baja=None, ganancia_alta=None, skew_baja=None, skew_alta=None,
          sigma_ruido=0.0, semilla_ruido=0, bits=None, rango=1.0, n_taps=N_TAPS,
          retardo_bandas=0.0):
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
        fase_lo : fase del LO [rad] (phi en mixer.m)
        amplitud_lo : error relativo de amplitud del LO (0: 2*cos justo)
        armonico_lo : peso del término cúbico del LO (gamma en mixer.m)
        continua_mezclador : continua a la entrada del mezclador (alpha en mixer.m)
        ganancia_baja, ganancia_alta : error de ganancia de los 8 sub-DACs de
            cada banda (si no se pasa, cero)
        skew_baja, skew_alta : skew de los 8 sub-DACs de cada banda, en puntos
            finos, 0 <= tau < 1 (si no se pasa, cero)
        sigma_ruido : desvío del ruido gaussiano de entrada de los sub-DACs
        semilla_ruido : semilla del ruido (la banda alta usa semilla + 1)
        bits : bits de los sub-DACs (None: no cuantiza)
        rango : rango de entrada de los sub-DACs, de -rango/2 a +rango/2
        n_taps : taps de cada filtro FIR (sub-DACs y diplexor)
        retardo_bandas : diferencia de camino analógico entre las dos bandas, en
            puntos finos (1 punto fino = 3.47 ps). Si es positivo se retrasa la
            banda alta; si es negativo, la baja. Es un único valor por banda y
            puede ser de cualquier tamaño (no es el skew, que es por sub-DAC y
            menor que 1 punto fino). Se aplica después del mezclador, antes del
            diplexor. Con 0 no cambia nada.
    Salida
        y : salida analógica en la grilla fina, de largo len(x) * 4
    """
    if len(x) % N_BANDAS != 0:
        raise ValueError("El largo de x tiene que ser par")

    # Pares a la banda baja, impares a la alta
    banda_baja = x[0::2]
    banda_alta = x[1::2]

    y_baja = tidac(banda_baja, B_sub_baja, orden, offset_baja, ganancia_baja,
                   skew_baja, sigma_ruido, semilla_ruido, bits, rango, n_taps)
    y_alta = tidac(banda_alta, B_sub_alta, orden, offset_alta, ganancia_alta,
                   skew_alta, sigma_ruido, semilla_ruido + 1, bits, rango, n_taps)
    y_alta = mixer(y_alta, fase_lo, amplitud_lo, armonico_lo, continua_mezclador)

    # Retardo entre bandas, después del mezclador y antes del diplexor
    if retardo_bandas > 0:
        y_alta = retardar(y_alta, retardo_bandas)
    elif retardo_bandas < 0:
        y_baja = retardar(y_baja, -retardo_bandas)

    return diplexor(y_baja, y_alta, orden_diplexor, n_taps)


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
