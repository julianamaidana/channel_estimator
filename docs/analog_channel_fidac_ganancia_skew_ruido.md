# FI-DAC: ganancia, skew y ruido por sub-DAC

Se agregan a `modules/analog_channel/python/fidac.py` tres no idealidades de
cada sub-DAC, con la semántica de `dac.m` del SimulatorTx. Todos los parámetros
son opcionales: con `None` o cero la salida es idéntica a la anterior.

## Qué se agregó

| Efecto | Dónde entra | Modelo |
|---|---|---|
| Ganancia | salida del LPF de cada sub-DAC | se multiplica por `(1 + G[i])`, `G ~ N(0, GAIN_MIS)` |
| Skew | salida del LPF de cada sub-DAC | retardo fraccional de Lagrange de 4 taps, `τ[i] ~ U(0, TIME_SKEW)` puntos finos, `0 ≤ τ < 1` |
| Ruido | entrada del sub-DAC, antes del ZOH | gaussiano, independiente por muestra, desvío `sigma_ruido` |

Funciones nuevas: `retardo_lagrange(y, tau)`, `sortear_ganancias(gain_mis, semilla)`
y `sortear_skews(time_skew, semilla)`. `tidac` y `fidac` reciben `ganancia_*`,
`skew_*`, `sigma_ruido` y `semilla_ruido`.

El retardo de Lagrange calcula los taps para `1 + τ` (tramo central, el más
preciso) y adelanta un punto, así el retardo neto es `τ`.

## Cómo se usa

```python
from fidac import fidac, sortear_ganancias, sortear_skews

G = sortear_ganancias(0.05, semilla=1)      # 8 ganancias de una banda
T = sortear_skews(0.2, semilla=2)           # 8 skews de una banda
y = fidac(x, B_baja, B_alta, orden,
          ganancia_baja=G, ganancia_alta=G, skew_baja=T, skew_alta=T,
          sigma_ruido=1e-3, semilla_ruido=3)   # la banda alta usa semilla + 1
```

Simulación: `python modules/analog_channel/simulations/sim_fidac_ganancia_skew_ruido.py`
(`GAIN_MIS = 0.05`, `TIME_SKEW = 0.2`, `SNR_RUIDO_DB = 50`, `SEMILLA = 1`; la
misma señal de prueba que `sim_fidac.py`). Compara la salida nominal con cada
efecto y con todos juntos, e imprime la SNR respecto del nominal.

## Resultados

SNR respecto de la salida nominal (1024 muestras uniformes en ±0.5, orden 2,
`B = 18.75 GHz`):

| Caso | SNR |
|---|---|
| Ganancia | 26.0 dB |
| Skew | 33.5 dB |
| Ruido | 49.8 dB |
| Todos juntos | 25.1 dB |

El ruido da algo menos de 50 dB porque la SNR de entrada se define contra la
potencia de la señal a la entrada de los sub-DACs, y la salida pasa por filtros.

Verificaciones (fuera del repo):

- Con los parámetros nuevos en `None` o cero, la salida es idéntica (bit a bit) a la del commit `ec1feeb`.
- Prueba del impulso: ganancia y skew de un sub-DAC cambian solo la salida de las muestras que ese sub-DAC convierte.
- Lagrange contra retardo exacto por FFT: error menor que -51 dB para señales hasta 36 GHz (tope de la salida del FI-DAC) y cualquier `τ` en [0, 1).

## Notas

- En `dac.m` el ruido es un único `randn` por bloque, igual para las 24 muestras. Acá es independiente por muestra, como se pidió.
- Falta cuantización y saturación.
