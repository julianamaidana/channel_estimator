# FI-DAC: retardo entre bandas y taps del FIR por peor caso

Se agrega a `modules/analog_channel/python/fidac.py` el retardo entre las dos
bandas, y se mide cuántos taps `L` por kernel necesita el FIR de 16 kernels que
copia al FI-DAC, con muchos sorteos de desajuste y distintos retardos, para
elegir `L` por el peor caso y no por una sola realización.

## Qué es el retardo entre bandas

Es la diferencia de camino analógico entre la banda baja y la banda alta: una
de las dos llega al diplexor más tarde que la otra. Se da en puntos finos de la
grilla de 288 GS/s (1 punto fino = 3.47 ps) y puede ser de cualquier tamaño,
también no entero.

- `retardo_bandas > 0` retrasa la banda alta; `< 0`, la baja.
- Se aplica **después del mezclador y antes del diplexor**: es un efecto del
  camino analógico que sigue a la conversión y a la mezcla. Después del
  mezclador la banda alta ya está subida y se retrasan juntas la envolvente y la
  portadora de 18 GHz, como haría un cable más largo (1 punto fino son 22.5° de
  la portadora). Antes del mezclador solo se retrasaría la banda base y la fase
  de la portadora quedaría igual. Con 0 no se hace nada y la salida es idéntica,
  bit a bit, a la anterior.
- `retardar(y, d)`: la parte entera corre la señal agregando ceros al principio
  (el largo no cambia); la fraccional usa `retardo_lagrange`, la misma de los
  skews.

```python
y = fidac(x, B_baja, B_alta, orden, retardo_bandas=2.5)   # banda alta 2.5 puntos finos tarde
```

## Diferencia con el skew

| | Skew | Retardo entre bandas |
|---|---|---|
| Cuántos valores | uno por sub-DAC (8 por banda) | uno por banda |
| Cómo se sortea | aleatorio, `U(0, time_skew)` | un valor que se elige |
| Tamaño | menor que 1 punto fino | cualquiera, entero o fraccional |
| Dónde entra | salida del filtro de cada sub-DAC | camino analógico, entre el mezclador y el diplexor |

En el simulador de MATLAB este efecto no existe: `combiner*.m` usa `Tskew = 0`,
y `delay.m` y `digital_delay.m` son retardos digitales en muestras.

## Cómo se cuenta L

Igual que en `sim_fidac_taps.py` (método 1), con sus mismas funciones:

- Un impulso en cada una de las 16 posiciones (8 sub-DACs x 2 bandas); manda la
  peor.
- Se cuenta a 72 GS/s desde el arranque del turno (una muestra impar sale en el
  turno de la par anterior).
- `L` es el primer valor para el que la energía de la respuesta que queda afuera
  es menor que el criterio: ENOB 7 (-43.9 dB), 8 bits (-49.9 dB) y 12 bits
  (-74.0 dB).
- Por cada realización se miden una sola vez las 16 respuestas y de ahí sale
  `L` para los tres criterios. Si la cola nunca baja de un criterio, el script
  da error en vez de devolver un `L` falso.

Cada realización sortea los desajustes con semillas distintas para cada banda y
cada efecto, con los valores normales de `todas_las_distorsiones()`: anchos de
banda ±15 %, ganancia 5 % y skew 0.2 puntos finos. **El offset no se incluye**:
con offset la salida a un impulso no vuelve a cero, y el método 1 no sirve (la
cola nunca baja del criterio). Tampoco cambia `L`: el offset se copia con una
constante por kernel, sin taps de más.

## Cómo se corre

```
python modules/analog_channel/simulations/sim_retardo_bandas_taps.py
python modules/analog_channel/simulations/sim_retardo_bandas_taps.py --guardar   # guarda los gráficos en docs/img/analog_channel
```

Parámetros al principio del archivo: `N_SEMILLAS = 50`, `ORDENES = [(2, 2), (4, 4)]`
(orden de los sub-DACs, orden del diplexor). Barridos: a) retardo de -8 a +8
puntos finos en pasos de 2, con ±15 % de ancho de banda; b) desajuste de ancho
de banda de 5, 10, 15, 20 y 30 %, sin retardo; c) lo mismo que a) pero con ±30 %
de ancho de banda, el desajuste más grande de b): el peor caso conjunto. Los tres
usan las mismas semillas, así que a) y c) se comparan punto a punto. Al final el
script imprime el resumen del peor caso conjunto. Tarda unos 12 minutos (11.6 en
la corrida de abajo).

## Resultados

`L` como mediana / percentil 95 / máximo entre las 50 semillas.

**a) Retardo entre bandas** (ancho de banda ±15 %)

| Retardo [pf] | Orden 2/2: ENOB 7 | 8 bits | 12 bits | Orden 4/4: ENOB 7 | 8 bits | 12 bits |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|
| -8 | 10 / 10 / 10 | 12 / 12 / 12 | 14 / 14 / 14 | 16 / 16 / 16 | 18 / 18 / 18 | 23 / 23 / 23 |
| -6 | 10 / 10 / 10 | 11 / 11 / 11 | 14 / 14 / 14 | 16 / 16 / 16 | 17 / 17 / 17 | 22 / 22 / 22 |
| -4 | 9 / 9 / 9 | 11 / 11 / 11 | 13 / 13 / 13 | 15 / 15 / 15 | 17 / 17 / 17 | 22 / 22 / 22 |
| -2 | 9 / 9 / 9 | 10 / 10 / 10 | 13 / 13 / 13 | 15 / 15 / 15 | 16 / 16 / 16 | 21 / 21 / 21 |
| 0 | 9 / 9 / 9 | 10 / 10 / 10 | 12 / 12 / 12 | 14 / 14 / 14 | 16 / 16 / 16 | 21 / 21 / 21 |
| +2 | 10 / 10 / 10 | 10 / 10 / 10 | 12 / 12 / 12 | 14 / 14 / 14 | 16 / 16 / 16 | 21 / 21 / 21 |
| +4 | 10 / 10 / 10 | 11 / 11 / 11 | 13 / 13 / 13 | 15 / 15 / 15 | 17 / 17 / 17 | 21 / 21 / 21 |
| +6 | 11 / 11 / 11 | 11 / 11 / 11 | 13 / 13 / 13 | 15 / 15 / 15 | 17 / 17 / 17 | 22 / 22 / 22 |
| +8 | 11 / 11 / 11 | 12 / 12 / 12 | 14 / 14 / 14 | 16 / 16 / 16 | 18 / 18 / 18 | 22 / 22 / 22 |

**b) Desajuste de ancho de banda** (sin retardo)

| Desajuste | Orden 2/2: ENOB 7 | 8 bits | 12 bits | Orden 4/4: ENOB 7 | 8 bits | 12 bits |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ±5 % | 8 / 9 / 9 | 9 / 9 / 9 | 12 / 12 / 12 | 14 / 14 / 14 | 15 / 15 / 15 | 20 / 20 / 20 |
| ±10 % | 9 / 9 / 9 | 9 / 10 / 10 | 12 / 12 / 12 | 14 / 14 / 14 | 16 / 16 / 16 | 20 / 20 / 20 |
| ±15 % | 9 / 9 / 9 | 10 / 10 / 10 | 12 / 12 / 12 | 14 / 14 / 14 | 16 / 16 / 16 | 21 / 21 / 21 |
| ±20 % | 9 / 9 / 10 | 10 / 10 / 10 | 12 / 12 / 12 | 14 / 14 / 14 | 16 / 16 / 16 | 21 / 22 / 22 |
| ±30 % | 10 / 10 / 10 | 10 / 10 / 10 | 14 / 14 / 14 | 15 / 16 / 16 | 17 / 18 / 18 | 23 / 24 / 24 |

**c) Retardo entre bandas con el peor desajuste de ancho de banda** (±30 %)

| Retardo [pf] | Orden 2/2: ENOB 7 | 8 bits | 12 bits | Orden 4/4: ENOB 7 | 8 bits | 12 bits |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|
| -8 | 11 / 11 / 11 | 12 / 12 / 12 | 14 / 15 / 15 | 17 / 18 / 18 | 19 / 20 / 20 | 25 / 26 / 26 |
| -6 | 10 / 11 / 11 | 12 / 12 / 12 | 14 / 15 / 15 | 16 / 17 / 17 | 18 / 19 / 19 | 24 / 25 / 25 |
| -4 | 10 / 10 / 10 | 11 / 11 / 11 | 14 / 14 / 14 | 16 / 17 / 17 | 18 / 19 / 19 | 24 / 25 / 25 |
| -2 | 10 / 10 / 10 | 11 / 11 / 11 | 14 / 14 / 14 | 15 / 16 / 16 | 17 / 18 / 18 | 23 / 24 / 24 |
| 0 | 10 / 10 / 10 | 10 / 10 / 10 | 14 / 14 / 14 | 15 / 16 / 16 | 17 / 18 / 18 | 23 / 24 / 24 |
| +2 | 10 / 10 / 11 | 11 / 11 / 11 | 14 / 15 / 15 | 15 / 16 / 16 | 17 / 19 / 19 | 23 / 25 / 25 |
| +4 | 11 / 11 / 11 | 11 / 11 / 11 | 15 / 15 / 15 | 16 / 16 / 16 | 18 / 18 / 18 | 24 / 24 / 24 |
| +6 | 11 / 11 / 12 | 12 / 12 / 12 | 15 / 16 / 16 | 15 / 16 / 16 | 18 / 20 / 20 | 24 / 26 / 26 |
| +8 | 12 / 12 / 12 | 12 / 12 / 12 | 16 / 16 / 16 | 17 / 17 / 17 | 19 / 19 / 19 | 25 / 25 / 25 |

### Figuras

Las tres figuras (`L` contra el retardo con ±15 %, `L` contra el desajuste de
ancho de banda y `L` contra el retardo con ±30 %) tienen un gráfico por
criterio, una curva por orden, la mediana como línea y el máximo como marcas. No
se agregan al repo: las genera `--guardar`.

- **L contra el retardo.** La curva tiene forma de valle con el mínimo en retardo
  cero: con ±8 puntos finos (27.8 ps, 2 muestras a 72 GS/s) `L` sube entre 1 y 2
  taps, en los dos órdenes (en el orden 4 con 12 bits, de 21 a 23). Es
  aproximadamente simétrico: retrasar la banda alta o la baja cuesta casi lo
  mismo. La mediana y el máximo coinciden en todos los puntos: con estos
  desajustes, el retardo pesa más que la realización.
- **L contra el desajuste.** Hasta ±20 % casi no se mueve. Con ±30 % sube entre 1
  y 3 taps. La mediana y el máximo se separan en pocos puntos y nunca más de
  1 tap (por ejemplo, orden 4 con 12 bits y ±30 %: mediana 23, máximo 24).
- **L contra el retardo con ±30 %.** Es la figura del primer punto con ±30 % y,
  en línea punteada, las medianas de ±15 % para comparar. La curva sigue la
  misma forma de valle pero queda hasta 1 tap por encima de la punteada en
  ENOB 7 y 8 bits, y entre 0 y 3 taps en 12 bits. Además aparece dispersión entre
  semillas: el máximo queda hasta 2 taps sobre la mediana (orden 4 con 12 bits y
  -8 puntos finos: mediana 25, máximo 26). En el orden 2 se nota una asimetría:
  retrasar la banda alta cuesta más que retrasar la baja (12 bits, mediana 16 con
  +8 y 14 con -8).

### Qué L elegir por el peor caso

El peor caso es el máximo de `L` entre los tres barridos (50 semillas cada punto,
retardos de -8 a +8 puntos finos y desajustes de ancho de banda hasta ±30 %). El
script lo imprime al final:

| Orden | Criterio | L | Dónde aparece |
|---|---|:---:|---|
| 2/2 | ENOB 7 | 12 | c): retardo +6 pf, ±30 % (también +8 pf) |
| 2/2 | 8 bits | 12 | a): retardo -8 pf, ±15 % (y 5 puntos más, entre ellos c) con ±30 % a -8, -6, +6 y +8 pf) |
| 2/2 | 12 bits | 16 | c): retardo +6 pf, ±30 % (también +8 pf) |
| 4/4 | ENOB 7 | 18 | c): retardo -8 pf, ±30 % |
| 4/4 | 8 bits | 20 | c): retardo -8 pf, ±30 % (también +6 pf) |
| 4/4 | 12 bits | 26 | c): retardo -8 pf, ±30 % (también +6 pf) |

Salvo el orden 2 con 8 bits, el peor caso aparece siempre con el desajuste más
grande (±30 %) y el retardo en los extremos del barrido (|retardo| ≥ 6 puntos
finos). Frente a mirar solo el retardo con ±15 % (11 / 12 / 14 en el orden 2 y
16 / 18 / 23 en el 4), el peor caso conjunto agrega entre 0 y 2 taps en el orden
2 y entre 2 y 3 en el 4; en el orden 4 con 12 bits, `L` pasa de 23 a 26. Esos son
los valores a usar si se quiere cubrir el retardo y el desajuste a la vez. Aun
así, lo que más mueve `L` sigue siendo el orden de los filtros y el criterio, no
el retardo ni el desajuste.

## Verificaciones (fuera del repo)

- Con `retardo_bandas = 0` (omitido o `0.0`), la salida de `fidac()` es idéntica,
  bit a bit, a la de `origin/fidac`, con y sin todas las distorsiones.
- Retardo entero (+4 y -4): la banda retrasada es exactamente la misma señal
  corrida 4 puntos.
- Retardo fraccional (2.5): `retardar()` contra un retardo por FFT en una señal
  suave con tonos hasta 35 GHz da un error de -47.4 dB.
- `sim_fidac.py`: las pruebas 2 a 6 pasan igual que antes. La prueba 1 ya
  fallaba en `origin/fidac` (compara `tidac` con un Butterworth IIR de
  `scipy.signal`, y los filtros son ahora FIR de 256 taps); no se tocó.
