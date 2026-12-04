# Athletic XI Predictor

Predice el once titular del Athletic Club en el próximo partido usando solo información
publicada **antes** del encuentro: alineaciones anteriores, convocatorias, partes médicos y
calendario de la web oficial del club, más el contexto de LaLiga de Football-Data.

**Resultado:** en un backtest walk-forward sobre los 7 partidos oficiales de la temporada 2026-27
con once conocido, acierta de media **7,86 de los 11 titulares** (11 partidos contando amistosos:
6,82). Con tan pocos partidos es una cifra orientativa, no una precisión garantizada.

![XI predicho](docs/xi_predicho.png)

## Pipeline

```
web oficial (Playwright + requests) ─┐
                                     ├─ collect_history.py ──────────┐
Football-Data SP1.csv ───────────────┴─ collect_opponent_context.py ─┤
                                                                     ├─ prepare_model_dataset.py
                                                                     ├─ train_model.py   (backtest + predicción)
                                                                     └─ visualize_prediction.py (PNG y SVG)
```

1. **`collect_history.py`** abre el calendario, la plantilla y las alineaciones con Chromium
   (Playwright) y lee la hemeroteca oficial con `requests` y una caché en disco. De las noticias
   extrae convocatorias y partes médicos. Valida cada partido y guarda los avisos de parseo.
2. **`collect_opponent_context.py`** descarga el CSV de LaLiga de Football-Data y calcula, solo con
   partidos anteriores, clasificación, puntos por partido, forma, goles, tiros, descanso y un Elo
   secuencial de cada equipo.
3. **`prepare_model_dataset.py`** construye una fila por jugador y partido (1.305 filas, 48 partidos)
   con su historial de titularidades y minutos, convocatorias, partes médicos y el contexto del rival.
4. **`train_model.py`** entrena una regresión logística (`class_weight="balanced"`, `C=0.05`)
   con pesos que priman los partidos recientes y restan peso a los amistosos. La puntuación final
   combina un 40 % de probabilidad del modelo con un 60 % de **continuidad** (titular en el último
   partido oficial y porcentaje de titularidades con el entrenador actual). Elige el once con cupos
   por puesto (1 portero, 4 defensas, 3 medios, 3 delanteros) y, si la convocatoria ya está publicada, descarta a quien no esté en ella.
5. **`visualize_prediction.py`** dibuja el once en un campo 4-3-3, con cada jugador en su puesto
   más probable.

`python run_pipeline.py --refresh` ejecuta los cinco pasos en orden.

## Sin fuga de información

Para un partido en la fecha D:

- Football-Data se filtra con `Date < D`;
- solo cuentan los partes médicos publicados antes de D;
- solo cuentan las convocatorias anteriores, o la del propio partido si ya está publicada;
- titularidades y minutos solo miran partidos anteriores;
- el backtest entrena cada partido solo con los partidos previos (walk-forward).

Un partido suspendido conserva la decisión del entrenador y la carga física hasta la suspensión.
El Rayo-Athletic del 10/10/2026 se registra con 25 minutos para los titulares
(`known_exceptions.py`, con la URL oficial como fuente).

## Resultados

Backtest walk-forward de `train_model.py` ([`docs/backtest_metrics.csv`](docs/backtest_metrics.csv)):

| Partido | Fecha | Tipo | Aciertos |
|---|---|---|---:|
| Burgos CF | 01/08/2026 | amistoso | 5/11 |
| Olympique Marseille | 09/08/2026 | amistoso | 6/11 |
| Atalanta BC | 14/08/2026 | amistoso | 5/11 |
| Sevilla FC | 22/08/2026 | liga | 9/11 |
| FC Barcelona | 27/08/2026 | liga | 6/11 |
| RC Celta | 30/08/2026 | liga | 5/11 |
| Atlético de Madrid | 05/09/2026 | liga | 9/11 |
| Elche CF | 12/09/2026 | liga | 10/11 |
| Deportivo Alavés | 19/09/2026 | liga | 7/11 |
| Real Sociedad | 02/10/2026 | amistoso | 4/11 |
| Rayo Vallecano | 10/10/2026 | liga | 9/11 |

Comparación en los 7 partidos oficiales, cambiando solo el peso de cada parte:

| Puntuación | Aciertos medios |
|---|---:|
| Solo modelo | 7,43 / 11 |
| Solo continuidad | 7,86 / 11 |
| 40 % modelo + 60 % continuidad | 7,86 / 11 |

Con esta muestra, **la continuidad sola acierta lo mismo que la combinación**: el modelo todavía
no aporta aciertos por encima de la jerarquía del entrenador. Se mantiene porque ordena mejor a los
suplentes y porque podrá aportar más cuando haya más partidos.

El contexto del rival se recopila pero no entra en el modelo. Al activarlo, los aciertos no cambian
(7,86) y el Brier del modelo empeora de 0,170 a 0,206. `train_model.py` no lo activa por debajo
de 15 partidos oficiales con once conocido.

## Instalación

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m playwright install chromium
```

## Uso

```powershell
python run_pipeline.py --refresh       # descarga, prepara, entrena y pinta
python visualize_prediction.py --no-open   # solo vuelve a pintar la última predicción
python test_parsers.py                 # 5 tests de los parsers, sin red
```

### Estado manual de jugadores (opcional)

`data/input/player_status_overrides.csv` permite añadir información fiable más reciente que la web
oficial. Hay un ejemplo en `player_status_overrides.example.csv`.

| Estado | Efecto |
|---|---|
| `out`, `injured`, `suspended`, `unavailable` | Fuera del once |
| `doubt`, `doubtful` | Penalización fuerte |
| `limited` | Penalización moderada |
| `returning` | Penalización pequeña |
| `available`, `fit`, `training` | Disponible |

## Salidas

| Fichero | Contenido |
|---|---|
| `data/model/dataset_modelo.csv` | Una fila por jugador y partido |
| `data/model/backtest_metrics.csv` | Aciertos, Jaccard, Brier y log loss por partido |
| `data/model/backtest_predictions.csv` | Predicción histórica jugador a jugador |
| `data/model/next_match_prediction.csv` | Ranking y once del próximo partido |
| `data/model/model_metrics.json` | Resumen del modelo y de las variables activas |
| `data/model/xi_predicho.png` / `.svg` | El once dibujado |

`final_score` ordena a los jugadores: no es una probabilidad calibrada. La métrica principal es
cuántos de los 11 titulares reales acierta la predicción.

## Datos

El repositorio no incluye `data/`: son páginas descargadas de la web oficial del club y tablas
derivadas de ellas, incluidos los partes médicos. Se regeneran con `run_pipeline.py --refresh`.
`docs/` guarda la salida de la ejecución del 16/10/2026: el backtest, las métricas y el once
predicho para el Valencia CF - Athletic Club del 17/10/2026.

## Límites

- 7 partidos oficiales son muy pocos para comparar modelos con seguridad.
- Los parsers dependen del HTML de la web oficial: si cambia, hay que ajustarlos.
- No conoce lesiones ni decisiones que no se hayan publicado antes del partido.

## Licencia

Código bajo licencia MIT. Ver [LICENSE](LICENSE). Este proyecto no tiene relación con el Athletic Club.
