# 🛒 Predicción de compras y conversiones en un e-commerce (Google Merchandise Store)

Proyecto individual de Machine Learning del Bootcamp de Data Science (Bilbao).

Con los datos de visitas a la tienda online oficial de merchandising de Google, el proyecto responde a dos preguntas de negocio:

1. **¿Va a comprar esta visita?** → Clasificación por sesión.
2. **¿Cuántas conversiones tendremos la próxima semana?** → Previsión de conversiones diarias a 7 días.

---

## 📊 Datos

|                      |                                                            |
| -------------------- | ---------------------------------------------------------- |
| **Fuente**     | Datos de Google Analytics de la Google Merchandise Store   |
| **Archivo**    | `Datos_corregidos_google.csv`                            |
| **Periodo**    | 01-08-2016 → 01-08-2017 (366 días, sin huecos)           |
| **Tamaño**    | 903.653 sesiones × 21 columnas (902.755 tras la limpieza) |
| **Unidad**     | 1 fila = 1 visita (sesión) de un usuario                  |
| **Objetivo A** | `compra` = 1 si la sesión tiene `transacciones > 0`   |
| **Objetivo B** | Conversiones diarias = nº de sesiones con compra por día |

**Variables principales:** canal, fuente, medio, campaña, dispositivo, país, nº de visita del usuario, páginas vistas, hits, duración, páginas de producto, eventos de interacción, rebote, transacciones e ingresos.

⚠️ **Datos muy desbalanceados:** solo el **1,28 %** de las visitas terminan en compra. Por eso no se usa `accuracy`, sino **PR-AUC**, **ROC-AUC** y **Recall@5 %**.

---

## 🧹 Limpieza

- Fecha convertida a `datetime`. `visitor_id` se lee como texto para no perder precisión.
- Se eliminan **898 sesiones duplicadas**: son sesiones que cruzan la medianoche y aparecen en dos días.
- Los **países y fuentes con menos del 1 % de las visitas** se agrupan en `"Otros"`. Así `pais` pasa de 222 categorías a 22 y `fuente` de 275 a unas pocas.
- `campana` se simplifica a una variable binaria: `tiene_campana`.
- Se detectan **37 compras sin ingresos**, posiblemente cupones del 100 % o fallos de medición.

---

## 🅰️ Parte A: ¿Comprará esta visita?

### Feature engineering

- **Tiempo:** `hora` (a partir del timestamp de `visit_id`), `dia_semana` y `es_finde`.
- **Ratios de comportamiento:** % de páginas de producto, eventos por página y segundos por página.

### Tres conjuntos de variables

| Modelo      | Qué usa                                                                                                                   | ¿Cuándo se puede usar?                        |
| ----------- | -------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| **A** | Solo lo que se sabe **al llegar** el usuario: canal, fuente, país, dispositivo, hora, día, nº de visita, campaña | En tiempo real, en el segundo 0                 |
| **B** | A + todo el comportamiento de la sesión                                                                                   | ❌ Descartado por **fuga de datos**       |
| **C** | A + `rebote`, `paginas_producto` y `eventos_interaccion`                                                             | Durante o al final de la sesión (fuga parcial) |

**¿Por qué se descarta B?** Sus métricas eran casi perfectas (ROC-AUC 0,99), pero no por un buen motivo. Los compradores ven de mediana **23 páginas** y los no compradores **1**, porque para comprar *hay que pasar* por el carrito, la dirección y el pago. Tener muchas `paginas_vistas` es una **consecuencia** de comprar, no algo que permita predecirlo.

### Validación

**Split temporal**, sin mezclar al azar:

| Bloque      | Periodo              | Sesiones | Tasa de compra |
| ----------- | -------------------- | -------- | -------------- |
| Train       | Ago 2016 – Mar 2017 | 632.648  | 1,18 %         |
| Validación | Abr – May 2017      | 132.343  | 1,54 %         |
| Test        | Jun – Ago 2017      | 137.764  | 1,46 %         |

Se quita la variable `mes`, porque los meses de validación y test no aparecen en train.

### Modelos

- **Baseline:** Regresión Logística en un `Pipeline` (One-Hot, `log1p`, `StandardScaler`).
- **LightGBM:** con early stopping sobre el PR-AUC de validación y búsqueda de hiperparámetros (`num_leaves` × `min_child_samples`).
- **Umbral de decisión:** el que maximiza el F1, elegido en **validación** (no en test).

### Resultados en validación

| Modelo                   | ROC-AUC   | PR-AUC    | Recall@5 % |
| ------------------------ | --------- | --------- | ---------- |
| A – Logística          | 0,871     | 0,080     | 32,0 %     |
| A – LightGBM            | 0,878     | 0,086     | 34,2 %     |
| C – Logística          | 0,959     | 0,287     | 67,8 %     |
| C – LightGBM            | 0,964     | 0,317     | 72,4 %     |
| *B – LightGBM (fuga)* | *0,990* | *0,551* | *96,2 %* |

### ✅ Resultados finales en test (LightGBM, `num_leaves=15`, `min_child_samples=100`)

| Métrica       | Modelo A (umbral 0,042)         | Modelo C (umbral 0,136)        |
| -------------- | ------------------------------- | ------------------------------ |
| PR-AUC         | 0,085 (**5,8×** el azar) | 0,322 (**22×** el azar) |
| ROC-AUC        | 0,881                           | 0,964                          |
| Recall@5 %     | 34,3 %                          | 75,7 %                         |
| Recall         | 40,8 % (821 / 2.012)            | 58,3 % (1.172 / 2.012)         |
| Precision      | 9,7 %                           | 29,3 %                         |
| Falsas alarmas | 7.641                           | 2.832                          |

**Conclusiones**

- **Sin sobreajuste:** el PR-AUC de test es prácticamente igual al de validación (A: 0,0858 → 0,0853; C: 0,3231 → 0,3222).
- **El Modelo A** es el único **sin fuga de datos**. Sirve para decisiones en tiempo real, como campañas, pujas o personalización. Fijándose solo en el 5 % de visitas con más probabilidad, recoge 1 de cada 3 compras.
- **El Modelo C** funciona mejor, pero su ventaja está **inflada**: `eventos_interaccion` (52 % de la importancia) y `rebote` solo se conocen cuando la sesión ya está avanzada o ha terminado. Ningún comprador tiene `rebote = 1`. Hay que leerlo como **propensión a comprar durante la sesión**, no como una predicción previa a la compra.

---

## 🅱️ Parte B: ¿Cuántas conversiones tendremos?

**Objetivo:** predecir las **conversiones diarias** (sesiones con compra) con **7 días de antelación**. Hay ≈32 conversiones al día de media, con muchas menos en fin de semana (≈15-18 frente a ≈37 entre semana).

### Preparación

- En las sesiones duplicadas se conserva la fila **que tiene la compra**, de modo que se recuperan ~20 conversiones.
- Se imputa el 03-08-2016, un día con 0 conversiones por un fallo de medición.
- Todas las variables usan datos con **7 días o más de antigüedad**. Se comprobó expresamente que no hay fuga de datos.
- Split temporal: train hasta marzo, validación en abril-mayo y test en junio-julio de 2017 (62 días).

### Modelo final

**Perfil medio por día de la semana × (nivel de los últimos 28 días / nivel histórico)^0,5**, con **intervalos de predicción empíricos** separados para laborables y fines de semana.

### ✅ Resultados en test

| Modelo                                   | MAE            | WAPE            | Sesgo           |
| ---------------------------------------- | -------------- | --------------- | --------------- |
| Perfil semanal puro                      | 6,65           | 0,204           | -1,29           |
| **Modelo final (perfil × nivel)** | **7,04** | **0,216** | **-1,50** |
| Media de las últimas 4 semanas          | 8,12           | 0,249           | -2,05           |
| Mismo día de la semana pasada           | 10,13          | 0,311           | -1,45           |

- Error **un 14 % menor** que la media de 4 semanas y **un 31 % menor** que repetir la semana pasada.
- La diferencia con el perfil semanal puro (0,4 de MAE) no es relevante con 62 días. El modelo final se eligió **antes** de ver el test.
- Los **intervalos** cubren el 76 % de los días (nominal 80 %) y el 94 % (nominal 90 %).
- **Regresión de Poisson y LightGBM no mejoraron** en validación (MAE 9,10 y 8,85 frente a 7,79). Con ~200 filas de entrenamiento, los lags aportan más ruido que señal.

### 🔮 Proyección: semana del 2 al 8 de agosto de 2017

- **Total esperado: ≈231 conversiones** (intervalo del 80 %: 199-270; del 90 %: 189-281).
- Lunes y martes ≈41, de miércoles a viernes ≈37-39, fin de semana ≈16-19.

### Lo que ningún modelo puede anticipar

- **Campañas:** los días 1-3 de mayo, 12 de junio y 13 de julio superan las 60 conversiones. El tráfico es normal y lo que se dispara es la tasa de conversión.
- **Festivos:** el 4 de julio hubo 7 conversiones y el modelo esperaba ≈38.

---

## ⚠️ Limitaciones

- **Solo hay un año de datos:** Navidad aparece una vez y no se puede validar.
- La lista de categorías frecuentes (`agrupar_raras`) se calcula sobre todo el dataset. Lo estricto sería calcularla solo con train.
- En LightGBM, `hora` y `dia_semana` se tratan como números, de modo que las 23 h y las 0 h quedan "lejos" entre sí.
- El umbral por F1 genera muchas falsas alarmas en el Modelo A. Si la acción es cara (por ejemplo, un cupón), conviene usar un umbral más alto o el top 5 %.
- El intervalo del total semanal supone días independientes, por lo que probablemente es algo estrecho.

## ➡️ Mejoras futuras

- Añadir **festivos** y un **calendario de campañas** a la previsión diaria.
- Conseguir **más años de datos** para modelar la estacionalidad anual.
- Comprobar si `eventos_interaccion` incluye clics del proceso de compra.
- Revisar las 37 compras sin ingresos.

---

## 🗂️ Estructura del repositorio

```
├── README.md
└── src/
    ├── data/            # datos (train.csv, test.csv)
    ├── notebooks/       # notebooks de trabajo (2_machine_learning_haizea.ipynb)
    ├── utils/           # funciones auxiliares
    ├── model/
    │   └── production/  # modelo final
    ├── docs/
    └── memoria.ipynb    # memoria técnica del proyecto
```

## ⚙️ Cómo ejecutarlo

Python 3.11

```bash
pip install pandas numpy matplotlib scikit-learn lightgbm
```

Coloca `Datos_corregidos_google.csv` en la misma carpeta que el notebook (o ajusta la ruta en `pd.read_csv`) y ejecuta las celdas en orden.

## 🛠️ Tecnologías

`pandas` · `numpy` · `matplotlib` · `scikit-learn` · `LightGBM`

---

**Autora:** Haizea · Bootcamp de Data Science, Bilbao
