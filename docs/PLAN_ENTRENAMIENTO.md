# Plan de entrenamiento y validación: KanjiComparator

**Objetivo del producto:** decidir si el kanji que escribe un estudiante corresponde al kanji objetivo.

Hay dos errores que importan:

| Error | Qué pasa en la app | Métrica |
|---|---|---|
| Rechazar un kanji bien escrito | El estudiante se frustra | **TPR** (tasa de aceptación de positivos) |
| Aceptar un kanji **parecido pero incorrecto** (未 por 末, 土 por 士) | El estudiante aprende mal | **FPR hard** (falsos positivos sobre negativos confusables) |

El FPR contra kanji aleatorios (FPR random) es casi siempre bajo y no debe guiar las decisiones. **La métrica principal es FPR hard a un TPR aceptable.**

---

## 1. Protocolo de validación

### Splits (fijos, `SPLIT_SEED = 42` en `src/kanji_comparator/config.py`)

|  | Kanji de entrenamiento (90%) | Kanji "novel" (10%) |
|---|---|---|
| Escritores train (80%) | **train** | no se usa |
| Escritores val (10%) | **val** | **val_novel** |
| Escritores test (10%) | **test** | **test_novel** |

- Ningún escritor aparece en dos splits, así que medimos generalización a personas nuevas.
- Los kanji *novel* nunca se ven en entrenamiento, ni siquiera como negativos. Con eso medimos si el modelo compara formas o solo memoriza clases. Es lo que necesitamos para soportar kanji fuera de ETL.
- Los pares de val y test son deterministas: cada muestra genera un positivo y un negativo, y el ~50% de los negativos sale de `confusables.json`.

### Reglas

1. **No cambiar** la semilla ni las fracciones de split entre experimentos. Si se cambian, todas las comparaciones anteriores dejan de valer.
2. La selección del modelo (mejor época) y el **umbral** se calculan **solo en val**.
3. `test` y `test_novel` se miran **una vez por fase**, al cerrar la fase, no para iterar.
4. Cada entrenamiento produce `outputs/plots/metrics.json`, que se guarda junto con el checkpoint y se anota en el registro de experimentos (sección 5).
5. Los datos de la app (fase 5) forman un conjunto **app_test** aparte que nunca se usa para entrenar.

### Umbrales

`scripts/train.py` guarda en el checkpoint dos umbrales calculados en val:

- `threshold`: el que maximiza TPR − FPR (Youden), un punto equilibrado.
- `strict_threshold`: mantiene el FPR hard ≤ 5% en val (`--max-fpr-hard`). Es el adecuado para una app de aprendizaje.

`scripts/evaluate.py` usa el primero por defecto y el segundo con `--strict`.

### Objetivos iniciales (revisar tras la fase 1)

| Conjunto | Objetivo |
|---|---|
| test | AUC hard ≥ 0.97; con umbral estricto, TPR ≥ 90% y FPR random ≤ 1% |
| test_novel | AUC ≥ 0.95 (el modelo generaliza a kanji no vistos) |
| app_test | TPR ≥ 90% con FPR hard ≤ 10% sobre escritura real en la app |

---

## 2. Datasets por fase

| Dataset | Uso | Fase | Licencia | Estado en el código |
|---|---|---|---|---|
| **ETL8G + ETL9G** (AIST) | Escritura manuscrita principal (~760k muestras, ~4,160 escritores) | 0–1 | Investigación; uso comercial requiere permiso de AIST | `scripts/prepare_etl.py`, `kanji_comparator/data/etl_dataset.py` |
| **KanjiVG** | Referencias (incluye variantes `-Kaisho`) y confusables visuales | 0 | CC BY-SA 3.0 | Ya en uso (`scripts/render_references.py`) |
| **KRADFILE** (EDRDG) | Confusables por componentes | 0 | CC BY-SA 4.0 | `data/raw/kradfile.gz` (`scripts/download_data.sh`) |
| **Fuentes japonesas** (Google Fonts) | Escritores extra (`--fonts-dir`) y varias referencias por kanji | 0 / 2 | OFL | Como escritores: `scripts/generate_synthetic.py`. Como referencias: pendiente (`render_font_refs.py`) |
| **KanjiVG sintético** (trazos deformados) | Punto de partida mientras no haya ETL y cobertura de los ~6,700 kanji | 0 | CC BY-SA 3.0 | `scripts/generate_synthetic.py` |
| **CASIA-HWDB 1.0–1.2** | Preentrenamiento del encoder | 4 (opcional) | Investigación | Pendiente; se carga con `scripts/train.py --init` |
| **Kuchibue / Nakayosi** (TUAT) | Escritura online, parecida al canvas de la app | 5 | Investigación, con acuerdo | Pendiente |
| **Datos propios de la app** | Validación final y calibración | 5 | Propios (con consentimiento) | Pendiente |

> **Licencias:** ETL es gratuito **solo para investigación (no comercial)**, y CASIA y TUAT también son de investigación. Para un producto comercial, la base debe ser KanjiVG sintético, las fuentes y los datos propios de la app; ETL sirve para medir y comparar mientras se aclara la licencia. Pedir los permisos en la fase 0, porque tardan.
>
> **Disponibilidad:** en diciembre de 2026 la web de ETL (etlcdb.db.aist.go.jp) no respondía y no hay mirrors oficiales. Mientras tanto se trabaja con la caché sintética.

---

## 3. Fases

### Fase 0: Preparación de datos (semana 1)

**Tareas**
1. Pedir ETL8G y ETL9G en http://etlcdb.db.aist.go.jp/ (formulario de registro).
2. Descargar KanjiVG y KRADFILE: `bash scripts/download_data.sh` (deja todo en `data/raw/`).
3. Iniciar en paralelo las solicitudes de CASIA-HWDB y Kuchibue/Nakayosi, si se van a usar.
4. Generar las cachés:
   ```bash
   python scripts/render_references.py         # referencias: data/raw/kanjivg/ -> data/processed/references/kanjivg/
   python scripts/generate_synthetic.py --fonts-dir data/raw/fonts   # siempre disponible
   python scripts/prepare_etl.py --etl-root /ruta/etlcdb              # cuando haya ETL (por defecto data/raw/etlcdb/)
   ```
   Para una prueba rápida: `--max-chars 200` (sintético) o `--max-files 1` (ETL).

**Validación de los datos (checklist)**
- [ ] `preview.png` de cada caché: cada muestra aparece junto a su referencia, en negro sobre blanco, centrada, y el carácter coincide.
- [ ] Sintético: ver un mismo kanji en varios escritores; debe haber variedad, pero 未/末 y 土/士 deben seguir distinguiéndose.
- [ ] Escritores: ~160 en ETL8G y ~4,000 en ETL9G. Si sale 1 escritor por fuente, el campo *sheet number* no identifica al escritor y hay que corregir `kanji_comparator/data/etl.py` antes de seguir.
- [ ] Cobertura: más del 95% de las clases ETL deben tener referencia KanjiVG.
- [ ] Confusables: revisar a mano 20 ejemplos (未→末, 土→士, 己→已, ぬ→め).
- [ ] Copiar `data/processed/etl/` y/o `data/processed/synth/` a Drive (`MyDrive/kanji-dataset/etl/`, `.../synth/`) para Colab.

**Entregable:** caché `etl/` validada.

### Fase 1: Línea base (semanas 1–2)

| Exp | Configuración |
|---|---|
| E1 | `scripts/train.py --dataset cache --hard-negative-ratio 0` (solo negativos aleatorios, equivale al entrenamiento actual) |
| E2 | `scripts/train.py --dataset cache` (50% negativos difíciles) |
| E0 | Modelo actual: `scripts/analyze_roc.py --model outputs/checkpoints/kanji_model.pt --dataset cache --split test` (referencia; usa otro preprocesado, así que es solo orientativo) |

Mientras no haya ETL, E1 y E2 se hacen sobre la caché sintética. Cuando llegue ETL se repiten con ETL y con ETL + sintético (`--data-dir data/processed/etl data/processed/synth`).

**Pregunta que responde:** ¿cuánto bajan los negativos difíciles el FPR hard sin perder TPR?

**Entregable:** tabla de E0/E1/E2 en val, test y test_novel. Con ella se ajustan los objetivos de la sección 1.

### Fase 2: Referencias y aumentación (semanas 2–3)

**Tareas**
1. `render_font_refs.py`: renderizar cada kanji con 4–6 fuentes (Noto Sans JP, Noto Serif JP, Klee One, Zen Kurenaido, Kosugi Maru) en `data/processed/references/<fuente>/` y añadirlas a `REFERENCE_DIRS`. En train se elige una variante al azar; en eval siempre la referencia KanjiVG.
2. Aumentación de trazo: dilatar y erosionar (grosor), distorsión elástica y adelgazamiento aleatorio.
3. Prueba A/B de normalización de grosor (esqueletizar y dilatar a grosor fijo) en `kanji_comparator/preprocess.py`.

| Exp | Cambio respecto a la mejor de fase 1 |
|---|---|
| E3 | + referencias de fuentes |
| E4 | + aumentación de trazo |
| E5 | + normalización de grosor |

### Fase 3: Modelo y función de pérdida (semanas 3–5)

1. **Encoder:** pasar a una CNN con BatchNorm de 4 bloques o a ResNet-18 de 1 canal. Probar entradas de 96×96 para kanji con muchos trazos (鬱, 鑑).
2. **Pérdida:**
   - E6: contrastiva actual con el nuevo encoder.
   - E7: preentrenar como clasificador con ArcFace/CosFace sobre las ~3,000 clases ETL y luego afinar con pares. Suele dar embeddings mucho más separados.
   - E8: triplet loss con minado batch-hard.
3. **Minado de negativos con embeddings:** cada N épocas, buscar para cada kanji sus vecinos más cercanos según el modelo y añadirlos a los confusables de esa ronda.
4. Elegir la mejor época por **AUC hard en val** (hoy se usa el AUC global; cambiarlo en `scripts/train.py` si E2 confirma que ambos divergen).

### Fase 4: Cobertura (semanas 5–6)

1. Medir la cobertura de los kanji jōyō (2,136) y JLPT en ETL con KANJIDIC2. Los que falten se cubren con KanjiVG sintético.
2. Si **test_novel** queda claramente por debajo de **test**, el modelo memoriza clases. En ese caso, más datos sintéticos y preentrenamiento con CASIA (`--init`).
3. E9: preentrenamiento CASIA (solo caracteres con el mismo codepoint y la misma forma en japonés) + fine-tuning ETL.

### Fase 5: Validación con datos reales (semanas 6–8)

1. **Recolección:** 30–50 personas (estudiantes y nativos) escriben en la app unos 100 kanji elegidos (frecuentes y de pares confusables). Además, cada una escribe a propósito el kanji confusable cuando se le pide el correcto, para tener negativos difíciles reales.
2. Si la app captura trazos y la recolección se retrasa, usar Kuchibue/Nakayosi renderizados con el mismo grosor y suavizado que el canvas como sustituto.
3. **Calibración:** calcular el umbral sobre app_val (la mitad de los escritores) y reportar en app_test (la otra mitad). Evaluar un umbral global frente a umbrales por nivel o por kanji con muchos confusables.
4. Si el desempeño en app_test es muy inferior al de test, la diferencia de dominio es real. Entonces se afinan los modelos con una parte de los datos de la app, manteniendo app_test aparte.

### Fase 6: Salida a producción y monitoreo

1. Exportar (TorchScript, ONNX o Core ML) y medir la latencia en el dispositivo objetivo.
2. Registrar (con consentimiento) las distancias y decisiones para detectar deriva y recalibrar.
3. Reentrenar periódicamente con los nuevos datos etiquetados.

---

## 4. Calendario resumido

| Semana | Fase | Hito |
|---|---|---|
| 1 | 0 | Caché ETL validada y permisos solicitados |
| 1–2 | 1 | Línea base E0–E2 y objetivos ajustados |
| 2–3 | 2 | Mejor configuración de datos (E3–E5) |
| 3–5 | 3 | Mejor modelo y pérdida (E6–E8) |
| 5–6 | 4 | Cobertura jōyō y test_novel aceptable |
| 6–8 | 5 | Umbral calibrado con datos reales de la app |

---

## 5. Registro de experimentos

| ID | Fecha | Datos | Cambio | val AUC hard | test FPR hard (estricto) | test TPR (estricto) | test_novel AUC | Notas |
|---|---|---|---|---|---|---|---|---|
| E0 | | legacy | modelo actual | | | | | |
| E1 | | ETL8G+9G | hard ratio 0 | | | | | |
| E2 | | ETL8G+9G | hard ratio 0.5 | | | | | |
| S1 | 2026-12-20 | sintético 40 escritores, 6.703 caracteres | 64 px, todos los caracteres de KanjiVG | 0.951 | 0.051 | 0.681 | 0.977 | FPR hard: kanji 0.16, kana 0.56. Los fallos vienen de pares idénticos tras normalizar (ぃ/い, へ/ヘ), dakuten y kanji densos |
| S2 | | sintético 40 escritores, kanji + kana (6.537) | 96 px; equivalentes fuera de los negativos | | | | | |

---

## 6. Comandos de referencia

```bash
# Preparar datos
bash scripts/download_data.sh                                     # → data/raw/kanjivg/, data/raw/kradfile.gz
python scripts/render_references.py                              # → data/processed/references/kanjivg/
python scripts/generate_synthetic.py --fonts-dir data/raw/fonts  # → data/processed/synth/
python scripts/prepare_etl.py --etl-root /ruta/etlcdb            # → data/processed/etl/

# Entrenar (por defecto usa todas las cachés que existan: etl/, synth/)
python scripts/train.py --dataset cache                          # → outputs/checkpoints/kanji_model_etl.pt + outputs/plots/metrics.json
python scripts/train.py --dataset cache --data-dir data/processed/synth
python scripts/train.py --dataset cache --hard-negative-ratio 0  # ablación
python scripts/train.py --dataset cache --init otro_modelo.pt    # fine-tuning desde un preentrenamiento

# Analizar un split (usa las cachés guardadas en el checkpoint)
python scripts/analyze_roc.py --model outputs/checkpoints/kanji_model_etl.pt --dataset cache --split test_novel

# Comparar dos imágenes
python scripts/evaluate.py --img1 ref.png --img2 escrito.png --model outputs/checkpoints/kanji_model_etl.pt --strict --debug
```

---

## 7. Riesgos y temas abiertos

- **ID de escritor:** se toma del *sheet number* de ETL. Hay que verificarlo con el conteo que imprime `scripts/prepare_etl.py`.
- **Dominio:** ETL son escaneos en papel de los años 80 y el sintético sale de los mismos trazos de KanjiVG que las referencias; la app recibe trazos en pantalla. Las métricas sobre datos sintéticos serán optimistas: solo los datos reales (ETL o app) dicen cuánto vale el modelo. La fase 5 mide esta diferencia.
- **Tamaño relativo:** la normalización recorta y centra cada glifo, así que se pierde el tamaño (ゃ/や, ロ/口). Esos pares, y los que se escriben igual a mano (へ/ヘ, カ/力, ー/一 ...), están en `kanji_comparator/data/charset.py` como equivalentes: nunca son negativos entre sí, así que el modelo acepta uno por otro. Si la app necesita distinguir kana pequeños, el tamaño tiene que venir de la app (tamaño del trazo respecto a la casilla).
- **Conjunto de caracteres:** solo kanji (JIS X 0208 + 𠮟塡剝頰々) y kana; latinas, números, puntuación y radicales sueltos quedan fuera (`kanji_comparator/data/charset.py`, `--chars-file` para acotar más).
- **Resolución:** 64×64 perdía los kanji densos (濃, 闊, 醍) y los dakuten; desde S2 se usa 96×96 (`IMG_SIZE` en `kanji_comparator/config.py`; las cachés y las referencias se regeneran al cambiarlo).
- **Orden de trazos:** este modelo solo compara la forma final. Si la app quiere validar el orden de trazos, eso requiere los datos online (KanjiVG + Kuchibue/Nakayosi) y es un proyecto aparte.
