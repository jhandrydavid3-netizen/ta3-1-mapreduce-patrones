# Actividad TA-3.1: Patrones Analíticos Avanzados en MapReduce

Repositorio oficial de implementación y validación empírica para la asignatura **Prácticas y Herramientas de Big Data** — Escuela de Ciencias de la Computación, **Universidad Internacional del Ecuador (UIDE)**.

## Estructura del Repositorio

- `mapreduce_engine.py`: Motor educativo MapReduce multi-partición que simula `Map`, `Combiner` local opcional por partición, `Shuffle & Sort` y `Reduce`.
- `numerical_summarization.py`: Implementación del patrón **Numerical Summarization** usando el vector de estado asociativo `(clave, (suma_parcial, suma_cuadrados_parcial, conteo_parcial))` para media y desviación típica, además del vector `(clave, (suma_parcial, conteo_parcial))` y un contraejemplo formal que demuestra por qué una media ingenua en el `Combiner` viola la propiedad asociativa.
- `inverted_index.py`: Implementación del patrón **Inverted Index** sobre un corpus de documentos textuales, con tokenización, limpieza de *stopwords*, emisión de pares `(término, (doc_id, 1))`, consolidación en `Combiner`, generación de listas de *postings* en `Reduce` y soporte de consultas booleanas `AND`.
- `run_all_validations.py`: Script maestro que ejecuta todas las pruebas y aserciones lógicas (`assert`) certificando coincidencia exacta contra la verdad terreno secuencial.

## Requisitos y Ejecución

Requiere únicamente Python 3.10+ (sin dependencias externas).

```bash
# Ejecutar validación completa con todas las aserciones
python run_all_validations.py

# O ejecutar cada patrón por separado
python numerical_summarization.py
python inverted_index.py
```

Si todas las aserciones (`assert`) pasan, los scripts imprimen el resumen de métricas validadas y finalizan con código de salida `0`.

## Fundamento Teórico

- **Propiedad Asociativa en Resumen Numérico:** La media aritmética no es asociativa sobre particiones de cardinalidad desigual. Al emitir el estado suficiente $(S, S_2, N) = (\sum x_i, \sum x_i^2, n)$, la operación de combinación es suma vectorial componente a componente, completamente asociativa y conmutativa.
- **Índice Invertido:** Transforma pares `(doc_id, texto)` en listas de *postings* ordenadas `(término, [(doc_id, tf), ...])`.
- **Transición a Apache Spark:** Fundamentada en Zaharia et al. (2012), donde los RDDs en memoria distribuida y la tolerancia a fallos por linaje eliminan las escrituras intermedias a disco local/HDFS y la serialización repetitiva entre etapas.
