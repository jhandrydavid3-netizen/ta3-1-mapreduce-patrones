"""
Suite maestra de validación para la Actividad TA-3.1 (Patrones MapReduce).

Ejecuta las validaciones y aserciones lógicas (`assert`) de:
1. Patrón Numerical Summarization (media, desviación típica y contraejemplo Combiner).
2. Patrón Inverted Index (construcción de postings, invariancia Combiner y búsqueda).
"""

from __future__ import annotations

import time

from inverted_index import search_and, validate_inverted_index
from numerical_summarization import (
    build_sample_partitions,
    combine_naive_mean,
    map_naive_mean,
    reduce_naive_mean,
    validate_numerical_summarization,
)
from mapreduce_engine import run_mapreduce


def main() -> None:
    t0 = time.perf_counter()

    # 1. Validación Numerical Summarization
    stats_results = validate_numerical_summarization()
    naive_results = run_mapreduce(
        build_sample_partitions(), map_naive_mean, reduce_naive_mean, combine_naive_mean
    )

    # 2. Validación Inverted Index
    inv_index = validate_inverted_index()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print("============================================================")
    print("  REPORTE DE VALIDACIÓN MAPREDUCE (TODAS LAS ASERCIONES OK)")
    print("============================================================")
    print("\n[1] Numerical Summarization (latencia en ms por servicio):")
    for service, res in stats_results.items():
        print(
            f"  - {service:11s}: n={res.count}, suma={res.total_sum:.2f}, "
            f"media={res.mean:.4f}, std_pop={res.std_pop:.4f}, "
            f"std_muestral={res.std_sample:.4f} "
            f"(Combiner ingenuo erróneo={naive_results[service]:.4f})"
        )

    print(f"\n[2] Inverted Index: {len(inv_index)} términos únicos indexados.")
    for term in ("mapreduce", "spark", "hdfs", "disco", "invertido"):
        docs = [f"{p.doc_id}(tf={p.term_freq})" for p in inv_index[term]]
        print(f"  - '{term}': {docs}")

    print(
        f"\n[3] Prueba de consulta AND ('mapreduce' AND 'spark'): "
        f"{search_and(inv_index, ['mapreduce', 'spark'])}"
    )
    print(f"\nTiempo total de validación: {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    main()
