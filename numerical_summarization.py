"""
Patrón Numerical Summarization en MapReduce: Media y Desviación Típica Asociativas.

Implementa el cálculo distribuido de media aritmética y desviación típica
preservando la propiedad asociativa mediante el vector de estado suficiente:
    (clave, (suma_parcial, suma_cuadrados_parcial, conteo_parcial))
y su versión base para la media:
    (clave, (suma_parcial, conteo_parcial))

Incluye aserciones lógicas (`assert`) que validan:
1. Coincidencia exacta con la verdad terreno secuencial (con y sin Combiner).
2. Falla formal de la propiedad asociativa cuando se intenta aplicar una media
   ingenua dentro de un Combiner sobre particiones desbalanceadas.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from mapreduce_engine import run_mapreduce

StateMean = Tuple[float, int]              # (suma_parcial, conteo_parcial)
StateStats = Tuple[float, float, int]      # (suma_parcial, suma_cuadrados_parcial, conteo_parcial)


@dataclass(frozen=True)
class SummaryResult:
    """Resultado estadístico consolidado por clave."""

    count: int
    total_sum: float
    mean: float
    std_pop: float
    std_sample: float


# ---------------------------------------------------------------------------
# 1. Patrón asociativo completo: Media y Desviación Típica
# ---------------------------------------------------------------------------

def map_stats(record_id: str, payload: Tuple[str, float]) -> Iterable[Tuple[str, StateStats]]:
    """Emite el vector suficiente inicial (x, x^2, 1) por cada clave de grupo."""
    group_key, value = payload
    yield group_key, (float(value), float(value) ** 2, 1)


def combine_stats(group_key: str, states: List[StateStats]) -> Iterable[Tuple[str, StateStats]]:
    """Combina estados parciales de forma asociativa y conmutativa mediante suma vectorial."""
    sum_x = sum(s[0] for s in states)
    sum_x2 = sum(s[1] for s in states)
    count = sum(s[2] for s in states)
    yield group_key, (sum_x, sum_x2, count)


def reduce_stats(group_key: str, states: List[StateStats]) -> Iterable[Tuple[str, SummaryResult]]:
    """Agrega los vectores parciales y calcula media y desviaciones típicas finales."""
    total_sum = sum(s[0] for s in states)
    total_sum_sq = sum(s[1] for s in states)
    total_count = sum(s[2] for s in states)

    mean = total_sum / total_count
    # Varianza poblacional usando la identidad algebraica E[X^2] - (E[X])^2
    # con recorte a 0.0 para evitar negativos mínimos por error de punto flotante
    var_pop = max(0.0, (total_sum_sq / total_count) - (mean ** 2))
    std_pop = math.sqrt(var_pop)

    if total_count > 1:
        var_sample = max(0.0, (total_sum_sq - (total_sum ** 2) / total_count) / (total_count - 1))
        std_sample = math.sqrt(var_sample)
    else:
        std_sample = 0.0

    yield group_key, SummaryResult(
        count=total_count,
        total_sum=total_sum,
        mean=mean,
        std_pop=std_pop,
        std_sample=std_sample,
    )


# ---------------------------------------------------------------------------
# 2. Vector básico para Media: (clave, (suma_parcial, conteo_parcial))
# ---------------------------------------------------------------------------

def map_mean_state(record_id: str, payload: Tuple[str, float]) -> Iterable[Tuple[str, StateMean]]:
    """Emite el vector de estado (suma_parcial, conteo_parcial) = (x, 1)."""
    group_key, value = payload
    yield group_key, (float(value), 1)


def combine_mean_state(group_key: str, states: List[StateMean]) -> Iterable[Tuple[str, StateMean]]:
    """Suma componente a componente los vectores (suma_parcial, conteo_parcial)."""
    yield group_key, (sum(s[0] for s in states), sum(s[1] for s in states))


def reduce_mean_state(group_key: str, states: List[StateMean]) -> Iterable[Tuple[str, float]]:
    """Calcula la media global dividiendo la suma total entre el conteo total."""
    total_sum = sum(s[0] for s in states)
    total_count = sum(s[1] for s in states)
    yield group_key, total_sum / total_count


# ---------------------------------------------------------------------------
# 3. Contraejemplo formal: Media ingenua en Combiner (NO asociativa)
# ---------------------------------------------------------------------------

def map_naive_mean(record_id: str, payload: Tuple[str, float]) -> Iterable[Tuple[str, float]]:
    """Emite únicamente el escalar numérico sin el conteo asociado."""
    group_key, value = payload
    yield group_key, float(value)


def combine_naive_mean(group_key: str, values: List[float]) -> Iterable[Tuple[str, float]]:
    """ERROR MATEMÁTICO: promedia en el Combiner perdiendo el peso de la partición."""
    yield group_key, sum(values) / len(values)


def reduce_naive_mean(group_key: str, values: List[float]) -> Iterable[Tuple[str, float]]:
    """Promedia las medias parciales asumiendo igual cardinalidad (incorrecto)."""
    yield group_key, sum(values) / len(values)


# ---------------------------------------------------------------------------
# 4. Cálculo secuencial de Verdad Terreno (Ground Truth)
# ---------------------------------------------------------------------------

def compute_ground_truth(partitions: List[List[Tuple[str, Tuple[str, float]]]]) -> Dict[str, SummaryResult]:
    """Calcula de forma secuencial directa la verdad terreno de referencia."""
    grouped: Dict[str, List[float]] = defaultdict(list)
    for part in partitions:
        for _, (group_key, value) in part:
            grouped[group_key].append(float(value))

    truth: Dict[str, SummaryResult] = {}
    for group_key in sorted(grouped.keys()):
        vals = grouped[group_key]
        n = len(vals)
        s = sum(vals)
        mean = s / n
        var_pop = sum((x - mean) ** 2 for x in vals) / n
        std_pop = math.sqrt(var_pop)
        std_sample = math.sqrt(sum((x - mean) ** 2 for x in vals) / (n - 1)) if n > 1 else 0.0
        truth[group_key] = SummaryResult(
            count=n,
            total_sum=s,
            mean=mean,
            std_pop=std_pop,
            std_sample=std_sample,
        )
    return truth


def build_sample_partitions() -> List[List[Tuple[str, Tuple[str, float]]]]:
    """Construye particiones desbalanceadas de latencia (ms) por microservicio."""
    return [
        # Partición 1 (desbalanceada: 4 registros para auth-api, 1 para billing-api)
        [
            ("r01", ("auth-api", 12.0)),
            ("r02", ("auth-api", 15.0)),
            ("r03", ("auth-api", 14.0)),
            ("r04", ("auth-api", 19.0)),
            ("r05", ("billing-api", 120.0)),
        ],
        # Partición 2 (1 registro para auth-api, 3 para billing-api, 2 para search-api)
        [
            ("r06", ("auth-api", 40.0)),
            ("r07", ("billing-api", 85.0)),
            ("r08", ("billing-api", 95.0)),
            ("r09", ("billing-api", 100.0)),
            ("r10", ("search-api", 210.0)),
            ("r11", ("search-api", 230.0)),
        ],
        # Partición 3 (2 registros para auth-api, 3 para search-api)
        [
            ("r12", ("auth-api", 18.0)),
            ("r13", ("auth-api", 22.0)),
            ("r14", ("search-api", 195.0)),
            ("r15", ("search-api", 205.0)),
            ("r16", ("search-api", 260.0)),
        ],
    ]


def validate_numerical_summarization() -> Dict[str, SummaryResult]:
    """Ejecuta el patrón y verifica todas las aserciones frente a la verdad terreno."""
    partitions = build_sample_partitions()
    truth = compute_ground_truth(partitions)

    # Ejecución 1: MapReduce con Combiner asociativo (suma, suma_cuadrados, conteo)
    mr_with_combiner = run_mapreduce(partitions, map_stats, reduce_stats, combine_stats)
    # Ejecución 2: MapReduce sin Combiner (mismo resultado esperado)
    mr_no_combiner = run_mapreduce(partitions, map_stats, reduce_stats, combiner=None)
    # Ejecución 3: Vector de estado básico (suma_parcial, conteo_parcial)
    mr_mean_state = run_mapreduce(partitions, map_mean_state, reduce_mean_state, combine_mean_state)
    # Ejecución 4: Contraejemplo de media ingenua en Combiner
    mr_naive = run_mapreduce(partitions, map_naive_mean, reduce_naive_mean, combine_naive_mean)

    assert set(mr_with_combiner.keys()) == set(truth.keys()), "Las claves no coinciden con la verdad terreno"

    for key, ref in truth.items():
        res_c = mr_with_combiner[key]
        res_nc = mr_no_combiner[key]

        assert res_c.count == ref.count, f"Conteo incorrecto en {key}"
        assert math.isclose(res_c.total_sum, ref.total_sum, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(res_c.mean, ref.mean, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(res_c.std_pop, ref.std_pop, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(res_c.std_sample, ref.std_sample, rel_tol=1e-9, abs_tol=1e-9)

        # Invariancia frente al uso de Combiner
        assert math.isclose(res_c.mean, res_nc.mean, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(res_c.std_pop, res_nc.std_pop, rel_tol=1e-9, abs_tol=1e-9)

        # Coincidencia del vector básico (suma_parcial, conteo_parcial)
        assert math.isclose(mr_mean_state[key], ref.mean, rel_tol=1e-9, abs_tol=1e-9)

    # Demostración empírica: en particiones de distinta cardinalidad, la media en Combiner falla
    assert not math.isclose(mr_naive["auth-api"], truth["auth-api"].mean, rel_tol=1e-6), (
        "Se esperaba divergencia en el contraejemplo de media ingenua sobre particiones desbalanceadas"
    )

    return mr_with_combiner


if __name__ == "__main__":
    results = validate_numerical_summarization()
    partitions = build_sample_partitions()
    naive_results = run_mapreduce(partitions, map_naive_mean, reduce_naive_mean, combine_naive_mean)

    print("=== VALIDACIÓN EXITOSA: NUMERICAL SUMMARIZATION ===")
    for k, r in results.items():
        print(
            f"{k:12s} | n={r.count:2d} | sum={r.total_sum:7.2f} | "
            f"mean={r.mean:7.3f} | std_pop={r.std_pop:6.3f} | std_sample={r.std_sample:6.3f} | "
            f"naive_combiner_mean={naive_results[k]:7.3f}"
        )
