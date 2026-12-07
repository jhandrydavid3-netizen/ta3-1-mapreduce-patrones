"""
Motor educativo de ejecución MapReduce multi-partición en memoria.

Simula las fases reales de un trabajo MapReduce distribuido (Map por partición,
Combiner local opcional por partición, Shuffle & Sort por clave y Reduce) para
permitir la validación empírica de propiedades asociativas en patrones analíticos.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Tuple, TypeVar

KIn = TypeVar("KIn")
VIn = TypeVar("VIn")
KMid = TypeVar("KMid")
VMid = TypeVar("VMid")
KOut = TypeVar("KOut")
VOut = TypeVar("VOut")

MapFunc = Callable[[KIn, VIn], Iterable[Tuple[KMid, VMid]]]
CombineFunc = Callable[[KMid, List[VMid]], Iterable[Tuple[KMid, VMid]]]
ReduceFunc = Callable[[KMid, List[VMid]], Iterable[Tuple[KOut, VOut]]]


def run_mapreduce(
    partitions: List[List[Tuple[KIn, VIn]]],
    mapper: MapFunc,
    reducer: ReduceFunc,
    combiner: CombineFunc | None = None,
) -> Dict[KOut, VOut]:
    """Ejecuta un flujo MapReduce completo sobre múltiples particiones de entrada.

    Args:
        partitions: Lista de particiones; cada partición contiene pares (clave, valor).
        mapper: Función Map que emite pares intermedios (clave_intermedia, valor).
        reducer: Función Reduce que agrega todos los valores por clave ordenada.
        combiner: Función Combiner opcional aplicada localmente dentro de cada partición.

    Returns:
        Diccionario ordenado por clave con los resultados finales emitidos por Reduce.
    """
    shuffled: Dict[KMid, List[VMid]] = defaultdict(list)

    # Fases Map y Combiner local independientes por cada partición
    for partition in partitions:
        local_grouped: Dict[KMid, List[VMid]] = defaultdict(list)
        for key_in, val_in in partition:
            for key_mid, val_mid in mapper(key_in, val_in):
                local_grouped[key_mid].append(val_mid)

        if combiner is not None:
            for key_mid, values in local_grouped.items():
                for c_key, c_val in combiner(key_mid, values):
                    shuffled[c_key].append(c_val)
        else:
            for key_mid, values in local_grouped.items():
                shuffled[key_mid].extend(values)

    # Fase Shuffle & Sort (ordenación por clave) + Fase Reduce
    final_output: Dict[KOut, VOut] = {}
    for key_mid in sorted(shuffled.keys()):
        for key_out, val_out in reducer(key_mid, shuffled[key_mid]):
            final_output[key_out] = val_out

    return final_output
