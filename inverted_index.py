"""
Patrón Inverted Index en MapReduce para la construcción de un motor de búsqueda.

Define formalmente:
- Entrada: colección de documentos textuales (doc_id, texto).
- Fase Map: normalización léxica, tokenización, filtrado opcional de stopwords y
  emisión de pares (término, (doc_id, 1)).
- Fase Combiner: agregación local de frecuencia por (término, doc_id) dentro de
  cada partición.
- Fase Reduce: construcción de la lista de postings ordenada por frecuencia
  descendente / doc_id ascendente, generando tanto el índice con frecuencias
  como el índice booleano clásico (término -> [doc_1, doc_2, ...]).

Incluye aserciones lógicas (`assert`) que certifican la equivalencia exacta
frente a la verdad terreno secuencial y validan consultas de búsqueda.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Set, Tuple

from mapreduce_engine import run_mapreduce

TOKEN_PATTERN = re.compile(r"[a-z0-9áéíóúüñ]+", re.IGNORECASE)

SPANISH_STOPWORDS: Set[str] = {
    "el", "la", "los", "las", "un", "una", "unos", "unas",
    "de", "del", "en", "y", "o", "a", "con", "por", "para",
    "que", "se", "su", "es", "al", "como", "más", "sobre",
}


@dataclass(frozen=True)
class Posting:
    """Entrada individual en la lista de postings de un término."""

    doc_id: str
    term_freq: int


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Normaliza a minúsculas, extrae tokens alfanuméricos y filtra stopwords."""
    tokens = [tok.lower() for tok in TOKEN_PATTERN.findall(text)]
    if remove_stopwords:
        return [tok for tok in tokens if tok not in SPANISH_STOPWORDS]
    return tokens


# ---------------------------------------------------------------------------
# Funciones Map, Combiner y Reduce del Índice Invertido
# ---------------------------------------------------------------------------

def map_inverted_index(doc_id: str, text: str) -> Iterable[Tuple[str, Tuple[str, int]]]:
    """Emite pares (término, (doc_id, 1)) por cada ocurrencia léxica del documento."""
    for term in tokenize(text, remove_stopwords=True):
        yield term, (doc_id, 1)


def combine_inverted_index(
    term: str, doc_counts: List[Tuple[str, int]]
) -> Iterable[Tuple[str, Tuple[str, int]]]:
    """Consolida frecuencias parciales de (doc_id, tf) dentro de la partición local."""
    local_tf: Dict[str, int] = defaultdict(int)
    for doc_id, count in doc_counts:
        local_tf[doc_id] += count

    for doc_id, tf in local_tf.items():
        yield term, (doc_id, tf)


def reduce_inverted_index(
    term: str, doc_counts: List[Tuple[str, int]]
) -> Iterable[Tuple[str, List[Posting]]]:
    """Agrega las frecuencias globales por documento y ordena la lista de postings."""
    global_tf: Dict[str, int] = defaultdict(int)
    for doc_id, count in doc_counts:
        global_tf[doc_id] += count

    # Orden determinista: primero por doc_id ascendente (estándar en fusión de postings)
    postings = [
        Posting(doc_id=doc_id, term_freq=global_tf[doc_id])
        for doc_id in sorted(global_tf.keys())
    ]
    yield term, postings


def extract_boolean_postings(index: Dict[str, List[Posting]]) -> Dict[str, List[str]]:
    """Proyecta el índice completo a listas de postings booleanas (solo doc_id únicos)."""
    return {term: [p.doc_id for p in postings] for term, postings in index.items()}


def search_and(index: Dict[str, List[Posting]], query_terms: List[str]) -> List[str]:
    """Ejecuta una consulta conjuntiva (AND) sobre el índice invertido."""
    normalized = [t.lower() for t in query_terms if t.lower() not in SPANISH_STOPWORDS]
    if not normalized:
        return []

    doc_sets: List[Set[str]] = []
    for term in normalized:
        postings = index.get(term, [])
        doc_sets.append({p.doc_id for p in postings})

    matched = set.intersection(*doc_sets) if doc_sets else set()
    return sorted(matched)


# ---------------------------------------------------------------------------
# Corpus de prueba y Verdad Terreno secuencial
# ---------------------------------------------------------------------------

def build_sample_corpus_partitions() -> List[List[Tuple[str, str]]]:
    """Crea una colección distribuida de documentos técnicos sobre Big Data."""
    return [
        # Partición 1
        [
            ("doc_01", "MapReduce procesa grandes volúmenes de datos en paralelo usando Hadoop y HDFS."),
            ("doc_02", "Apache Spark acelera algoritmos iterativos mediante RDD en memoria distribuida."),
        ],
        # Partición 2
        [
            ("doc_03", "El patrón índice invertido permite búsquedas rápidas de texto en motores web."),
            ("doc_04", "Hadoop MapReduce escribe resultados intermedios en disco local y HDFS."),
        ],
        # Partición 3
        [
            ("doc_05", "Spark evita la serialización a disco y reconstruye particiones por linaje."),
            ("doc_06", "MapReduce y Spark implementan resumen numérico e índice invertido en paralelo."),
        ],
    ]


def compute_ground_truth_index(
    partitions: List[List[Tuple[str, str]]]
) -> Dict[str, List[Posting]]:
    """Construye el índice invertido de verdad terreno de forma secuencial directa."""
    term_doc_tf: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for part in partitions:
        for doc_id, text in part:
            for term in tokenize(text, remove_stopwords=True):
                term_doc_tf[term][doc_id] += 1

    truth: Dict[str, List[Posting]] = {}
    for term in sorted(term_doc_tf.keys()):
        truth[term] = [
            Posting(doc_id=doc_id, term_freq=term_doc_tf[term][doc_id])
            for doc_id in sorted(term_doc_tf[term].keys())
        ]
    return truth


def validate_inverted_index() -> Dict[str, List[Posting]]:
    """Ejecuta el flujo MapReduce y verifica aserciones contra la verdad terreno."""
    partitions = build_sample_corpus_partitions()
    truth = compute_ground_truth_index(partitions)

    mr_with_combiner = run_mapreduce(
        partitions, map_inverted_index, reduce_inverted_index, combine_inverted_index
    )
    mr_no_combiner = run_mapreduce(
        partitions, map_inverted_index, reduce_inverted_index, combiner=None
    )

    assert list(mr_with_combiner.keys()) == list(truth.keys()), "Vocabulario divergente"
    assert mr_with_combiner == truth, "Las listas de postings con Combiner no coinciden"
    assert mr_no_combiner == truth, "Las listas de postings sin Combiner no coinciden"

    bool_index = extract_boolean_postings(mr_with_combiner)
    assert bool_index["mapreduce"] == ["doc_01", "doc_04", "doc_06"]
    assert bool_index["spark"] == ["doc_02", "doc_05", "doc_06"]
    assert bool_index["disco"] == ["doc_04", "doc_05"]

    # Validación de consultas booleanas AND sobre el motor de búsqueda
    assert search_and(mr_with_combiner, ["mapreduce", "spark"]) == ["doc_06"]
    assert search_and(mr_with_combiner, ["índice", "invertido"]) == ["doc_03", "doc_06"]
    assert search_and(mr_with_combiner, ["hdfs"]) == ["doc_01", "doc_04"]

    return mr_with_combiner


if __name__ == "__main__":
    index = validate_inverted_index()
    print("=== VALIDACIÓN EXITOSA: INVERTED INDEX ===")
    print(f"Total de términos indexados: {len(index)}")
    for term in ["mapreduce", "spark", "hdfs", "disco", "invertido"]:
        postings_str = ", ".join(f"({p.doc_id}, tf={p.term_freq})" for p in index[term])
        print(f"  {term:12s} -> [{postings_str}]")
