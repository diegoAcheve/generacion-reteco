"""Carga de datos del Track 2 (RECOR) para experimentos de generación.

El layout esperado es el de la release oficial:

    <data>/track2_recor/<domain>/benchmark_{split}.json
    <data>/track2_recor/<domain>/documents.jsonl
    <data>/track2_recor/<domain>/qrels_{split}.txt

Cada conversación del benchmark tiene turnos con:
    turn_id, query, answer, gold_doc_ids, subquestion_reasoning,
    subquestion_reasoning_metadata, conversation_history

y el identificador oficial de cada turno es "<conv_id>_turn_<turn_id>".
"""

import json
from functools import lru_cache
from pathlib import Path

DOMAINS = [
    "biology",
    "drones",
    "earth_science",
    "economics",
    "hardware",
    "law",
    "medicalsciences",
    "politics",
    "psychology",
    "robotics",
    "sustainable_living",
]


def domain_dir(data_root: str | Path, domain: str) -> Path:
    return Path(data_root) / "track2_recor" / domain


def load_benchmark(data_root: str | Path, domain: str, split: str) -> list[dict]:
    path = domain_dir(data_root, domain) / f"benchmark_{split}.json"
    with open(path) as f:
        return json.load(f)


@lru_cache(maxsize=2)
def load_corpus(data_root: str | Path, domain: str) -> dict[str, str]:
    """doc_id -> content para todo el corpus del dominio."""
    corpus = {}
    path = domain_dir(data_root, domain) / "documents.jsonl"
    with open(path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                corpus[rec["doc_id"]] = rec["content"]
    return corpus


def gold_passages(data_root: str | Path, domain: str, doc_ids: list[str]) -> list[dict]:
    """Resuelve gold_doc_ids a [{doc_id, content}], saltando IDs ausentes."""
    corpus = load_corpus(data_root, domain)
    return [
        {"doc_id": d, "content": corpus[d]}
        for d in doc_ids
        if d in corpus
    ]


def iter_turns(data_root: str | Path, domains: list[str], split: str):
    """Itera todos los turnos objetivo de los dominios pedidos.

    Yields dicts con: turn_id (oficial "<conv>_turn_<n>"), conv_id, domain,
    split, query, answer (referencia), gold_doc_ids, conversation_history.
    """
    for domain in domains:
        for conv in load_benchmark(data_root, domain, split):
            for turn in conv["turns"]:
                yield {
                    "turn_id": f"{conv['id']}_turn_{turn['turn_id']}",
                    "conv_id": conv["id"],
                    "domain": domain,
                    "split": split,
                    "query": turn["query"],
                    "answer": turn["answer"],
                    "gold_doc_ids": turn["gold_doc_ids"],
                    "conversation_history": turn["conversation_history"],
                }
