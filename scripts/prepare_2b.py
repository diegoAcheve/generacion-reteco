#!/usr/bin/env python3
"""Construye el archivo de prompts para el sub-track 2b (generación con pasajes oro).

Por cada turno objetivo escribe una línea JSON con:
    turn_id, conv_id, domain, split, query, history, reference_answer, passages

Uso:
    python scripts/prepare_2b.py --data ../reteco_data --split train \
        --domains biology earth_science --out outputs/prompts_2b_train.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from genlab.data import DOMAINS, gold_passages, iter_turns


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="raíz de reteco_data")
    ap.add_argument("--split", required=True, choices=["train", "dev"])
    ap.add_argument("--domains", nargs="*", default=DOMAINS,
                    help="dominios a incluir (por defecto: todos)")
    ap.add_argument("--out", required=True, help="JSONL de salida")
    args = ap.parse_args()

    n = 0
    with open(args.out, "w") as f:
        for turn in iter_turns(args.data, args.domains, args.split):
            passages = gold_passages(args.data, turn["domain"], turn["gold_doc_ids"])
            if not passages:
                print(f"aviso: sin pasajes oro para {turn['turn_id']}, omitido",
                      file=sys.stderr)
                continue
            f.write(json.dumps({
                "turn_id": turn["turn_id"],
                "conv_id": turn["conv_id"],
                "domain": turn["domain"],
                "split": turn["split"],
                "query": turn["query"],
                "history": turn["conversation_history"],
                "reference_answer": turn["answer"],
                "passages": passages,
            }) + "\n")
            n += 1
    print(f"{n} prompts escritos en {args.out}")


if __name__ == "__main__":
    main()
