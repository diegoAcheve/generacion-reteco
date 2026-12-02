#!/usr/bin/env python3
"""Corre la generación sobre un archivo de prompts y guarda answers.jsonl.

Entrada: JSONL producido por prepare_2b.py (o con el mismo esquema).
Salida:  una línea por turno con turn_id, domain, answer (y model/backend).

Uso:
    python scripts/generate.py --in outputs/prompts_2b_train.jsonl \
        --out outputs/answers_2b_train.jsonl --backend deepseek --model deepseek-chat
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

from genlab.llm import chat
from genlab.prompts import generation_messages


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="input", required=True, help="JSONL de prompts")
    ap.add_argument("--out", required=True, help="JSONL de respuestas")
    ap.add_argument("--backend", required=True,
                    choices=["deepseek", "vllm", "llamacpp"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()

    with open(args.input) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    print(f"{len(rows)} turnos a generar con {args.backend}/{args.model}")

    n_ok = n_err = 0
    with open(args.out, "w") as out:
        for row in tqdm(rows):
            messages = generation_messages(row["history"], row["query"], row["passages"])
            try:
                answer = chat(args.backend, args.model, messages,
                              temperature=args.temperature,
                              max_tokens=args.max_tokens)
            except Exception as e:
                print(f"error en {row['turn_id']}: {e}", file=sys.stderr)
                n_err += 1
                continue
            out.write(json.dumps({
                "turn_id": row["turn_id"],
                "domain": row["domain"],
                "answer": answer,
                "backend": args.backend,
                "model": args.model,
            }) + "\n")
            n_ok += 1
    print(f"listo: {n_ok} generadas, {n_err} fallidas -> {args.out}")


if __name__ == "__main__":
    main()
