#!/usr/bin/env python3
"""Juez LLM en 5 dimensiones (proxy local de la evaluación oficial de RETECO).

Por cada respuesta y cada dimensión hace una llamada independiente y pide un
entero 1-5; normaliza como (score - 1) / 4 y macro-promedia, igual que el plan
oficial. Los prompts oficiales congelados aún no se publican: estos son
aproximaciones hasta que el organizer los libere.

Uso:
    python scripts/eval_judge.py --answers outputs/answers_2b_train.jsonl \
        --prompts outputs/prompts_2b_train.jsonl \
        --backend deepseek --judge-model deepseek-chat
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

from genlab.llm import chat
from genlab.prompts import JUDGE_DIMENSIONS, judge_messages


def parse_score(text: str) -> int | None:
    m = re.search(r"\b([1-5])\b", text)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--answers", required=True, help="JSONL de generate.py")
    ap.add_argument("--prompts", required=True,
                    help="JSONL de prepare_2b.py (historial, query, passages)")
    ap.add_argument("--backend", required=True,
                    choices=["deepseek", "vllm", "llamacpp"])
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--out", help="JSONL con scores por turno (opcional)")
    ap.add_argument("--dimensions", nargs="*", default=list(JUDGE_DIMENSIONS),
                    help="subconjunto de dimensiones a evaluar")
    args = ap.parse_args()

    meta = {}
    with open(args.prompts) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                meta[r["turn_id"]] = r

    answers = []
    with open(args.answers) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["turn_id"] in meta:
                    answers.append(r)

    if not answers:
        raise SystemExit("no hay turnos en común entre answers y prompts")

    dims = args.dimensions
    out = open(args.out, "w") if args.out else None
    scores = defaultdict(list)   # dim -> [normalizados]
    n_err = 0

    for row in tqdm(answers, desc="juzgando"):
        m = meta[row["turn_id"]]
        record = {"turn_id": row["turn_id"], "domain": row["domain"]}
        for dim in dims:
            messages = judge_messages(dim, m["history"], m["query"],
                                      m["passages"], row["answer"])
            try:
                raw = chat(args.backend, args.judge_model, messages,
                           temperature=0.0, max_tokens=8)
            except Exception as e:
                print(f"error juzgando {row['turn_id']}/{dim}: {e}", file=sys.stderr)
                n_err += 1
                continue
            s = parse_score(raw)
            if s is None:
                print(f"score no parseable en {row['turn_id']}/{dim}: {raw!r}",
                      file=sys.stderr)
                n_err += 1
                continue
            record[dim] = s
            scores[dim].append((s - 1) / 4)
        if out:
            out.write(json.dumps(record) + "\n")
    if out:
        out.close()

    print(f"\njuez: {args.backend}/{args.judge_model} — {len(answers)} turnos, "
          f"{n_err} errores\n")
    print(f"{'dimensión':<26}{'raw (1-5)':>10}{'norm (0-1)':>12}")
    print("-" * 48)
    all_norm = []
    for dim in dims:
        if scores[dim]:
            raw_mean = sum(s for s in scores[dim]) * 4 / len(scores[dim]) + 1
            norm_mean = sum(scores[dim]) / len(scores[dim])
            all_norm.extend(scores[dim])
            print(f"{dim:<26}{raw_mean:>10.3f}{norm_mean:>12.4f}")
    if all_norm:
        print("-" * 48)
        print(f"{'macro promedio':<26}{'':>10}{sum(all_norm)/len(all_norm):>12.4f}")


if __name__ == "__main__":
    main()
