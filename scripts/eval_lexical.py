#!/usr/bin/env python3
"""Evaluación léxica/semántica de respuestas contra la referencia del benchmark.

Diagnósticos oficiales de RETECO: ROUGE-L, METEOR y BERTScore.

Uso:
    python scripts/eval_lexical.py --answers outputs/answers_2b_train.jsonl \
        --prompts outputs/prompts_2b_train.jsonl
"""

import argparse
import json
from collections import defaultdict

from rouge_score import rouge_scorer
from bert_score import score as bert_score


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--answers", required=True, help="JSONL de generate.py")
    ap.add_argument("--prompts", required=True,
                    help="JSONL de prepare_2b.py (aporta reference_answer)")
    ap.add_argument("--bert-model", default="roberta-large",
                    help="modelo para BERTScore (default: roberta-large)")
    args = ap.parse_args()

    refs = {}
    with open(args.prompts) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                refs[r["turn_id"]] = r["reference_answer"]

    cands, keys = [], []
    with open(args.answers) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["turn_id"] in refs:
                    cands.append(r["answer"])
                    keys.append(r)

    if not cands:
        raise SystemExit("no hay turnos en común entre answers y prompts")

    references = [refs[r["turn_id"]] for r in keys]

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l = [scorer.score(ref, cand)["rougeL"].fmeasure
               for ref, cand in zip(references, cands)]

    # METEOR exacto (nltk) es lento en corpus; usamos la variante por defecto
    import nltk
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    meteor = [nltk.translate.meteor_score.meteor_score([ref.split()], cand.split())
              for ref, cand in zip(references, cands)]

    _, _, f1 = bert_score(cands, references, lang="en", model_type=args.bert_model,
                          verbose=False)

    by_domain = defaultdict(list)
    for i, r in enumerate(keys):
        by_domain[r["domain"]].append(i)

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    print(f"turnos evaluados: {len(cands)}\n")
    print(f"{'métrica':<12}{'macro':>10}")
    print("-" * 22)
    print(f"{'ROUGE-L':<12}{mean(rouge_l):>10.4f}")
    print(f"{'METEOR':<12}{mean(meteor):>10.4f}")
    print(f"{'BERTScore-F1':<12}{f1.mean().item():>10.4f}")
    print("\npor dominio (BERTScore-F1):")
    for dom in sorted(by_domain):
        idx = by_domain[dom]
        print(f"  {dom:<20}{f1[idx].mean().item():>8.4f}  (n={len(idx)})")


if __name__ == "__main__":
    main()
