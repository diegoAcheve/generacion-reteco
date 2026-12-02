#!/usr/bin/env python3
"""Juez LLM en 5 dimensiones, con llamadas concurrentes.

Por cada respuesta y cada dimensión hace una llamada independiente y pide un
entero 1-5; normaliza como (score - 1) / 4 y macro-promedia, igual que el plan
oficial. Los prompts oficiales congelados aún no se publican: estos son
aproximaciones hasta que el organizer los libere.

Pensado para modelos de razonamiento servidos con vLLM (p. ej. gpt-oss-120b):
usa --reasoning-effort low, --max-tokens 256 y el servidor con
--reasoning-parser openai_gptoss.

Uso:
    python scripts/eval_judge.py --answers outputs/answers_2b_train.jsonl \
        --prompts outputs/prompts_2b_train.jsonl \
        --backend vllm --judge-model gpt-oss-120b \
        --base-url http://spark:8001/v1 --concurrency 8 \
        --reasoning-effort low
"""

import argparse
import asyncio
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

from genlab.llm import achat
from genlab.prompts import JUDGE_DIMENSIONS, judge_messages


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_done(path: str) -> set[str]:
    done = set()
    p = Path(path)
    if not p.exists():
        return done
    with open(p) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)["turn_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def parse_score(text: str) -> int | None:
    m = re.search(r"\b([1-5])\b", text)
    return int(m.group(1)) if m else None


async def run(args) -> None:
    meta = {row["turn_id"]: row for row in load_jsonl(args.prompts)}
    answers = [row for row in load_jsonl(args.answers)
               if row["turn_id"] in meta]

    if args.resume and args.out:
        done = load_done(args.out)
        if done:
            answers = [row for row in answers if row["turn_id"] not in done]
            print(f"{len(done)} turnos ya juzgados, se omiten", file=sys.stderr)

    if not answers:
        if args.resume:
            print("no hay turnos pendientes (--resume)", file=sys.stderr)
            return
        raise SystemExit("no hay turnos por juzgar (¿answers y prompts coinciden?)")

    dims = args.dimensions
    sem = asyncio.Semaphore(args.concurrency)
    template_kwargs = ({"reasoning_effort": args.reasoning_effort}
                       if args.reasoning_effort else None)

    print(f"juez: {args.backend}/{args.judge_model} — {len(answers)} turnos, "
          f"{len(dims)} dimensiones, concurrencia={args.concurrency}",
          file=sys.stderr)

    async def score(row: dict, m: dict, dim: str) -> int:
        async with sem:
            messages = judge_messages(dim, m["history"], m["query"],
                                      m["passages"], row["answer"])
            raw = await achat(
                args.backend,
                args.judge_model,
                messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                base_url=args.base_url,
                chat_template_kwargs=template_kwargs,
            )
        s = parse_score(raw)
        if s is None:
            raise ValueError(f"score no parseable: {raw!r}")
        return s

    async def one(row: dict) -> tuple[dict, int]:
        m = meta[row["turn_id"]]
        results = await asyncio.gather(
            *(score(row, m, dim) for dim in dims),
            return_exceptions=True,
        )
        record = {"turn_id": row["turn_id"], "domain": row["domain"]}
        errors = 0
        for dim, result in zip(dims, results):
            if isinstance(result, Exception):
                print(f"error juzgando {row['turn_id']}/{dim}: {result}",
                      file=sys.stderr)
                errors += 1
                continue
            record[dim] = result
        return record, errors

    tasks = [asyncio.create_task(one(row)) for row in answers]
    out = open(args.out, "a" if args.resume else "w") if args.out else None
    scores: dict[str, list[float]] = defaultdict(list)
    n_err = 0
    start = time.time()
    try:
        with tqdm(total=len(tasks), desc="juzgando") as pbar:
            for future in asyncio.as_completed(tasks):
                record, errors = await future
                n_err += errors
                for dim in dims:
                    if dim in record:
                        scores[dim].append((record[dim] - 1) / 4)
                if out:
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                pbar.update(1)
    finally:
        if out:
            out.close()

    elapsed = time.time() - start
    rate = len(answers) / elapsed if elapsed else 0.0
    print(f"\njuez: {args.backend}/{args.judge_model} — {len(answers)} turnos, "
          f"{n_err} errores, {elapsed:.1f}s ({rate:.2f} turnos/s)\n")

    print(f"{'dimensión':<26}{'raw (1-5)':>10}{'norm (0-1)':>12}")
    print("-" * 48)
    all_norm = []
    for dim in dims:
        if scores[dim]:
            raw_mean = sum(scores[dim]) * 4 / len(scores[dim]) + 1
            norm_mean = sum(scores[dim]) / len(scores[dim])
            all_norm.extend(scores[dim])
            print(f"{dim:<26}{raw_mean:>10.3f}{norm_mean:>12.4f}")
    if all_norm:
        print("-" * 48)
        print(f"{'macro promedio':<26}{'':>10}{sum(all_norm)/len(all_norm):>12.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--answers", required=True, help="JSONL de generate.py")
    ap.add_argument("--prompts", required=True,
                    help="JSONL de prepare_2b.py (historial, query, passages)")
    ap.add_argument("--backend", required=True,
                    choices=["deepseek", "vllm", "llamacpp"])
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--base-url", default=None,
                    help="sobrescribe la URL del backend "
                         "(p. ej. http://spark:8001/v1)")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="peticiones simultáneas totales (default: 8)")
    ap.add_argument("--max-tokens", type=int, default=256,
                    help="presupuesto de salida por llamada; incluye reasoning "
                         "(default: 256)")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                    default="low",
                    help="reasoning_effort para gpt-oss vía chat template "
                         "(default: low; se ignora en DeepSeek)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", help="JSONL con scores por turno (opcional)")
    ap.add_argument("--dimensions", nargs="*", default=list(JUDGE_DIMENSIONS),
                    help="subconjunto de dimensiones a evaluar")
    ap.add_argument("--resume", action="store_true",
                    help="continúa --out omitiendo turn_id ya juzgados")
    args = ap.parse_args()

    if args.concurrency < 1:
        ap.error("--concurrency debe ser >= 1")
    if args.resume and not args.out:
        ap.error("--resume requiere --out")
    unknown = [dim for dim in args.dimensions if dim not in JUDGE_DIMENSIONS]
    if unknown:
        ap.error(f"dimensiones desconocidas: {', '.join(unknown)}")

    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\ninterrumpido: el JSONL de --out queda parcial; usa --resume",
              file=sys.stderr)


if __name__ == "__main__":
    main()
