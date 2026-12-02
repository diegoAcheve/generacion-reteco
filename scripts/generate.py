#!/usr/bin/env python3
"""Genera respuestas en paralelo contra un endpoint OpenAI-compatible.

Entrada: JSONL producido por prepare_2b.py (o con el mismo esquema).
Salida:  una línea por turno con turn_id, domain, answer (y model/backend).
Las líneas se escriben según terminan las peticiones, no en orden de entrada.

Uso:
    python scripts/generate.py --in outputs/prompts_2b_train.jsonl \
        --out outputs/answers_2b_train.jsonl --backend vllm \
        --model Qwen/Qwen3.8-27B --base-url http://spark:8000/v1 \
        --concurrency 16

    # reanudar un run interrumpido (omite los turn_id ya escritos)
    python scripts/generate.py ... --resume
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

from genlab.llm import achat
from genlab.prompts import generation_messages


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_done(path: str) -> set[str]:
    """turn_ids ya presentes en la salida; ignora una última línea truncada."""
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


def parse_kwargs(raw: str | None) -> dict | None:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise SystemExit(f"--chat-template-args no es JSON válido: {e}")


async def run(args) -> None:
    rows = load_jsonl(args.input)
    if args.resume:
        done = load_done(args.out)
        if done:
            rows = [row for row in rows if row["turn_id"] not in done]
            print(f"{len(done)} turnos ya presentes, se omiten", file=sys.stderr)

    print(f"{len(rows)} turnos a generar con {args.backend}/{args.model} "
          f"(concurrencia={args.concurrency})", file=sys.stderr)
    if not rows:
        return

    sem = asyncio.Semaphore(args.concurrency)
    template_kwargs = parse_kwargs(args.chat_template_args)

    async def one(row: dict) -> dict | None:
        async with sem:
            messages = generation_messages(row["history"], row["query"],
                                           row["passages"])
            try:
                answer = await achat(
                    args.backend,
                    args.model,
                    messages,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    base_url=args.base_url,
                    chat_template_kwargs=template_kwargs,
                )
            except Exception as e:
                print(f"error en {row['turn_id']}: {e}", file=sys.stderr)
                return None
        return {
            "turn_id": row["turn_id"],
            "domain": row["domain"],
            "answer": answer,
            "backend": args.backend,
            "model": args.model,
        }

    tasks = [asyncio.create_task(one(row)) for row in rows]
    n_ok = n_err = 0
    start = time.time()
    mode = "a" if args.resume else "w"
    with open(args.out, mode) as out, tqdm(total=len(rows), desc="generando") as pbar:
        for future in asyncio.as_completed(tasks):
            record = await future
            if record is None:
                n_err += 1
            else:
                out.write(json.dumps(record) + "\n")
                out.flush()
                n_ok += 1
            pbar.update(1)

    elapsed = time.time() - start
    rate = n_ok / elapsed if elapsed else 0.0
    print(f"listo: {n_ok} generadas, {n_err} fallidas en {elapsed:.1f}s "
          f"({rate:.2f} turnos/s) -> {args.out}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--in", dest="input", required=True, help="JSONL de prompts")
    ap.add_argument("--out", required=True, help="JSONL de respuestas")
    ap.add_argument("--backend", required=True,
                    choices=["deepseek", "vllm", "llamacpp"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None,
                    help="sobrescribe la URL del backend "
                         "(p. ej. http://spark:8000/v1)")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="peticiones simultáneas (default: 8)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--chat-template-args", default=None,
                    help='kwargs del chat template en JSON, p. ej. '
                         '\'{"enable_thinking": false}\' para Qwen3')
    ap.add_argument("--resume", action="store_true",
                    help="continúa el JSONL de salida omitiendo turn_id ya escritos")
    args = ap.parse_args()
    if args.concurrency < 1:
        ap.error("--concurrency debe ser >= 1")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\ninterrumpido: el JSONL queda parcial; usa --resume para continuar",
              file=sys.stderr)


if __name__ == "__main__":
    main()
