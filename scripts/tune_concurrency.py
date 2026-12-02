#!/usr/bin/env python3
"""Busca la concurrencia óptima del cliente contra un endpoint vLLM.

Hace un barrido de niveles de concurrencia con los mismos prompts y mide:
turnos/s, tokens/s, p50/p95 de latencia y errores. Elige el nivel con más
throughput sin errores (opcionalmente con un p95 máximo).

Uso:
    python scripts/tune_concurrency.py --in outputs/prompts_2b_train.jsonl \
        --backend vllm --model Qwen/Qwen3.8-27B \
        --base-url http://127.0.0.1:8000/v1 \
        --levels 1,2,4,8,16,32 --requests 32 --max-tokens 256 --runs 2

El óptimo del cliente está acotado por --max-num-seqs del servidor vLLM: si el
mejor nivel es el mayor que probaste, sube --max-num-seqs y repite el barrido.
"""

import argparse
import asyncio
import json
import logging
import math
import random
import statistics
import sys
import time
from pathlib import Path

from openai import NotFoundError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from genlab.llm import (
    describe_error,
    get_async_client,
    list_models,
    resolve_base_url,
)
from genlab.prompts import generation_messages

log = logging.getLogger("genlab.tune")


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    for name in ("httpx", "httpcore", "httpx2", "httpcore2", "asyncio"):
        logging.getLogger(name).setLevel(logging.WARNING)


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_levels(raw: str) -> list[int]:
    try:
        levels = sorted({int(x) for x in raw.split(",") if x.strip()})
    except ValueError:
        raise SystemExit(f"--levels inválido: {raw!r}")
    if not levels or levels[0] < 1:
        raise SystemExit("--levels debe contener enteros >= 1")
    return levels


def parse_kwargs(raw: str | None) -> dict | None:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise SystemExit(f"--chat-template-args no es JSON válido: {e}")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    k = (len(ordered) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - k) + ordered[hi] * (k - lo)


async def run_level(level: int, rows: list[dict], args, client, extra) -> dict:
    sem = asyncio.Semaphore(level)

    async def one(row: dict) -> tuple[float, int, Exception | None]:
        async with sem:
            messages = generation_messages(row["history"], row["query"],
                                           row["passages"])
            start = time.perf_counter()
            try:
                resp = await client.chat.completions.create(
                    model=args.model,
                    messages=messages,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    **extra,
                )
                content = (resp.choices[0].message.content or "").strip()
                if not content:
                    raise RuntimeError("respuesta vacía")
            except Exception as e:
                return time.perf_counter() - start, 0, e
            elapsed = time.perf_counter() - start
            tokens = 0
            if resp.usage is not None and resp.usage.completion_tokens:
                tokens = int(resp.usage.completion_tokens)
            return elapsed, tokens, None

    start = time.perf_counter()
    results = await asyncio.gather(*(one(row) for row in rows))
    wall = time.perf_counter() - start

    latencies = [lat for lat, _, err in results if err is None]
    errors = [err for _, _, err in results if err is not None]
    tokens = sum(tok for _, tok, err in results if err is None)
    ok = len(latencies)

    for err in errors[:3]:
        log.warning("concurrencia=%d error: %s", level,
                    describe_error(err).replace("\n", " | "))

    return {
        "concurrency": level,
        "ok": ok,
        "errors": len(errors),
        "wall_s": wall,
        "turns_s": ok / wall if wall else 0.0,
        "tokens_s": tokens / wall if wall else 0.0,
        "tokens": tokens,
        "p50_ms": percentile(latencies, 50) * 1000,
        "p95_ms": percentile(latencies, 95) * 1000,
    }


async def preflight(args) -> None:
    url = resolve_base_url(args.backend, args.base_url)
    log.info("preflight: consultando %s/models", url)
    try:
        models = await list_models(args.backend, args.base_url)
    except NotFoundError:
        log.warning("preflight: /models devolvió 404; sigo sin validar el modelo")
        return
    except Exception as e:
        log.error("preflight FALLÓ contra %s:\n%s", url, describe_error(e))
        raise SystemExit(1)
    log.info("preflight OK: %s", ", ".join(models) or "(sin modelos)")
    if args.model not in models:
        log.warning("el modelo %r no aparece en /v1/models; si vLLM usa "
                    "--served-model-name, pasa ese id en --model", args.model)


async def run(args) -> None:
    url = resolve_base_url(args.backend, args.base_url)
    pool = load_jsonl(args.input)
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    rows = pool[:min(args.requests, len(pool))]
    if len(rows) < args.requests:
        log.warning("solo hay %d prompts; se usan todos", len(rows))

    levels = parse_levels(args.levels)
    template_kwargs = parse_kwargs(args.chat_template_args)
    extra = {}
    if template_kwargs and args.backend in ("vllm", "llamacpp"):
        extra = {"extra_body": {"chat_template_kwargs": template_kwargs}}

    log.info("endpoint=%s | model=%s | prompts=%d | niveles=%s | runs=%d",
             url, args.model, len(rows), levels, args.runs)
    log.info("max_tokens=%d | temperature=%s | target_p95=%s",
             args.max_tokens, args.temperature,
             f"{args.target_p95:.3f}s" if args.target_p95 else "—")

    await preflight(args)
    client = get_async_client(args.backend, args.base_url)

    if args.warmup:
        warmup_rows = rows[:min(args.warmup, len(rows))]
        log.info("warmup: %d peticiones a concurrencia 1", len(warmup_rows))
        await run_level(1, warmup_rows, args, client, extra)

    metrics = []
    for level in levels:
        log.info("midiendo concurrencia=%d ...", level)
        totals = {
            "concurrency": level,
            "ok": 0,
            "errors": 0,
            "wall_s": 0.0,
            "tokens": 0,
            "p50_ms": [],
            "p95_ms": [],
        }
        for _ in range(args.runs):
            result = await run_level(level, rows, args, client, extra)
            totals["ok"] += result["ok"]
            totals["errors"] += result["errors"]
            totals["wall_s"] += result["wall_s"]
            totals["tokens"] += result["tokens"]
            totals["p50_ms"].append(result["p50_ms"])
            totals["p95_ms"].append(result["p95_ms"])
            log.info("  run: %d ok, %d errores, %.2fs, %.2f turnos/s, "
                     "%.1f tok/s, p95=%.0fms",
                     result["ok"], result["errors"], result["wall_s"],
                     result["turns_s"], result["tokens_s"], result["p95_ms"])

        wall = totals["wall_s"]
        metrics.append({
            "concurrency": level,
            "ok": totals["ok"],
            "errors": totals["errors"],
            "wall_s": wall,
            "turns_s": totals["ok"] / wall if wall else 0.0,
            "tokens_s": totals["tokens"] / wall if wall else 0.0,
            "tokens": totals["tokens"],
            "p50_ms": statistics.median(totals["p50_ms"]),
            "p95_ms": statistics.median(totals["p95_ms"]),
        })

    print(f"\n{'conc':>5} {'ok':>5} {'err':>4} {'wall(s)':>9} "
          f"{'turnos/s':>9} {'tok/s':>9} {'p50(ms)':>9} {'p95(ms)':>9}")
    print("-" * 72)
    for m in metrics:
        tok_s = f"{m['tokens_s']:.2f}" if m["tokens_s"] else "—"
        print(f"{m['concurrency']:>5} {m['ok']:>5} {m['errors']:>4} "
              f"{m['wall_s']:>9.2f} {m['turns_s']:>9.2f} {tok_s:>9} "
              f"{m['p50_ms']:>9.0f} {m['p95_ms']:>9.0f}")

    use_tokens = any(m["tokens_s"] for m in metrics)
    metric = "tokens_s" if use_tokens else "turns_s"
    valid = [m for m in metrics if m["errors"] == 0]
    if args.target_p95 is not None:
        valid = [m for m in valid
                 if m["p95_ms"] / 1000 <= args.target_p95]
    if not valid:
        log.error("ningún nivel cumple: sin errores y p95 <= %ss",
                  args.target_p95)
        best = None
    else:
        best = max(valid, key=lambda m: m[metric])
        unit = "tok/s" if use_tokens else "turnos/s"
        print(f"\nrecomendado: concurrencia={best['concurrency']} "
              f"({best[metric]:.2f} {unit}, p95={best['p95_ms']:.0f}ms)")
        if best["concurrency"] == max(levels):
            print("aviso: el óptimo está en el borde superior; prueba niveles "
                  "más altos o sube --max-num-seqs del servidor vLLM.")
        if best["concurrency"] == min(levels) and len(levels) > 1:
            print("aviso: el óptimo es el nivel mínimo; el servidor puede "
                  "estar saturado o el cuello de botella no es la concurrencia.")

    if args.json:
        payload = {
            "model": args.model,
            "base_url": url,
            "prompts": len(rows),
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "runs": args.runs,
            "metrics": metrics,
            "recommended": best["concurrency"] if best else None,
            "metric": metric,
        }
        with open(args.json, "w") as f:
            json.dump(payload, f, indent=2)
        log.info("resultados escritos en %s", args.json)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--in", dest="input", required=True,
                    help="JSONL de prompts (prepare_2b.py)")
    ap.add_argument("--backend", default="vllm",
                    choices=["deepseek", "vllm", "llamacpp"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--levels", default="1,2,4,8,16,32",
                    help="niveles de concurrencia separados por coma")
    ap.add_argument("--requests", type=int, default=32,
                    help="prompts por nivel (default: 32)")
    ap.add_argument("--warmup", type=int, default=2,
                    help="peticiones de calentamiento (default: 2)")
    ap.add_argument("--runs", type=int, default=1,
                    help="repeticiones por nivel; usa 2-3 para estabilizar")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--chat-template-args", default=None,
                    help='kwargs del chat template en JSON, p. ej. '
                         '\'{"enable_thinking": false}\' para Qwen3')
    ap.add_argument("--target-p95", type=float, default=None,
                    help="p95 máximo aceptable en segundos (opcional)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None,
                    help="escribe los resultados completos en este JSON")
    ap.add_argument("--log-level", default="INFO",
                    choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = ap.parse_args()

    if args.requests < 1:
        ap.error("--requests debe ser >= 1")
    if args.runs < 1:
        ap.error("--runs debe ser >= 1")
    if args.warmup < 0:
        ap.error("--warmup debe ser >= 0")
    parse_levels(args.levels)  # valida antes de arrancar

    setup_logging(args.log_level)
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        log.warning("interrumpido")


if __name__ == "__main__":
    main()
