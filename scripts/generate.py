#!/usr/bin/env python3
"""Genera respuestas en paralelo contra un endpoint OpenAI-compatible.

Entrada: JSONL producido por prepare_2b.py (o con el mismo esquema).
Salida:  una línea por turno con turn_id, domain, answer (y model/backend).
Las líneas se escriben según terminan las peticiones, no en orden de entrada.

Uso:
    python scripts/generate.py --in outputs/prompts_2b_train.jsonl \
        --out outputs/answers_2b_train.jsonl --backend vllm \
        --model Qwen/Qwen3.8-27B --base-url http://127.0.0.1:8000/v1 \
        --concurrency 16

    # reanudar un run interrumpido (omite los turn_id ya escritos)
    python scripts/generate.py ... --resume

    # diagnóstico: muestra cada petición y la causa de los errores
    python scripts/generate.py ... --log-level DEBUG
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

from openai import NotFoundError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

from genlab.llm import achat, describe_error, list_models, resolve_base_url
from genlab.prompts import generation_messages

log = logging.getLogger("genlab.generate")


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


async def preflight(args, url: str) -> None:
    """Comprueba el endpoint antes de lanzar miles de peticiones."""
    log.info("preflight: consultando %s/models", url)
    try:
        models = await list_models(args.backend, args.base_url)
    except NotFoundError:
        log.warning("preflight: %s/models devolvió 404; sigo sin validar el modelo",
                    url)
        return
    except Exception as e:
        log.error("preflight FALLÓ contra %s:\n%s", url, describe_error(e))
        raise SystemExit(1)
    log.info("preflight OK: %d modelos visibles: %s",
             len(models), ", ".join(models) or "(ninguno)")
    if args.model not in models:
        log.warning("preflight: el modelo %r no aparece en /v1/models; "
                    "si usas --served-model-name en vLLM, pasa ese id en --model",
                    args.model)


async def run(args) -> None:
    url = resolve_base_url(args.backend, args.base_url)
    rows = load_jsonl(args.input)
    log.info("inicio: %d turnos | backend=%s | model=%s",
             len(rows), args.backend, args.model)
    log.info("endpoint: %s | concurrencia=%d | max_tokens=%d | temperature=%s",
             url, args.concurrency, args.max_tokens, args.temperature)
    log.info("input=%s | output=%s | resume=%s",
             args.input, args.out, args.resume)

    if args.resume:
        done = load_done(args.out)
        if done:
            rows = [row for row in rows if row["turn_id"] not in done]
            log.info("%d turnos ya presentes en la salida; se omiten", len(done))

    if not rows:
        log.info("nada que generar")
        return

    template_kwargs = parse_kwargs(args.chat_template_args)
    if template_kwargs:
        log.info("chat_template_kwargs=%s", template_kwargs)

    if not args.no_preflight:
        await preflight(args, url)

    sem = asyncio.Semaphore(args.concurrency)
    error_counts: Counter[str] = Counter()
    logged_errors = 0

    async def one(row: dict) -> dict | None:
        nonlocal logged_errors
        async with sem:
            try:
                messages = generation_messages(row["history"], row["query"],
                                               row["passages"])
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
                error_counts[type(e).__name__] += 1
                if logged_errors < args.max_error_logs:
                    logged_errors += 1
                    log.error("turno %s falló (%s): %s", row["turn_id"],
                              type(e).__name__,
                              describe_error(e).replace("\n", " | "))
                elif logged_errors == args.max_error_logs:
                    logged_errors += 1
                    log.error("suprimiendo más errores detallados; "
                              "habrá un resumen al final")
                else:
                    log.debug("turno %s falló (%s): %s", row["turn_id"],
                              type(e).__name__,
                              describe_error(e).replace("\n", " | "))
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
    log.info("listo: %d ok, %d errores en %.1fs (%.2f turnos/s) -> %s",
             n_ok, n_err, elapsed, rate, args.out)
    if error_counts:
        summary = ", ".join(f"{name}={count}"
                            for name, count in error_counts.most_common())
        log.warning("errores por tipo: %s", summary)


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
                         "(p. ej. http://127.0.0.1:8000/v1)")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="peticiones simultáneas (default: 8)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--chat-template-args", default=None,
                    help='kwargs del chat template en JSON, p. ej. '
                         '\'{"enable_thinking": false}\' para Qwen3')
    ap.add_argument("--resume", action="store_true",
                    help="continúa el JSONL de salida omitiendo turn_id ya escritos")
    ap.add_argument("--no-preflight", action="store_true",
                    help="no consulta /v1/models antes de empezar")
    ap.add_argument("--log-level", default="INFO",
                    choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                    help="verbosidad de los logs (default: INFO)")
    ap.add_argument("--max-error-logs", type=int, default=20,
                    help="errores detallados por turno antes de resumir "
                         "(default: 20)")
    args = ap.parse_args()
    if args.concurrency < 1:
        ap.error("--concurrency debe ser >= 1")
    if args.max_error_logs < 0:
        ap.error("--max-error-logs debe ser >= 0")

    setup_logging(args.log_level)
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        log.warning("interrumpido: el JSONL queda parcial; usa --resume "
                    "para continuar")


if __name__ == "__main__":
    main()
