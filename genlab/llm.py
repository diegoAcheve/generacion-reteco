"""Cliente LLM OpenAI-compatible (sync y async) para DeepSeek o modelos locales.

Backends:

    from genlab.llm import achat
    resp = await achat(backend="vllm", model="Qwen/Qwen3.8-27B", messages=[...])
    resp = await achat(backend="vllm", model="gpt-oss-120b", messages=[...],
                       base_url="http://localhost:8001/v1",
                       chat_template_kwargs={"reasoning_effort": "low"})

Los servidores locales se sirven por tu cuenta:

    # vLLM (un puerto por modelo)
    vllm serve Qwen/Qwen3.8-27B --port 8000

    # llama.cpp
    llama-server -m modelo.gguf --port 8080

Configuración por variables de entorno (ver .env.example):
    DEEPSEEK_API_KEY    - clave de https://platform.deepseek.com/
    VLLM_BASE_URL       - por defecto http://localhost:8000/v1
    LLAMACPP_BASE_URL   - por defecto http://localhost:8080/v1

`base_url` sobreescribe la URL del backend, lo que permite tener generador y
juez en puertos distintos con el mismo backend `vllm`.

Los logs van al logger `genlab.llm`; configura el nivel desde los scripts con
`--log-level DEBUG|INFO|WARNING|ERROR`.
"""

import asyncio
import logging
import os
import random
import time

from dotenv import load_dotenv
from openai import (
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    PermissionDeniedError,
)

load_dotenv()

log = logging.getLogger(__name__)

LOCAL_BACKENDS = ("vllm", "llamacpp")

BASE_URLS = {
    "deepseek": "https://api.deepseek.com",
    "vllm": os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
    "llamacpp": os.environ.get("LLAMACPP_BASE_URL", "http://localhost:8080/v1"),
}

_sync_clients: dict[tuple[str, str], OpenAI] = {}
_async_clients: dict[tuple[str, str], AsyncOpenAI] = {}

_NON_RETRYABLE = (
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    PermissionDeniedError,
)

# Evita inundar la consola si el servidor está caído y hay miles de turnos.
_MAX_RETRY_LOGS = 20
_MAX_FINAL_LOGS = 20
_retry_logs = 0
_final_logs = 0
_connected_urls: set[str] = set()


def resolve_base_url(backend: str, base_url: str | None = None) -> str:
    if backend not in BASE_URLS:
        raise ValueError(
            f"backend desconocido: {backend!r} (usa deepseek|vllm|llamacpp)")
    return base_url or BASE_URLS[backend]


def describe_error(exc: BaseException) -> str:
    """Cadena de causas + URL de la petición, para diagnosticar Connection error."""
    lines = [f"{type(exc).__name__}: {exc}"]
    seen = {id(exc)}
    cause = exc.__cause__ or exc.__context__
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        lines.append(f"  causa: {type(cause).__name__}: {cause}")
        cause = cause.__cause__ or cause.__context__
    request = getattr(exc, "request", None)
    if request is not None:
        method = getattr(request, "method", "?")
        url = getattr(request, "url", "?")
        lines.append(f"  request: {method} {url}")
    return "\n".join(lines)


def _client_kwargs(backend: str, base_url: str) -> dict:
    kwargs = {"base_url": base_url, "timeout": 600.0, "max_retries": 0}
    if backend == "deepseek":
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY no definida (exportala o usa .env)")
        kwargs["api_key"] = key
    else:
        kwargs["api_key"] = "local"  # requerido por el SDK, ignorado localmente
    return kwargs


def get_client(backend: str, base_url: str | None = None) -> OpenAI:
    url = resolve_base_url(backend, base_url)
    cache_key = (backend, url)
    if cache_key not in _sync_clients:
        _sync_clients[cache_key] = OpenAI(**_client_kwargs(backend, url))
    return _sync_clients[cache_key]


def get_async_client(backend: str, base_url: str | None = None) -> AsyncOpenAI:
    url = resolve_base_url(backend, base_url)
    cache_key = (backend, url)
    if cache_key not in _async_clients:
        _async_clients[cache_key] = AsyncOpenAI(**_client_kwargs(backend, url))
    return _async_clients[cache_key]


async def list_models(backend: str, base_url: str | None = None) -> list[str]:
    """Preflight: consulta /v1/models con el mismo cliente y red que achat()."""
    url = resolve_base_url(backend, base_url)
    log.debug("GET %s/models", url)
    client = get_async_client(backend, base_url)
    response = await client.models.list()
    return [model.id for model in response.data]


def _extra_body(backend: str, chat_template_kwargs: dict | None) -> dict:
    if chat_template_kwargs and backend in LOCAL_BACKENDS:
        return {"extra_body": {"chat_template_kwargs": chat_template_kwargs}}
    return {}


def _retry_delay(attempt: int) -> float:
    return min(2 ** attempt, 30) + random.uniform(0, 0.5)


def _log_retry(attempt: int, retries: int, url: str, exc: Exception) -> None:
    global _retry_logs
    message = describe_error(exc).replace("\n", " | ")
    if _retry_logs < _MAX_RETRY_LOGS:
        _retry_logs += 1
        log.warning("intento %d/%d falló en %s: %s",
                    attempt + 1, retries, url, message)
    else:
        log.debug("intento %d/%d falló en %s: %s",
                  attempt + 1, retries, url, message)


def _log_final(backend: str, model: str, url: str, exc: Exception) -> None:
    global _final_logs
    if _final_logs < _MAX_FINAL_LOGS:
        _final_logs += 1
        log.error("falló %s/%s en %s:\n%s",
                  backend, model, url, describe_error(exc))
    else:
        log.debug("falló %s/%s en %s: %s",
                  backend, model, url, describe_error(exc).replace("\n", " | "))


def _log_success(backend: str, model: str, url: str, elapsed: float) -> None:
    if url not in _connected_urls:
        _connected_urls.add(url)
        log.info("conexión OK a %s (%s/%s)", url, backend, model)
    log.debug("ok %s/%s en %.2fs (%s)", backend, model, elapsed, url)


def chat(
    backend: str,
    model: str,
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 1024,
    max_retries: int = 4,
    base_url: str | None = None,
    chat_template_kwargs: dict | None = None,
) -> str:
    """Una llamada de chat síncrona; devuelve el contenido textual."""
    url = resolve_base_url(backend, base_url)
    client = get_client(backend, base_url)
    extra = _extra_body(backend, chat_template_kwargs)
    retries = max(1, max_retries)
    for attempt in range(retries):
        start = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **extra,
            )
            content = (resp.choices[0].message.content or "").strip()
            if not content:
                raise RuntimeError("respuesta vacía (¿max_tokens agotado?)")
            _log_success(backend, model, url, time.perf_counter() - start)
            return content
        except _NON_RETRYABLE as e:
            log.error("error no reintentable %s/%s en %s: %s",
                      backend, model, url, describe_error(e))
            raise
        except Exception as e:
            if attempt == retries - 1:
                _log_final(backend, model, url, e)
                raise
            _log_retry(attempt, retries, url, e)
            time.sleep(_retry_delay(attempt))
    raise RuntimeError("inalcanzable")


async def achat(
    backend: str,
    model: str,
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 1024,
    max_retries: int = 4,
    base_url: str | None = None,
    chat_template_kwargs: dict | None = None,
) -> str:
    """Una llamada de chat asíncrona; seguro para ejecutar en paralelo."""
    url = resolve_base_url(backend, base_url)
    client = get_async_client(backend, base_url)
    extra = _extra_body(backend, chat_template_kwargs)
    retries = max(1, max_retries)
    for attempt in range(retries):
        start = time.perf_counter()
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **extra,
            )
            content = (resp.choices[0].message.content or "").strip()
            if not content:
                raise RuntimeError("respuesta vacía (¿max_tokens agotado?)")
            _log_success(backend, model, url, time.perf_counter() - start)
            return content
        except _NON_RETRYABLE as e:
            log.error("error no reintentable %s/%s en %s: %s",
                      backend, model, url, describe_error(e))
            raise
        except Exception as e:
            if attempt == retries - 1:
                _log_final(backend, model, url, e)
                raise
            _log_retry(attempt, retries, url, e)
            await asyncio.sleep(_retry_delay(attempt))
    raise RuntimeError("inalcanzable")
