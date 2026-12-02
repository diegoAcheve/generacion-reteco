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
"""

import asyncio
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


def _resolve_base_url(backend: str, base_url: str | None) -> str:
    if backend not in BASE_URLS:
        raise ValueError(
            f"backend desconocido: {backend!r} (usa deepseek|vllm|llamacpp)")
    return base_url or BASE_URLS[backend]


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
    url = _resolve_base_url(backend, base_url)
    cache_key = (backend, url)
    if cache_key not in _sync_clients:
        _sync_clients[cache_key] = OpenAI(**_client_kwargs(backend, url))
    return _sync_clients[cache_key]


def get_async_client(backend: str, base_url: str | None = None) -> AsyncOpenAI:
    url = _resolve_base_url(backend, base_url)
    cache_key = (backend, url)
    if cache_key not in _async_clients:
        _async_clients[cache_key] = AsyncOpenAI(**_client_kwargs(backend, url))
    return _async_clients[cache_key]


def _extra_body(backend: str, chat_template_kwargs: dict | None) -> dict:
    if chat_template_kwargs and backend in LOCAL_BACKENDS:
        return {"extra_body": {"chat_template_kwargs": chat_template_kwargs}}
    return {}


def _retry_delay(attempt: int) -> float:
    return min(2 ** attempt, 30) + random.uniform(0, 0.5)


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
    client = get_client(backend, base_url)
    extra = _extra_body(backend, chat_template_kwargs)
    for attempt in range(max(1, max_retries)):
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
            return content
        except _NON_RETRYABLE:
            raise
        except Exception:
            if attempt == max(1, max_retries) - 1:
                raise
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
    client = get_async_client(backend, base_url)
    extra = _extra_body(backend, chat_template_kwargs)
    for attempt in range(max(1, max_retries)):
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
            return content
        except _NON_RETRYABLE:
            raise
        except Exception:
            if attempt == max(1, max_retries) - 1:
                raise
            await asyncio.sleep(_retry_delay(attempt))
    raise RuntimeError("inalcanzable")
