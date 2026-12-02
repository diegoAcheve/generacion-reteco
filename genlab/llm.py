"""Cliente LLM OpenAI-compatible para DeepSeek (API) o modelos locales.

Backends:

    from genlab.llm import chat
    resp = chat(backend="deepseek", model="deepseek-chat", messages=[...])
    resp = chat(backend="vllm", model="Qwen/Qwen2.5-7B-Instruct", messages=[...])
    resp = chat(backend="llamacpp", model="qwen2.5-7b-instruct", messages=[...])

Los servidores locales se sirven por tu cuenta:

    # vLLM
    vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000

    # llama.cpp
    llama-server -m modelo.gguf --port 8080

Configuración por variables de entorno (ver .env.example):
    DEEPSEEK_API_KEY    - clave de https://platform.deepseek.com/
    VLLM_BASE_URL       - por defecto http://localhost:8000/v1
    LLAMACPP_BASE_URL   - por defecto http://localhost:8080/v1
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LOCAL_BACKENDS = ("vllm", "llamacpp")

BASE_URLS = {
    "deepseek": "https://api.deepseek.com",
    "vllm": os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
    "llamacpp": os.environ.get("LLAMACPP_BASE_URL", "http://localhost:8080/v1"),
}

_client_cache: dict[str, OpenAI] = {}


def get_client(backend: str) -> OpenAI:
    if backend not in BASE_URLS:
        raise ValueError(
            f"backend desconocido: {backend!r} (usa deepseek|vllm|llamacpp)")
    if backend not in _client_cache:
        kwargs = {"base_url": BASE_URLS[backend], "timeout": 600.0}
        if backend == "deepseek":
            key = os.environ.get("DEEPSEEK_API_KEY")
            if not key:
                raise RuntimeError("DEEPSEEK_API_KEY no definida (exportala o usa .env)")
            kwargs["api_key"] = key
        else:
            kwargs["api_key"] = "local"  # requerido por el SDK, ignorado localmente
        _client_cache[backend] = OpenAI(**kwargs)
    return _client_cache[backend]


def chat(
    backend: str,
    model: str,
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 1024,
    max_retries: int = 4,
) -> str:
    """Una llamada de chat; devuelve el contenido textual de la respuesta."""
    client = get_client(backend)
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            if attempt == max_retries - 1:
                raise
    raise RuntimeError("inalcanzable")
