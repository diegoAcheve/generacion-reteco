# generation_lab

Laboratorio de experimentos de generación para el **Track 2 (RECOR)** de RETECO / SemEval-2027.

Sub-tracks cubiertos:

- **2b — Generación con pasajes oro**: el sistema recibe la conversación + los pasajes
  gold (`gold_doc_ids`) y genera una respuesta fundamentada. Punto de partida recomendado,
  porque la generación queda aislada de la calidad del recuperador.
- **2c — RAG conversacional** (preparación): la generación consume hasta 5 pasajes
  recuperados por tu propio sistema en lugar de los oro.

## Evaluación

La generación en RETECO se evalúa oficialmente con un **LLM-judge (GPT-4o, prompts
congelados)** sobre 5 dimensiones independientes con rúbrica Likert 1–5:
Correctness, Completeness, Relevance, Conversational coherence, Faithfulness.
Cada puntaje se normaliza como `(score - 1) / 4` y se promedia (macro). Diagnósticos
oficiales adicionales: ROUGE-L, METEOR y BERTScore. **No existe scorer local oficial
de generación**; este laboratorio ofrece una aproximación local:

- `eval_lexical.py` — ROUGE-L, METEOR y BERTScore contra el campo `answer` de
  referencia del benchmark (son los diagnósticos oficiales).
- `eval_judge.py` — juez LLM con 5 prompts separados (uno por dimensión), usando
  **DeepSeek API** o un **modelo local servido con vLLM / llama.cpp** (ambos
  exponen una API compatible con OpenAI).
  Los prompts oficiales aún no se publican; estos son un proxy hasta que salgan.

## Estructura

```text
generation_lab/
├── genlab/
│   ├── data.py       # carga de benchmark, corpus y resolución de pasajes oro
│   ├── llm.py        # cliente OpenAI-compatible (DeepSeek / vLLM / llama.cpp)
│   └── prompts.py    # prompt de generación 2b + 5 prompts del juez
├── scripts/
│   ├── prepare_2b.py   # construye el archivo de prompts (JSONL)
│   ├── generate.py     # corre la generación -> answers.jsonl
│   ├── tune_concurrency.py # barre concurrencia y recomienda el óptimo
│   ├── eval_lexical.py # ROUGE-L / METEOR / BERTScore vs referencia
│   └── eval_judge.py   # juez LLM en 5 dimensiones
├── outputs/            # resultados (gitignored)
└── .env.example
```

## Setup

```bash
cd generation_lab
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # y rellena la clave si usarás DeepSeek
```

Para modelos locales, sirve el modelo con **vLLM** o **llama.cpp** (ambos exponen
una API compatible con OpenAI):

```bash
# vLLM
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000

# llama.cpp
llama-server -m modelo.gguf --port 8080
```

## Flujo típico (sub-track 2b)

```bash
# 1. Construir prompts: turno + historial + pasajes oro
python scripts/prepare_2b.py --data ../reteco_data --split train --domains biology \
    --out outputs/prompts_2b_train.jsonl

# 2. Generar (elige uno de los backends)
python scripts/generate.py --in outputs/prompts_2b_train.jsonl \
    --out outputs/answers_2b_train.jsonl --backend deepseek --model deepseek-chat

python scripts/generate.py --in outputs/prompts_2b_train.jsonl \
    --out outputs/answers_2b_train.jsonl --backend vllm --model Qwen/Qwen2.5-7B-Instruct

# 3. Evaluar
python scripts/eval_lexical.py --answers outputs/answers_2b_train.jsonl \
    --prompts outputs/prompts_2b_train.jsonl
python scripts/eval_judge.py --answers outputs/answers_2b_train.jsonl \
    --prompts outputs/prompts_2b_train.jsonl \
    --backend deepseek --judge-model deepseek-chat
```

Todos los scripts aceptan `--help`. El juez también funciona con vLLM o
llama.cpp (`--backend vllm|llamacpp --judge-model <modelo>`); se recomienda un
modelo más grande como juez si el hardware lo permite.

## Concurrencia y dos modelos (vLLM / DGX Spark)

`generate.py` y `eval_judge.py` usan `AsyncOpenAI` con un semáforo: lanzan
hasta `--concurrency` peticiones en vuelo, escriben cada resultado en cuanto
termina y pueden reanudarse con `--resume`. Eso es lo que satura el batching
continuo de vLLM; el cuello de botella deja de ser el cliente y pasa a ser el
servidor.

`--base-url` permite apuntar generador y juez a puertos distintos sin tocar
`VLLM_BASE_URL`:

```bash
# generador Qwen en :8000 (muchas secuencias)
python scripts/generate.py --in outputs/prompts_2b_train.jsonl \
    --out outputs/answers_2b_train.jsonl \
    --backend vllm --model Qwen/Qwen3.8-27B \
    --chat-template-args '{"enable_thinking": false}' \
    --base-url http://spark:8000/v1 --concurrency 16

# juez gpt-oss-120b en :8001 (reasoning bajo, respuestas cortas)
python scripts/eval_judge.py --answers outputs/answers_2b_train.jsonl \
    --prompts outputs/prompts_2b_train.jsonl \
    --backend vllm --judge-model gpt-oss-120b \
    --base-url http://spark:8001/v1 --concurrency 8 \
    --reasoning-effort low --max-tokens 256 \
    --out outputs/judge_2b_train.jsonl
```

Reglas prácticas:

- `--concurrency` del cliente ≈ `--max-num-seqs` del servidor vLLM. En una DGX
  Spark, para un MoE grande como gpt-oss-120b usa 4–8; para Qwen 8–32 según
  memoria y `--max-num-seqs`.
- El juez hace 5 llamadas por turno y las lanza en paralelo; el semáforo es
  global, así que `--concurrency` es el total en vuelo, no por fila.
- Si el modelo es de razonamiento (gpt-oss), el servidor debe arrancar con
  `--reasoning-parser openai_gptoss` y el cliente con `--reasoning-effort low`.
  Sin el parser, el reasoning puede colarse en `content` y romper el parseo del
  1–5.
- Para Qwen3 con thinking activado por defecto, desactívalo en generación:
  `--chat-template-args '{"enable_thinking": false}'`. Qwen3.8-27B razona en
  `xhigh` por defecto, así que sin esto genera muchos más tokens de la cuenta.
- Ojo con la memoria: Qwen3.8-27B en BF16 pesa ~56 GB y gpt-oss-120b ~65 GB;
  juntos no caben en los ~121 GB usables de una Spark. Cuantiza el generador
  (FP8 ~28 GB o NVFP4) o corre los modelos de a uno.
- Los JSONL se escriben en orden de finalización, no de entrada; la evaluación
  empareja por `turn_id`. Para runs largos, `--resume` omite lo ya escrito.
- `--log-level DEBUG` muestra el endpoint efectivo, cada petición y la cadena
  de causas de los errores. Antes de empezar se consulta `/v1/models`
  (`--no-preflight` lo desactiva); si no conecta, el script aborta con la URL,
  el `request` y la excepción de red subyacente. Los errores por turno se
  limitan con `--max-error-logs` y se resumen por tipo al final.

## Ajuste automático de concurrencia

`scripts/tune_concurrency.py` hace un barrido con los mismos prompts y mide
turnos/s, tokens/s, p50/p95 y errores por nivel:

```bash
python scripts/tune_concurrency.py --in outputs/prompts_2b_train.jsonl \
    --backend vllm --model Qwen/Qwen3.8-27B \
    --base-url http://127.0.0.1:8000/v1 \
    --levels 1,2,4,8,16,32 --requests 32 --max-tokens 256 --runs 2
```

- Usa `--requests` y `--max-tokens` parecidos a tu carga real; con valores
  juguete el óptimo no se parece al del run completo.
- `--runs 2` o `3` reduce ruido; `--target-p95 5` descarta niveles lentos y
  `--json out.json` guarda los resultados.
- El óptimo del cliente está acotado por `--max-num-seqs` del servidor. Si el
  mejor nivel es el máximo probado, sube `--max-num-seqs` en vLLM y repite.
- Mide latencia de servicio, no TTFT/TPOT. Para esos usa `vllm bench serve`
  (`vllm bench serve --help`) contra el mismo endpoint.

## Notas

- El esquema oficial de submission (JSONL con `turn_id` y `answer`) aún no se ha
  publicado; los JSONL de salida usan `turn_id`, `domain` y `answer`, que es lo
  descrito en el plan de evaluación.
- La división de trabajo es: iterar en `train`, validar en `dev`.
- Para 2c, genera primero un run de recuperación (p. ej. BM25 del starter kit),
  construye pasajes desde tu top-5 en lugar de `gold_doc_ids` y reutiliza
  `generate.py` / `eval_judge.py`.
