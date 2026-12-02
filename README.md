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

## Notas

- El esquema oficial de submission (JSONL con `turn_id` y `answer`) aún no se ha
  publicado; los JSONL de salida usan `turn_id`, `domain` y `answer`, que es lo
  descrito en el plan de evaluación.
- La división de trabajo es: iterar en `train`, validar en `dev`.
- Para 2c, genera primero un run de recuperación (p. ej. BM25 del starter kit),
  construye pasajes desde tu top-5 en lugar de `gold_doc_ids` y reutiliza
  `generate.py` / `eval_judge.py`.
