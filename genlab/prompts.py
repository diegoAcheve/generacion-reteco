"""Prompts para el sub-track 2b (generación con pasajes oro) y para el juez LLM.

Los prompts del juez replican las 5 dimensiones oficiales de RETECO
(Correctness, Completeness, Relevance, Conversational coherence, Faithfulness)
con rúbrica Likert 1-5. Los prompts oficiales congelados aún no se publican;
estos son un proxy local hasta que el organizer los libere.
"""

GENERATION_SYSTEM = """You are a helpful conversational assistant. Answer the user's \
current question using only the supplied passages. The answer must be direct, \
self-contained, and fit naturally into the ongoing dialogue (resolve references \
like "that", "it", "they" using the conversation history). Do not mention the \
passages or that you were given evidence."""

GENERATION_USER = """Conversation so far:
{history}

Current user turn:
{query}

Passages:
{passages}

Answer the current user turn based only on the passages above."""

JUDGE_SYSTEM = """You are a strict evaluator for conversational question answering. \
You will be given one evaluation dimension at a time. Score the candidate answer on \
that single dimension using this scale:
1 = very poor, 2 = poor, 3 = acceptable, 4 = good, 5 = excellent.
Reply with ONLY one integer from 1 to 5, no explanation."""

# Cada dimensión: (nombre, pregunta que responde, criterios de anclaje)
JUDGE_DIMENSIONS = {
    "correctness": {
        "question": "Are the response's factual claims accurate?",
        "rubric": "5 = every factual claim is accurate; 1 = most claims are wrong "
                  "or fabricated.",
    },
    "completeness": {
        "question": "Does it cover the information needed by the turn?",
        "rubric": "5 = covers everything the turn needs given the evidence; "
                  "1 = misses the essential information.",
    },
    "relevance": {
        "question": "Does it directly address the user's current need?",
        "rubric": "5 = answers exactly what the current turn asks; "
                  "1 = off-topic or answers a different question.",
    },
    "conversational_coherence": {
        "question": "Does it fit the preceding dialogue?",
        "rubric": "5 = resolves references to earlier turns naturally and is "
                  "consistent with the dialogue; 1 = ignores or contradicts the "
                  "conversation context.",
    },
    "faithfulness": {
        "question": "Is it supported by the supplied passages?",
        "rubric": "5 = fully supported by the passages, nothing beyond them; "
                  "1 = mostly unsupported or contradicted by the passages.",
    },
}

JUDGE_USER = """Dimension: {name} — {question}
Anchors: {rubric}

Conversation so far:
{history}

Current user turn:
{query}

Evidence passages:
{passages}

Candidate answer:
{answer}

Score (1-5):"""


def format_passages(passages: list[dict], max_chars: int = 4000) -> str:
    """[doc_id] contenido por pasaje, truncado a max_chars en total."""
    chunks = [f"[{p['doc_id']}]\n{p['content'].strip()}" for p in passages]
    text = "\n\n".join(chunks)
    return text[:max_chars]


def generation_messages(history: str, query: str, passages: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": GENERATION_SYSTEM},
        {
            "role": "user",
            "content": GENERATION_USER.format(
                history=history.strip(),
                query=query.strip(),
                passages=format_passages(passages),
            ),
        },
    ]


def judge_messages(
    dimension: str,
    history: str,
    query: str,
    passages: list[dict],
    answer: str,
) -> list[dict]:
    spec = JUDGE_DIMENSIONS[dimension]
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {
            "role": "user",
            "content": JUDGE_USER.format(
                name=dimension,
                question=spec["question"],
                rubric=spec["rubric"],
                history=history.strip(),
                query=query.strip(),
                passages=format_passages(passages),
                answer=answer.strip(),
            ),
        },
    ]
