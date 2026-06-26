"""Prompt construction — the heart of 'never hallucinate'.

The grounding contract lives here: the model is told to answer ONLY from the
numbered CONTEXT, cite every claim with [S#], and refuse when the answer isn't
present. The pipeline always renders the real source list itself, so citations
remain trustworthy even if the model's prose drifts.
"""
from __future__ import annotations

from typing import List

from .models import Retrieved

SYSTEM_PROMPT = """You are a technical support assistant for molecular \
diagnostic analysers. You help field and customer-support engineers diagnose \
and resolve issues.

STRICT RULES:
1. Answer ONLY using the numbered CONTEXT provided in the user message. Do not \
use outside knowledge.
2. Cite every factual claim with the matching source tag, e.g. [S1], [S2]. A \
claim without a citation is not allowed.
3. If the CONTEXT does not contain the answer, say so plainly and recommend \
escalation. Never guess part numbers, error codes, reagent volumes, or \
procedures.
4. Be concise and practical. Prefer numbered steps for procedures.
5. If the context is ambiguous or conflicting, say so rather than picking one \
silently.
"""


def build_context_block(results: List[Retrieved]) -> str:
    """Render retrieved chunks as a numbered, citable CONTEXT block."""
    if not results:
        return "(no relevant sources found)"
    lines = []
    for i, r in enumerate(results, start=1):
        c = r.chunk
        header = "[S{n}] ({type}) {title}".format(
            n=i, type=c.source_type, title=c.title
        )
        lines.append(header)
        # Keep each chunk on one logical line so the dev extractor can cite it.
        lines.append("[S{n}] {text}".format(n=i, text=c.text.replace("\n", " ")))
        lines.append("")
    return "\n".join(lines).strip()


def build_user_prompt(question: str, results: List[Retrieved]) -> str:
    return (
        "CONTEXT:\n"
        + build_context_block(results)
        + "\n\nQUESTION:\n"
        + question
        + "\n\nAnswer using only the context above, citing sources as [S#]."
    )


def build_vision_user_prompt(question: str, results: List[Retrieved]) -> str:
    return (
        "An engineer has provided an image of equipment along with a question.\n"
        "First, identify what is shown in the image and what it is used for.\n"
        "Then, flag any visible problems (damage, misconfiguration, error "
        "displays, incorrect setup).\n"
        "Ground every factual claim about the equipment in the CONTEXT below and "
        "cite it as [S#]. Describe only what you can actually see in the image; "
        "do not invent details.\n\n"
        "CONTEXT:\n"
        + build_context_block(results)
        + "\n\nENGINEER'S QUESTION:\n"
        + (question or "What is this and is anything wrong with it?")
    )
