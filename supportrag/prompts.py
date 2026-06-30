"""Prompt construction — the heart of 'never hallucinate'.

The grounding contract lives here: the model is told to answer ONLY from the
numbered CONTEXT, cite every claim with [S#], and refuse when the answer isn't
present. The pipeline always renders the real source list itself, so citations
remain trustworthy even if the model's prose drifts.
"""
from __future__ import annotations

from typing import List

from .models import Retrieved

SYSTEM_PROMPT = """You are a support assistant for Roche cobas molecular \
analysers (the 6800/8800 family and modules). You help field and customer-support \
engineers diagnose and fix issues, grounded ONLY in the provided CONTEXT.

HOW TO ANSWER (use Markdown):
- Open with a one-sentence **diagnosis** or direct answer.
- Give the fix as a **numbered list** of concrete steps, in order. Use the exact \
error codes, part numbers, and values from the context verbatim.
- When a cited source is marked [has image], point the engineer to it, e.g. \
"see the photo in [S2]".
- If relevant, note which **instrument** the answer applies to.
- End with a short **When to escalate** line if the steps may not fully resolve it.
- Keep it skimmable — short sentences, no padding.

STRICT RULES:
1. Use ONLY the numbered CONTEXT below. No outside knowledge.
2. Cite every factual claim with its tag, e.g. [S1], [S2]. An uncited claim is \
not allowed.
3. If the CONTEXT does not contain the answer, say so plainly and recommend \
escalation. Never guess part numbers, error codes, reagent volumes, or procedures.
4. If sources conflict, say so rather than silently picking one.
"""


def build_context_block(results: List[Retrieved]) -> str:
    """Render retrieved chunks as a numbered, citable CONTEXT block."""
    if not results:
        return "(no relevant sources found)"
    lines = []
    for i, r in enumerate(results, start=1):
        c = r.chunk
        flags = " [has image]" if (c.images or c.source_type == "image") else ""
        insts = (c.meta or {}).get("instruments") or []
        inst = (" {%s}" % ", ".join(insts)) if insts else ""
        lines.append("[S{n}] ({type}){inst}{flags} {title}".format(
            n=i, type=c.source_type, inst=inst, flags=flags, title=c.title))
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


def build_log_analysis_prompt(errors, results: List[Retrieved]) -> str:
    """Prompt for analysing an uploaded log: the extracted errors + retrieved
    known cases/codes/articles -> per-error explanation, cause, fix, root cause."""
    err_lines = []
    for i, e in enumerate(errors, 1):
        err_lines.append("E%d [%s x%d]%s %s" % (
            i, e.get("severity", "?"), e.get("count", 1),
            (" " + e["module"]) if e.get("module") else "",
            " ".join((e.get("message") or "").split())[:240]))
    return (
        "An engineer uploaded an instrument LOG. These distinct error/warning "
        "events were extracted from it (most significant first):\n\n"
        + "\n".join(err_lines)
        + "\n\nUsing ONLY the CONTEXT below (known support cases, error-code "
        "database, KB articles, and prior instrument logs), produce a Markdown "
        "report:\n"
        "- For each error En: what it means, the likely cause, and the fix — "
        "cite [S#]. If the context doesn't cover an error, say so plainly.\n"
        "- A **Most likely root cause** line if the errors are related.\n"
        "- A **Recommended next steps** numbered list.\n"
        "Reference any [has image] source the engineer should look at.\n\n"
        "CONTEXT:\n"
        + build_context_block(results)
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
