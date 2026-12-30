"""Assemble retrieved code into a grounded prompt and get an answer.

Works for both retrieval modes: `build_context` renders naive Hits,
`build_context_items` renders the role-labeled ContextItems from Phase 3. Both
produce a context string that `answer()` wraps in a grounded prompt.

If an LLM key is set (Anthropic / OpenAI / Gemini) we call the model; otherwise
we print the exact prompt that would be sent, so the tool is usable with no keys.
"""
from __future__ import annotations

SYSTEM = (
    "You are a precise code explainer. Answer ONLY using the code provided. "
    "If a detail isn't shown in the code, say so rather than guessing. "
    "Cite every claim as file:line."
)

_ROLE = {
    "anchor": "ANCHOR — the function the question is about",
    "match": "related match (semantic)",
    "dependency": "dependency — called by the anchor",
    "deep-dep": "indirect dependency (signature only)",
    "class": "class context",
    "caller": "caller — uses the anchor",
}


def build_context(hits) -> str:
    """Render naive Hits (Phase 1 baseline)."""
    return "\n\n".join(
        f"### {h.qualified_name}  ({h.location})\n```python\n{h.source}\n```"
        for h in hits
    )


def build_context_items(items) -> str:
    """Render Phase 3 ContextItems, labeled by why each was included."""
    return "\n\n".join(
        f"### {it.qualified_name}  ({it.location})  — {_ROLE.get(it.role, it.role)}\n"
        f"```python\n{it.source}\n```"
        for it in items
    )


def build_prompt(query: str, context: str) -> str:
    return (
        f"# Question\n{query}\n\n"
        f"# Code in scope\n{context}\n\n"
        f"# Task\nAnswer the question using only the code above. "
        f"Explain the flow and cite file:line for each claim."
    )


def answer(query: str, context: str, settings) -> str:
    prompt = build_prompt(query, context)

    if settings.anthropic_api_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
            msg = client.messages.create(
                model=settings.llm_model_anthropic, max_tokens=1024,
                system=SYSTEM, messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        except Exception as e:  # noqa: BLE001
            return f"[Anthropic call failed: {e}]\n\n{_preview(prompt)}"

    if settings.openai_api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.openai_api_key)
            res = client.chat.completions.create(
                model=settings.llm_model_openai,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": prompt}],
            )
            return res.choices[0].message.content
        except Exception as e:  # noqa: BLE001
            return f"[OpenAI call failed: {e}]\n\n{_preview(prompt)}"

    if settings.gemini_api_key:
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=settings.gemini_api_key)
            res = client.models.generate_content(
                model=settings.gemini_model, contents=prompt,
                config=types.GenerateContentConfig(system_instruction=SYSTEM),
            )
            return res.text
        except Exception as e:  # noqa: BLE001
            return f"[Gemini call failed: {e}]\n\n{_preview(prompt)}"

    return _preview(prompt)


def _preview(prompt: str) -> str:
    return (
        "No LLM API key set — here is the prompt that WOULD be sent to the model.\n"
        "Set ANTHROPIC_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY in .env for a real answer.\n"
        + "=" * 72 + "\n" + prompt
    )
