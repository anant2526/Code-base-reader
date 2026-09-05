"""Assemble the retrieved code into a prompt and get an answer.

If an LLM key is set (Anthropic or OpenAI) we call the model. If not, we print
the exact prompt that WOULD be sent — so the tool is useful and inspectable
with no keys at all.
"""
from __future__ import annotations

from .store import Hit

SYSTEM = (
    "You are a precise code explainer. Answer ONLY using the code provided. "
    "If a detail isn't shown in the code, say so rather than guessing. "
    "Cite every claim as file:line."
)


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for h in hits:
        blocks.append(f"### {h.qualified_name}  ({h.location})\n```python\n{h.source}\n```")
    return "\n\n".join(blocks)


def build_prompt(query: str, hits: list[Hit]) -> str:
    return (
        f"# Question\n{query}\n\n"
        f"# Retrieved code (top {len(hits)} matches)\n{build_context(hits)}\n\n"
        f"# Task\nAnswer the question using only the code above. Cite file:line for each claim."
    )


def answer(query: str, hits: list[Hit], settings) -> str:
    prompt = build_prompt(query, hits)

    if settings.gemini_api_key:
        try:
            from google import genai
            client = genai.Client(api_key=settings.gemini_api_key)
            chat = client.chats.create(
                model=settings.llm_model_gemini,
                config={"system_instruction": SYSTEM},
            )
            res = chat.send_message(prompt)
            return res.text
        except Exception as e:  # noqa: BLE001 - surface the error, keep the preview
            return f"[Gemini call failed: {e}]\n\n{_preview(prompt)}"

    if settings.anthropic_api_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
            msg = client.messages.create(
                model=settings.llm_model_anthropic, max_tokens=1024,
                system=SYSTEM, messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        except Exception as e:  # noqa: BLE001 - surface the error, keep the preview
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

    return _preview(prompt)


def _preview(prompt: str) -> str:
    return (
        "No LLM API key set — here is the prompt that WOULD be sent to the model.\n"
        "Set ANTHROPIC_API_KEY or OPENAI_API_KEY in .env to get a real answer.\n"
        + "=" * 72 + "\n" + prompt
    )
