"""The plain Phase 1 prompt: answer from the retrieved passages, or say you don't know.

Deliberately naive. Retrieved text goes into the prompt as it is, with no untrusted-data wrapping
(that defence is Phase 5, and adding it now would hide what it adds). The model gets no tools.
"""

from collections.abc import Sequence

from src.retrieval.vector import SearchHit

ABSTAIN_REPLY = "I don't know."

# Part of the answer cache key. Bump it whenever SYSTEM_PROMPT or build_prompt changes.
ANSWER_PROMPT_VERSION = "v1"

SYSTEM_PROMPT = (
    "You answer questions using only the context provided with the question. "
    f"If the context does not contain the answer, reply exactly: {ABSTAIN_REPLY} "
    "Otherwise answer concisely and precisely, and give any figures exactly as written in "
    "the context."
)


def format_pages(pages: Sequence[int]) -> str:
    """'page 7', 'pages 4-5' for a run of pages, or 'pages 4, 9' when they are not consecutive."""
    ordered = sorted(set(pages))
    if len(ordered) == 1:
        return f"page {ordered[0]}"
    if ordered == list(range(ordered[0], ordered[-1] + 1)):
        return f"pages {ordered[0]}-{ordered[-1]}"
    return "pages " + ", ".join(str(p) for p in ordered)


def build_prompt(question: str, hits: Sequence[SearchHit]) -> tuple[str, str]:
    """The (system, user) messages: the passages, each labelled by source, then the question."""
    passages = [
        f"[Source {hit.rank}: {hit.document}, {format_pages(hit.pages)}]\n{hit.text}"
        for hit in hits
    ]
    user = "Context:\n\n" + "\n\n".join(passages) + f"\n\nQuestion: {question}"
    return SYSTEM_PROMPT, user


def is_abstention(text: str) -> bool:
    """True if the reply says the context does not contain the answer.

    The prompt asks for exactly "I don't know." A reply that starts that way counts, even if the
    model adds an explanation after it.
    """
    normalized = text.strip().replace("’", "'").casefold()
    return normalized.startswith(("i don't know", "i do not know"))
