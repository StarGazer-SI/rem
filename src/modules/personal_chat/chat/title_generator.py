from collections.abc import Sequence
import json
import re

from loguru import logger
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field

from clients.openai_client import get_llm_client, parse_structured_completion
from core.runtime_config import get_runtime_config
from modules.router.personal_chat.multimodal import DEFAULT_ATTACHMENT_PROMPT

DEFAULT_CONVERSATION_TITLE = "New Chat"

_GENERIC_PLACEHOLDER_TITLES: frozenset[str] = frozenset(
    {
        "new chat",
        "new conversation",
        "untitled",
        "untitled chat",
        "untitled conversation",
        "chat",
        "conversation",
    }
)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_LEADING_MARKDOWN_RE = re.compile(r"^(?:[#>•]+|\-\s+|\*\s+)+")
_LEADING_LABEL_RE = re.compile(
    r"^(?:conversation\s+title|chat\s+title|title|topic|subject)\s*[:\-–—]\s*",
    re.IGNORECASE,
)
_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|greetings|rem)"
    r"(?:\s+rem)?[\s,!.\-–—]*)+",
    re.IGNORECASE,
)
_POLITE_REQUEST_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+|help\s+me\s+|i\s+need\s+help\s+(?:with\s+)?)+",
    re.IGNORECASE,
)

_SYSTEM_INSTRUCTION = (
    "Generate a short, clear, descriptive conversation title for a chat thread based on its opening topic.\n"
    "Rules:\n"
    "- Keep it concise: 3 to 6 words (maximum 60 characters).\n"
    "- Capture the core subject or intent cleanly, like ChatGPT or Gemini chat titles.\n"
    "- Match the language of the user's message.\n"
    "- Do NOT wrap the title in quotes, do NOT use markdown, do NOT add prefixes like 'Title:', "
    "and do NOT end with a period."
)

_FALLBACK_SYSTEM_INSTRUCTION = (
    f'{_SYSTEM_INSTRUCTION}\nReturn ONLY valid JSON: {{"title": "<short topic title>"}}.'
)


class _ConversationTitleWire(BaseModel):
    """Strict OpenAI json_schema wire model for conversation title generation."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(
        description="Concise 3-6 word topic title (max 60 chars) without quotes or trailing punctuation."
    )


def is_default_conversation_title(title: str | None) -> bool:
    """Return True when ``title`` is blank or still the default placeholder ('New Chat')."""
    if title is None:
        return True
    cleaned = title.strip()
    if not cleaned:
        return True
    return cleaned.lower() == DEFAULT_CONVERSATION_TITLE.lower()


def _truncate_word_boundary(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars]
    last_space = clipped.rfind(" ")
    if last_space >= max(12, int(max_chars * 0.6)):
        clipped = clipped[:last_space]
    return clipped.rstrip(" .,;:-–—/")


def sanitize_generated_title(
    raw: str | None,
    *,
    max_chars: int = 80,
) -> str | None:
    """Clean raw LLM/fallback text into a crisp single-line conversation title."""
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None

    # Use first non-empty line if the model emitted multiple lines
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    text = lines[0]

    text = _LEADING_MARKDOWN_RE.sub("", text).strip()
    text = _LEADING_LABEL_RE.sub("", text).strip()

    # Strip matching surrounding quotes, backticks, or markdown bold/italic wrappers
    quote_pairs = [
        ("**", "**"),
        ("__", "__"),
        ("*", "*"),
        ('"', '"'),
        ("'", "'"),
        ("`", "`"),
        ("“", "”"),
        ("‘", "’"),
    ]
    text = text.rstrip(" .,:;-–—")
    changed = True
    while changed and len(text) >= 2:
        changed = False
        for left, right in quote_pairs:
            if (
                len(text) > len(left) + len(right)
                and text.startswith(left)
                and text.endswith(right)
            ):
                text = text[len(left) : -len(right)].strip()
                changed = True

    text = " ".join(text.split())
    text = text.rstrip(" .,:;-–—")
    text = _truncate_word_boundary(text, max_chars=max_chars)
    text = text.strip()

    if not text or text.lower() in _GENERIC_PLACEHOLDER_TITLES:
        return None
    return text


def derive_fallback_title(
    *,
    user_query: str = "",
    attachment_filenames: Sequence[str] | None = None,
    assistant_answer: str | None = None,
    max_chars: int = 64,
) -> str:
    """Deterministic zero-network fallback title derived from query, attachments, or answer."""
    raw_query = (user_query or "").strip()
    if raw_query and raw_query != DEFAULT_ATTACHMENT_PROMPT:
        first_line = next(
            (line.strip() for line in raw_query.splitlines() if line.strip()),
            "",
        )
        candidate = first_line
        stripped_greeting = _LEADING_FILLER_RE.sub("", candidate).strip()
        if len(stripped_greeting) >= 4:
            candidate = stripped_greeting
        stripped_polite = _POLITE_REQUEST_RE.sub("", candidate).strip()
        if len(stripped_polite) >= 4:
            candidate = stripped_polite
        # Keep only the first sentence if the prompt is multi-sentence
        sentence_split = re.split(r"(?<=[.!?])\s+", candidate, maxsplit=1)
        if sentence_split and len(sentence_split[0].strip()) >= 4:
            candidate = sentence_split[0].strip()
        # Capitalize first letter if lowercased after stripping filler
        if candidate and candidate[0].islower():
            candidate = candidate[0].upper() + candidate[1:]
        cleaned = sanitize_generated_title(candidate, max_chars=max_chars)
        if cleaned:
            return cleaned

    files = [f.strip() for f in (attachment_filenames or []) if f and f.strip()]
    if files:
        if len(files) == 1:
            cleaned_file = sanitize_generated_title(files[0], max_chars=max_chars)
            if cleaned_file:
                return cleaned_file
        else:
            combined = f"{files[0]} & {len(files) - 1} more"
            cleaned_files = sanitize_generated_title(combined, max_chars=max_chars)
            if cleaned_files:
                return cleaned_files

    raw_answer = (assistant_answer or "").strip()
    if raw_answer:
        first_answer_line = next(
            (line.strip() for line in raw_answer.splitlines() if line.strip()),
            "",
        )
        cleaned_answer = sanitize_generated_title(first_answer_line, max_chars=max_chars)
        if cleaned_answer:
            return cleaned_answer

    return DEFAULT_CONVERSATION_TITLE


class ConversationTitleGenerator:
    """Lightweight async LLM title generator modeled after ChatGPT / Gemini auto-naming."""

    def __init__(
        self,
        *,
        client: AsyncOpenAI | None = None,
        model_name: str | None = None,
        timeout: float = 12.0,
    ) -> None:
        self._client = client
        self._model_name = model_name
        self.timeout = timeout

    def _resolve_client(self) -> AsyncOpenAI:
        return self._client if self._client is not None else get_llm_client()

    def _resolve_model(self) -> str:
        if self._model_name and self._model_name.strip():
            return self._model_name.strip()
        return get_runtime_config().models_active.resolved_router_model

    @staticmethod
    def _build_user_prompt(
        *,
        user_query: str,
        assistant_answer: str | None = None,
        attachment_filenames: Sequence[str] | None = None,
    ) -> str:
        parts: list[str] = []
        cleaned_query = (user_query or "").strip()
        if cleaned_query and cleaned_query != DEFAULT_ATTACHMENT_PROMPT:
            parts.append(f"User message:\n{cleaned_query[:1200]}")

        files = [f.strip() for f in (attachment_filenames or []) if f and f.strip()]
        if files:
            parts.append("Attached files: " + ", ".join(files[:5]))

        cleaned_answer = (assistant_answer or "").strip()
        if cleaned_answer:
            parts.append(f"Assistant reply excerpt:\n{cleaned_answer[:600]}")

        return "\n\n".join(parts)

    @staticmethod
    def _extract_title_from_raw(raw_content: str) -> str | None:
        cleaned = _JSON_FENCE_RE.sub("", raw_content.strip()).strip()
        if not cleaned:
            return None
        try:
            data = json.loads(cleaned)
            if isinstance(data, dict) and isinstance(data.get("title"), str):
                return sanitize_generated_title(data["title"])
        except (ValueError, TypeError):
            pass
        return sanitize_generated_title(cleaned)

    async def generate_title(
        self,
        *,
        user_query: str = "",
        assistant_answer: str | None = None,
        attachment_filenames: Sequence[str] | None = None,
    ) -> str:
        """Generate a concise topic title for the opening turn; always falls back safely."""
        user_prompt = self._build_user_prompt(
            user_query=user_query,
            assistant_answer=assistant_answer,
            attachment_filenames=attachment_filenames,
        )
        if not user_prompt:
            return derive_fallback_title(
                user_query=user_query,
                attachment_filenames=attachment_filenames,
                assistant_answer=assistant_answer,
            )

        try:
            client = self._resolve_client()
            model = self._resolve_model()
            parsed, raw_content = await parse_structured_completion(
                client,
                model=model,
                messages=[
                    {"role": "system", "content": _SYSTEM_INSTRUCTION},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=_ConversationTitleWire,
                fallback_system_instruction=_FALLBACK_SYSTEM_INSTRUCTION,
                temperature=0.2,
                max_tokens=128,
                timeout=self.timeout,
            )
            candidate: str | None = None
            if isinstance(parsed, _ConversationTitleWire):
                candidate = sanitize_generated_title(parsed.title)
            elif parsed is not None and hasattr(parsed, "title"):
                candidate = sanitize_generated_title(str(getattr(parsed, "title")))
            if candidate is None and raw_content:
                candidate = self._extract_title_from_raw(raw_content)
            if candidate:
                return candidate
        except Exception as exc:
            logger.warning(
                "Conversation auto-title generation failed ({}: {}); using fallback.",
                type(exc).__name__,
                exc,
            )

        return derive_fallback_title(
            user_query=user_query,
            attachment_filenames=attachment_filenames,
            assistant_answer=assistant_answer,
        )


__all__ = [
    "DEFAULT_CONVERSATION_TITLE",
    "ConversationTitleGenerator",
    "derive_fallback_title",
    "is_default_conversation_title",
    "sanitize_generated_title",
]
