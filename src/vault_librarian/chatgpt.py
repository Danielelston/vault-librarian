"""Optional cloud backend: OpenAI via ChatGPT-subscription OAuth. PARKED: do not use.

Terms review 2026-11-25: upstream signs in with the Codex CLI's client ID and calls
chatgpt.com/backend-api, both against OpenAI's Sign in with ChatGPT rules. Revival means an own SIWC
client ID and a rewrite against api.openai.com/v1/responses; `privacy.py` carries over unchanged.

The only module that touches `langchain_openai`'s ChatGPT-OAuth code. It is experimental, unofficial
and private upstream, so an upstream change should break this file and nothing else. Install with
`uv sync --extra chatgpt`. See the README.

Backend quirks found in the spike (2026-11-25): `temperature` is rejected (400), so runs are not
repeatable like local temperature-0 runs; message content is a list of blocks, never a string.
"""

import importlib.metadata
import warnings
from pathlib import Path

from langchain_core.language_models import BaseChatModel

# The module's own default, kept apart from the Codex CLI's ~/.codex/auth.json (refresh-token
# rotation in a shared store logs the CLI out).
TOKEN_STORE = Path.home() / ".langchain" / "chatgpt-auth.json"
INSTALL_HINT = "run: uv sync --extra chatgpt"


class ChatGPTUnavailable(RuntimeError):
    """The optional dependency is missing or its private API moved."""


def version() -> str | None:
    try:
        return importlib.metadata.version("langchain-openai")
    except importlib.metadata.PackageNotFoundError:
        return None


def make_model(model: str, store: Path = TOKEN_STORE) -> BaseChatModel:
    try:
        from langchain_openai.chat_models.codex import _ChatOpenAICodex
        from langchain_openai.chatgpt_oauth import _FileChatGPTOAuthTokenProvider
    except ImportError as exc:
        raise ChatGPTUnavailable(f"ChatGPT backend unavailable ({exc}); {INSTALL_HINT}") from exc
    if not store.is_file():
        raise ChatGPTUnavailable(f"not logged in ({store} missing); run: librarian login-chatgpt")
    with warnings.catch_warnings():
        # Upstream warns on every construction; the README already says it is unofficial.
        warnings.simplefilter("ignore", UserWarning)
        return _ChatOpenAICodex(
            model=model, token_provider=_FileChatGPTOAuthTokenProvider(path=store)
        )


def login(device: bool = False, store: Path = TOKEN_STORE) -> Path:
    try:
        from langchain_openai.chatgpt_oauth import login_chatgpt, login_chatgpt_device
    except ImportError as exc:
        raise ChatGPTUnavailable(f"ChatGPT backend unavailable ({exc}); {INSTALL_HINT}") from exc
    (login_chatgpt_device if device else login_chatgpt)(store_path=store)
    return store
