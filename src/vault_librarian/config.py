"""Settings and the provider-switchable chat model factory.

Settings come from `LIBRARIAN_*` environment variables, then `./.env`, then
`~/.config/vault-librarian/.env` (earlier wins). Nothing personal is hard-coded: the vault path
and any private folders are the user's to set.
"""

from pathlib import Path
from typing import Annotated, Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from vault_librarian.vault import DEFAULT_EXCLUDES, validate_exclusion

# Never read or touched: Obsidian's own folders, binary attachments, and the tool's state.
# Providers that send note content off this machine.
CLOUD_PROVIDERS = frozenset({"chatgpt", "anthropic"})
USER_ENV_FILE = Path.home() / ".config" / "vault-librarian" / ".env"
DEFAULT_OLLAMA_URL = "http://localhost:11434"

FolderList = Annotated[tuple[str, ...], NoDecode]


class VaultNotConfigured(RuntimeError):
    """No vault path was set."""


class Settings(BaseSettings):
    # pydantic-settings gives later env files priority, so the project .env overrides the user one.
    model_config = SettingsConfigDict(
        env_prefix="LIBRARIAN_", env_file=(USER_ENV_FILE, ".env"), extra="ignore"
    )

    vault_root: Path | None = None
    provider: Literal["ollama", "chatgpt", "anthropic"] = "ollama"
    ollama_url: str = DEFAULT_OLLAMA_URL
    ollama_model: str = "qwen3:8b"  # tested default; `librarian doctor` suggests one for your GPU
    ollama_embed_model: str = "nomic-embed-text"
    ollama_num_ctx: int = 16384  # largest context that keeps qwen3:8b fully on a 12 GB GPU
    # A proposal is a few hundred tokens. Without a cap a looping model once generated 43k tokens
    # for one note and the run hung; a capped answer is invalid JSON, which is retried once.
    ollama_num_predict: int = 2048
    ollama_timeout_s: float = 300.0  # backstop per request
    anthropic_model: str = "claude-sonnet-5-5"
    chatgpt_model: str = "gpt-6.2-sol"
    # Folders that are always excluded, local or cloud, on top of `excludes` (e.g. a folder shared
    # with other people). Comma-separated in the environment: LIBRARIAN_PRIVATE_FOLDERS=Work,Family
    private_folders: FolderList = ()
    # Defaults to DEFAULT_EXCLUDES. Comma-separated in the environment.
    excludes: FolderList = DEFAULT_EXCLUDES
    # The point of truth for notes made outside the Inbox. strict: every one is reviewed.
    # hydrated: one whose frontmatter and folder already pass the checks is let through.
    intake: Literal["strict", "hydrated"] = "strict"

    @field_validator("private_folders", "excludes", mode="before")
    @classmethod
    def _split(cls, value: object) -> object:
        if isinstance(value, str):
            return tuple(validate_exclusion(p.strip()) for p in value.split(",")) if value else ()
        if isinstance(value, (tuple, list)):
            return tuple(validate_exclusion(p) for p in value)
        return value

    @model_validator(mode="after")
    def _enforce_excludes(self) -> "Settings":
        """Private folders and mandatory defaults are excluded for every provider."""
        required = (*self.private_folders, *DEFAULT_EXCLUDES)
        missing = tuple(e for e in required if e not in self.excludes)
        self.excludes = (*self.excludes, *missing)
        return self

    @property
    def cloud(self) -> bool:
        return self.provider in CLOUD_PROVIDERS

    @property
    def chat_model(self) -> str:
        return {
            "ollama": self.ollama_model,
            "chatgpt": self.chatgpt_model,
            "anthropic": self.anthropic_model,
        }[self.provider]

    def with_model(self, name: str) -> "Settings":
        """Override the chat model of the selected provider (`--model`)."""
        return self.model_copy(update={f"{self.provider}_model": name})

    def open_vault(self):
        """The configured vault, or VaultNotConfigured with how to set it."""
        from vault_librarian.vault import Vault

        if self.vault_root is None:
            raise VaultNotConfigured(
                "No vault set. Set LIBRARIAN_VAULT_ROOT=/path/to/vault in the environment, "
                f"in ./.env or in {USER_ENV_FILE}. Try it on a copy of your vault first."
            )
        return Vault(self.vault_root, self.excludes)


def make_embedder(settings: Settings):
    """Local embedding model for the related-notes index. Always Ollama: notes stay local."""
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=settings.ollama_embed_model, base_url=settings.ollama_url)


def make_model(settings: Settings, provider: str | None = None) -> BaseChatModel:
    """Build a chat model for the chosen provider. Same call site for every backend."""
    provider = provider or settings.provider
    if provider == "ollama":
        return init_chat_model(
            settings.ollama_model,
            model_provider="ollama",
            base_url=settings.ollama_url,
            temperature=0,
            num_ctx=settings.ollama_num_ctx,
            num_predict=settings.ollama_num_predict,
            client_kwargs={"timeout": settings.ollama_timeout_s},
            reasoning=False,  # qwen3 "thinking" adds latency and pollutes structured output
        )
    if provider == "chatgpt":
        from vault_librarian.chatgpt import make_model as make_chatgpt

        return make_chatgpt(settings.chatgpt_model)
    if provider == "anthropic":
        return init_chat_model(settings.anthropic_model, model_provider="anthropic", temperature=0)
    raise ValueError(f"unknown provider: {provider!r}")
