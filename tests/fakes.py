"""Scripted stand-in for a chat model. No network, no Ollama."""

from langchain_core.messages import AIMessage  # noqa: F401


class Script:
    """Returns scripted responses in order; an Exception item is raised instead."""

    def __init__(self, items):
        self.items = list(items)
        self.calls = 0
        self.seen = []  # the message lists passed to each call

    def invoke(self, messages):
        self.calls += 1
        self.seen.append(list(messages))
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeModel:
    def __init__(self, investigate=(), decide=()):
        self.investigator = Script(investigate or [AIMessage(content="ready")])
        self.decider = Script(decide)

    def bind_tools(self, tools):
        return self.investigator

    def with_structured_output(self, schema):
        return self.decider


class FakeEmbedder:
    """Bag of words hashed into a small vector: shared words mean similar. Counts what it embeds."""

    DIM = 256

    def __init__(self):
        self.documents = 0
        self.queries = 0

    def _vec(self, text):
        import re
        import zlib

        v = [0.0] * self.DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word in {"search", "document", "query"}:
                continue  # the task prefixes
            v[zlib.crc32(word.encode()) % self.DIM] += 1.0
        return v

    def embed_documents(self, texts):
        self.documents += len(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        self.queries += 1
        return self._vec(text)


class FakeModelV2(FakeModel):
    """Like FakeModel, but each structured-output schema gets its own script (v2 has three)."""

    def __init__(self, investigate=(), decide=(), critic=(), linker=()):
        super().__init__(investigate=investigate, decide=decide)
        self.critic = Script(critic)
        self.linker = Script(linker)

    def bind_tools(self, tools):
        return Script([AIMessage(content="ready")] * 10)  # fresh per classifier run is fine

    def with_structured_output(self, schema):
        return {"CriticVerdict": self.critic, "LinkVerdict": self.linker}.get(
            schema.__name__, self.decider
        )


# The fixture vault's private folder, set the way a user sets one (LIBRARIAN_PRIVATE_FOLDERS).
PRIVATE = "Private"
FIXTURE_EXCLUDES = (".obsidian", ".trash", "Attachments", ".librarian", PRIVATE)
