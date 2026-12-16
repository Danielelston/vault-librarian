"""Offline synthetic vault benchmark. Never reads application configuration."""

import argparse
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from vault_librarian.index import Index
from vault_librarian.ledger import Ledger
from vault_librarian.stats import index_stats
from vault_librarian.vault import Vault
from vault_librarian.writer import link_targets


class Offline:
    """Deterministic fixed-size embeddings to measure search independently of model speed."""

    def embed_query(self, text: str) -> list[float]:
        return np.ones(64).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


def benchmark(size: int) -> None:
    with tempfile.TemporaryDirectory(prefix="librarian-bench-") as root:
        vault = Vault(Path(root))
        folder = vault.root / "Filed"
        folder.mkdir()
        paths = [f"Filed/{i}.md" for i in range(size)]
        for i, path in enumerate(paths):
            (vault.root / path).write_text(f"# Note {i}\nBody\n## Section\nMore text\n")
        ledger = Ledger.for_vault(vault)
        ledger.scan()
        with Index(vault, Offline(), "offline") as index:
            index.update()
            start = perf_counter()
            with vault.inventory():
                ledger.scan()
                index_stats(vault)
            refresh = perf_counter()
            link_targets(vault, paths[:5])
            links = perf_counter()
            index.search("warm")
            warm = perf_counter()
            for _ in range(10):
                index.search("query")
            end = perf_counter()
        print(
            f"{size:>6} notes   refresh {refresh - start:.3f}s   five links {links - refresh:.3f}s"
            f"   warm search {(end - warm) * 100:.1f}ms/query"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", nargs="*", type=int, default=[1000, 10000])
    for size in parser.parse_args().sizes:
        benchmark(size)
