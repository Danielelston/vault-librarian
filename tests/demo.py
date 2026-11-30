"""A demo vault for the README's screenshots and the UI snapshot tests.

`build(root)` copies the invented example vault in `examples/vault/` and gives it two weeks of
history: the notes in `examples/arrivals/` arrive and are filed by the real graph, writer and logs,
with a scripted model and a scripted clock. So the home charts, History and the activity panel show
what they would after real use. No network and no Ollama.

The clock: the librarian stamps its logs with `time.strftime`. Inside `with clock():` that reads the
demo's time (`at()` moves it); outside, it is the real one again, so importing this module changes
nothing.
"""

import os
import random
import shutil
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from langchain_core.messages import AIMessage

from fakes import FakeModel
from vault_librarian.activity import ActivityLog
from vault_librarian.schemas import ProposalDraft
from vault_librarian.vault import Vault

REPO = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 11, 27, 16, 40)  # the demo's "now": fixed so images and snapshots reproduce
MODEL = "qwen3:8b"
BATCH = NOW.strftime("%Y%m%d-%H%M%S")  # the Inbox batch opened at NOW


# ---- the scripted clock -------------------------------------------------------------------

_real_strftime = time.strftime
_clock = [NOW]


def _strftime(fmt, t=None):
    return _real_strftime(fmt, t if t is not None else _clock[0].timetuple())


def at(moment: datetime) -> None:
    """Inside `clock()`, every timestamp the librarian writes from here on reads `moment`."""
    _clock[0] = moment


@contextmanager
def clock() -> Iterator[None]:
    """`time.strftime` reads the demo's clock inside this block. Nests."""
    before = time.strftime
    time.strftime = _strftime
    try:
        yield
    finally:
        time.strftime = before


STOP = frozenset(
    """a an and are as at be before but by can for from has have how if in into is it
its no not of on one or so than that the then there these this to up use was what when where which
while with without you your we our i my me after all any each every more most new only other same
some""".split()
)


class WordEmbedder:
    """Bag of content words (stop words dropped), hashed into a wide vector. Unlike the tests' fake,
    notes that share vocabulary come out near each other, so the demo's related links make sense."""

    DIM = 2048

    def _vec(self, text):
        import re
        import zlib

        v = [0.0] * self.DIM
        v[0] = 0.01  # never a zero vector
        for word in re.findall(r"[a-z][a-z0-9-]+", text.lower()):
            if word not in STOP and word not in {"search", "document", "query"}:
                v[1 + zlib.crc32(word.encode()) % (self.DIM - 1)] += 1.0
        return v

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


# Reasons the scripted model gives for links it keeps: (note title, linked note title) -> reason.
REASONS = {
    ("Proxmox 9.1 upgrade", "Backup rotation"): "the snapshot to take first",
    ("Proxmox 9.1 upgrade", "Proxmox cluster"): "the cluster being upgraded",
    ("Proxmox 9.1 upgrade", "UPS shutdown"): "same nodes",
    ("Sync conflicts", "Bed layout model"): "the plantings that can conflict",
}


def home_of(folder: str) -> str:
    """The project or area a folder belongs to (`Projects/x/Design` -> `Projects/x`), or itself."""
    parts = folder.strip("/").split("/")
    return "/".join(parts[:2]) if parts[0] in ("Projects", "Areas", "Resources") else folder


class ByNote:
    """A scripted decider that answers by the note in the prompt, so the order notes are proposed
    in does not matter. `drafts`: note title -> draft; anything else gets `fallback`. Like a good
    model, it keeps the related-link candidates from the project, area or topic the note is going to
    and vetoes the rest.
    """

    def __init__(self, drafts, fallback):
        self.drafts, self.fallback = drafts, fallback

    def invoke(self, messages):
        import re

        from vault_librarian.schemas import RelatedLink

        text = "\n".join(str(m.content) for m in messages)
        hits = [(text.rfind(f"# {t}\n"), t) for t in self.drafts if f"# {t}\n" in text]
        title = max(hits)[1] if hits else None
        d = self.drafts[title] if title else self.fallback
        listed = text.rsplit("Candidate related notes", 1)[-1] if "Candidate" in text else ""
        candidates = re.findall(r"^\d+\. (.+\.md)$", listed, flags=re.M)
        keep = [c for c in candidates if c.startswith(home_of(d.dest_folder) + "/")]
        related = [
            RelatedLink(path=c, reason=REASONS[title, Path(c).stem])
            for c in keep
            if (title, Path(c).stem) in REASONS
        ]
        return d.model_copy(
            update={"unrelated": [c for c in candidates if c not in keep], "related": related}
        )


def scripted(drafts):
    model = FakeModel(investigate=[AIMessage(content="ready")] * 200)
    model.decider = ByNote(drafts, FALLBACK)
    return model


class DemoLog(ActivityLog):
    """The activity log, with a plausible time per proposal (the fake model answers in 0 s)."""

    rng = random.Random(7)

    def proposed(self, batch, path, pending, seconds):
        super().proposed(batch, path, pending, self.rng.uniform(9.0, 26.0))


# ---- the scripted answers ---------------------------------------------------------------------

D = ProposalDraft


def draft(folder, kind, conf, why, project=None, area=None, tags=(), status="draft"):
    return D(
        dest_folder=folder,
        type=kind,
        project=project,
        area=area,
        status=status,
        tags=list(tags),
        rationale=why,
        confidence=conf,
    )


def area(name, kind, conf, why, tags=()):
    return draft(f"Areas/{name}", kind, conf, why, area=name.lower(), tags=tags)


def project(path, kind, conf, why, tags=()):
    return draft(f"Projects/{path}", kind, conf, why, project=path.split("/")[0], tags=tags)


def recipe(conf, why, tags=()):
    return draft("Resources/Recipes", "recipe", conf, why, tags=tags)


# Notes in examples/arrivals/, filed over the two weeks before NOW: (title, answer, what the human
# did). Two batches a week or so, as a person would.
HISTORY = [
    (
        "Tomato varieties",
        area(
            "Garden",
            "reference",
            0.84,
            "Varieties for the greenhouse border; sits with the other garden notes.",
            ["tomatoes"],
        ),
        "approve",
    ),
    (
        "Router firmware",
        area(
            "Homelab", "todo", 0.81, "A task for the home network; the VLAN notes are in Homelab."
        ),
        "approve",
    ),
    (
        "Offline mode",
        project(
            "garden-planner/Design",
            "design",
            0.62,
            "A feature design for an "
            "app; the garden planner is the app project with a Design folder.",
        ),
        "edit",
    ),
    (
        "Pizza dough",
        recipe(
            0.93, "A recipe; the conventions put every recipe in Resources/Recipes.", ["baking"]
        ),
        "approve",
    ),
    (
        "Book list from lunch",
        draft(
            "Resources/Reading",
            "reference",
            0.44,
            "Book recommendations; closest to the reading list.",
            tags=["books"],
        ),
        "reject",
    ),
    (
        "Grafana alerts",
        area("Homelab", "ops", 0.86, "Alerting for the NAS pools and nodes.", ["monitoring"]),
        "approve",
    ),
    (
        "Pruning the apples",
        area("Garden", "how-to", 0.88, "Winter pruning for the apple trees."),
        "approve",
    ),
    (
        "Bank CSV quirks",
        project("home-budget/Design", "design", 0.79, "Importer details for the home budget app."),
        "approve",
    ),
    (
        "Splitting bills",
        area(
            "Finances",
            "reference",
            0.58,
            "A rule for shared money; no envelope design note mentions sharing yet.",
        ),
        "edit",
    ),
    (
        "Compost thermometer",
        area("Garden", "log", 0.76, "A reading from the compost bays."),
        "approve",
    ),
    ("Seed order", area("Garden", "todo", 0.8, "A garden task with a deadline."), "skip"),
    (
        "Cabinet handles",
        project("kitchen-renovation", "reference", 0.83, "A fitting for the kitchen renovation."),
        "approve",
    ),
    (
        "Curry night",
        recipe(0.71, "A meal plan built on the green curry paste recipe.", ["thai"]),
        "approve",
    ),
    (
        "Interval sessions",
        area("Health", "reference", 0.87, "Part of the running plan.", ["running"]),
        "approve",
    ),
    (
        "Certificate renewal",
        area("Homelab", "reference", 0.82, "About the reverse proxy's certificates."),
        "approve",
    ),
    (
        "Printable bed plan",
        project(
            "garden-planner/Design",
            "design",
            0.77,
            "A feature the allotment club asked for at the kickoff.",
        ),
        "approve",
    ),
    (
        "Lightning talk",
        area("Career", "idea", 0.85, "A talk idea, like the others in Career."),
        "approve",
    ),
    ("Bread rolls", recipe(0.92, "A recipe.", ["baking"]), "approve"),
    (
        "Restore test November",
        area("Homelab", "log", 0.83, "The monthly restore test from the backup rotation note."),
        "approve",
    ),
    (
        "Worktop sample",
        project("kitchen-renovation", "log", 0.8, "A decision for the kitchen worktops."),
        "approve",
    ),
]

UNDONE = "Curry night"  # applied, then undone from History the next day
PARKED = "Holiday ideas"

# Notes waiting in examples/vault/Inbox/: proposed when the app opens.
WAITING = {
    "Proxmox 9.1 upgrade": area(
        "Homelab",
        "how-to",
        0.87,
        "Step-by-step upgrade for the cluster, next to the backup note it says to read first.",
        ["proxmox"],
    ),
    "Sync conflicts": project(
        "garden-planner/Design",
        "design",
        0.74,
        "How the planner handles two people editing one bed plan.",
    ),
    "Garlic": area("Garden", "how-to", 0.86, "Growing notes for the garden."),
    "Cinnamon buns": recipe(0.94, "A recipe; recipes go in Resources/Recipes.", ["baking"]),
    "Weekly review": draft(
        "Resources/Routines",
        "how-to",
        0.46,
        "A personal routine. No folder fits, so a new one under Resources.",
        tags=["routine"],
    ),
    "thoughts on the electrician": project(
        "kitchen-renovation", "todo", 0.68, "About the electrician the kitchen renovation needs."
    ),
}
FALLBACK = draft("Resources", "reference", 0.35, "Nothing in it says where it belongs.")
EXAMPLE = REPO / "examples"
EXCLUDES = (".obsidian", ".trash", "Attachments", ".librarian", "Private")


def write_note(path: Path, text: str, when: datetime) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, (when.timestamp(), when.timestamp()))


def arrival(title: str) -> str:
    return (EXAMPLE / "arrivals" / f"{title}.md").read_text(encoding="utf-8")


def eval_results(state: Path) -> None:
    """Saved `eval` results, in the shape `eval` writes them. Made up for the demo."""
    import json

    out = state / "eval"
    out.mkdir(parents=True, exist_ok=True)
    runs = [
        ("20261109", "qwen3:8b", 0.62),
        ("20261112", "qwen3:14b", 0.66),
        ("20261116", "qwen3:8b", 0.70),
        ("20261121", "qwen3:8b", 0.73),
        ("20261125", "qwen3:8b", 0.75),
    ]
    for n, (day, model, acc) in enumerate(runs):
        meta = {"model": model, "arch": "v1", "provider": "ollama", "seed": n}
        summary = {"folder": {"accuracy": acc, "n": 60}}
        name = f"{day}-120000-{model.replace(':', '-')}-v1-seed{n}.json"
        (out / name).write_text(json.dumps({"meta": meta, "summary": summary, "results": []}))


def build(root: Path) -> Vault:
    """A demo vault at `root`, with two weeks of history behind it. Leaves the clock at NOW."""
    with clock():
        return _build(root)


def _build(root: Path) -> Vault:
    from vault_librarian.graph import build_graph
    from vault_librarian.intake import park
    from vault_librarian.triage import advance, open_checkpointer
    from vault_librarian.writer import STATE_DIR, UndoLog, undo_entry

    if root.exists():
        raise SystemExit(f"{root} exists; the demo vault is always built fresh")
    shutil.copytree(EXAMPLE / "vault", root)
    start = (NOW - timedelta(days=14)).replace(hour=0, minute=0)
    for path in root.rglob("*.md"):  # written well before the librarian arrived
        os.utime(path, ((start - timedelta(days=30)).timestamp(),) * 2)
    waiting = {p.name: p.read_text(encoding="utf-8") for p in (root / "Inbox").glob("*.md")}
    for name in waiting:  # they arrive today, after the history below
        (root / "Inbox" / name).unlink()

    vault = Vault(root, EXCLUDES)
    log = DemoLog.for_vault(vault, model=MODEL)
    rng = random.Random(3)
    days = sorted(rng.sample(range(13), 9))  # nine days with a batch in the last two weeks
    groups = [HISTORY[i :: len(days)] for i in range(len(days))]

    for day, group in zip(days, groups, strict=True):
        when = start + timedelta(days=day, hours=9 + rng.randint(0, 9), minutes=rng.randint(0, 59))
        at(when - timedelta(hours=3))
        for title, *_ in group:
            write_note(root / "Inbox" / f"{title}.md", arrival(title), when - timedelta(hours=3))
        log.track_inbox(vault, [n.path for n in vault.inbox()])
        at(when)
        batch = when.strftime("%Y%m%d-%H%M%S")
        model = scripted({t: d for t, d, _ in group})
        with ExitStack() as stack:
            saver = stack.enter_context(open_checkpointer(vault))
            graph = build_graph(model, vault, approval=True, checkpointer=saver, links=False)
            for title, d, action in group:
                rel = f"Inbox/{title}.md"
                advance(graph, batch, rel, log=log)
                at(when := when + timedelta(seconds=rng.randint(20, 90)))
                if action == "edit":  # the form shows it again with the edit; then approve
                    edits = {"dest_folder": d.dest_folder, "type": d.type, "tags": ["planning"]}
                    advance(graph, batch, rel, {"action": "edit", "edits": edits}, log=log)
                    action = "approve"
                advance(graph, batch, rel, {"action": action}, log=log)
        log.track_inbox(vault, [n.path for n in vault.inbox()])

    # One change undone the day after it was made.
    entry = next(e for e in UndoLog.for_vault(vault).applied() if e["src"] == f"Inbox/{UNDONE}.md")
    at(min(datetime.fromisoformat(entry["time"]) + timedelta(hours=26), NOW - timedelta(hours=3)))
    undo_entry(vault, entry, UndoLog.for_vault(vault))

    # One note parked for a week.
    at(NOW - timedelta(days=2))
    write_note(root / "Inbox" / f"{PARKED}.md", arrival(PARKED), NOW - timedelta(days=2, hours=1))
    log.track_inbox(vault, [n.path for n in vault.inbox()])
    park(vault, f"Inbox/{PARKED}.md", NOW - timedelta(days=2))

    # The example's own Inbox notes arrive over the last day and a half, and wait.
    for n, (name, text) in enumerate(sorted(waiting.items())):
        when = NOW - timedelta(hours=34 - 6 * n)
        at(when)
        write_note(root / "Inbox" / name, text, when)
        log.track_inbox(vault, [n.path for n in vault.inbox()])

    eval_results(root / STATE_DIR)
    at(NOW - timedelta(days=1))
    from vault_librarian.index import Index

    with Index(vault, WordEmbedder(), "nomic-embed-text") as index:
        index.update()
    at(NOW)
    return vault


# ---- screenshots ----------------------------------------------------------------------------


def context(vault: Vault):
    from vault_librarian.doctor import Check
    from vault_librarian.graph import build_graph
    from vault_librarian.home import Context
    from vault_librarian.index import Index
    from vault_librarian.models import Installed, Loaded, ModelStatus
    from vault_librarian.triage import open_checkpointer
    from vault_librarian.writer import STATE_DIR

    drafts = {t: d for t, d, _ in HISTORY} | WAITING
    embedder = WordEmbedder()

    def setup(stack: ExitStack):
        saver = stack.enter_context(open_checkpointer(vault))
        index = stack.enter_context(Index(vault, embedder, "nomic-embed-text"))
        return build_graph(scripted(drafts), vault, approval=True, checkpointer=saver, index=index)

    checks = [
        Check("vault root", True, "~/Vault"),
        Check("conventions: Resources/Vault/Vault conventions.md", True, "found"),
        Check("conventions: Resources/Vault/note structure.md", True, "found", required=False),
        Check("private folders", True, "Private"),
        Check("hardware", True, "RTX 4070 Ti 12 GB (10.4 GB free); RAM 64 GB", required=False),
        Check("suggested model", True, MODEL, required=False),
        Check("ollama reachable", True, "3 model(s)"),
        Check("ollama chat model", True, MODEL),
        Check("ollama embed model", True, "nomic-embed-text"),
    ]
    status = ModelStatus(
        [Loaded(MODEL, 7.4, None)],
        [
            Installed(MODEL, 5.2, "8B", "fits", 78, True),
            Installed("qwen3:14b", 9.3, "14B", "fits", 64, True),
            Installed("nomic-embed-text", 0.3, "137M", "fits", None, False),
        ],
    )
    return Context(
        vault=vault,
        setup=lambda: setup,
        log=DemoLog.for_vault(vault, model=MODEL),
        eval_dirs=[vault.root / STATE_DIR / "eval"],
        checks=lambda: checks,
        models=lambda: status,
        open_index=lambda: Index(vault, embedder, "nomic-embed-text"),
        now=lambda: NOW,
    )


MARK = ".made-by-vault-librarian-demo"


def fresh(parent: Path) -> Vault:
    """The demo vault at `parent/Vault`, rebuilt. Only a folder this module made is ever removed.
    The parent is fixed by the caller because the vault's path shows on screen."""
    if parent.exists():
        if not (parent / MARK).exists():
            raise SystemExit(f"{parent} exists and was not made for the demo; not touching it")
        shutil.rmtree(parent)
    parent.mkdir(parents=True)
    (parent / MARK).touch()
    return build(parent / "Vault")


def remove(parent: Path) -> None:
    if parent.exists() and (parent / MARK).exists():
        shutil.rmtree(parent)
