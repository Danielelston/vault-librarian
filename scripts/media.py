"""Build a demo vault and take the README's screenshots from it.

    uv run python scripts/media.py demo DIR       # a demo vault at DIR (must not exist)
    uv run python scripts/media.py shots OUT      # demo vault in a temp dir, screenshots into OUT

Everything comes from the test fixture vault plus the made-up notes below. Two weeks of history are
made by running the real graph, writer and logs with a scripted model and a scripted clock, so the
home charts, History and the activity panel show what they would after real use. No network, no
Ollama, and never a real vault: the demo vault is always a fresh directory.
"""

import argparse
import asyncio
import os
import random
import shutil
import sys
import tempfile
import time
from contextlib import ExitStack
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))  # the scripted model and embedder the tests use

from langchain_core.messages import AIMessage  # noqa: E402

from fakes import FIXTURE_EXCLUDES, FakeModel  # noqa: E402
from vault_librarian.activity import ActivityLog  # noqa: E402
from vault_librarian.schemas import ProposalDraft  # noqa: E402
from vault_librarian.vault import Vault  # noqa: E402

FIXTURE = REPO / "tests" / "fixtures" / "vault"
NOW = datetime(2026, 11, 27, 16, 40)  # the demo's "now": fixed so the images are reproducible
MODEL = "qwen3:8b"
SIZE = (150, 44)  # terminal columns x rows for each screenshot
WIDE = (200, 58)  # the home screen with both chart columns
SMALL = (120, 26)


# ---- the scripted clock -------------------------------------------------------------------

_real_strftime = time.strftime
_clock = [NOW]


def _strftime(fmt, t=None):
    return _real_strftime(fmt, t if t is not None else _clock[0].timetuple())


def at(moment: datetime) -> None:
    """Every timestamp the librarian writes from here on reads `moment`."""
    _clock[0] = moment


time.strftime = _strftime  # the librarian stamps its logs with time.strftime


# What a real embedding model gets right and the tests' bag-of-words fake does not: notes on one
# topic are near each other. Enough for the demo's related links to make sense.
TOPICS = {
    "homelab": "proxmox cluster nas backup backups snapshots ups router firmware vlans grafana "
               "disk pool pools node vms ceph homelab monitoring",
    "garden": "garden beds bed tomato tomatoes compost seeds seed peas garlic plant harvest "
              "pruning apple greenhouse grew",
    "recipes": "dough sourdough recipe bake oil hydration butter chilli curry egg rolls pizza "
               "focaccia beans paprika proof",
    "alpha": "alpha onboarding offline pricing screens import release checklist",
    "beta": "beta rollout deploy sync conflict conflicts metrics rollback protocol devices",
}
TOPIC_OF = {w: n for n, words in enumerate(TOPICS.values()) for w in words.split()}


class TopicEmbedder:
    def _vec(self, text):
        import re

        v = [0.05] * (len(TOPICS) + 1)  # a little of everything, so no vector is zero
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word in TOPIC_OF:
                v[TOPIC_OF[word]] += 1.0
        return v

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


# Reasons the scripted model gives for links it keeps: (note title, linked note title) -> reason.
REASONS = {
    ("Proxmox upgrade", "Proxmox backup"): "the backup to check before upgrading",
    ("Proxmox upgrade", "Backup rotation"): "which snapshots to keep",
    ("Proxmox upgrade", "UPS shutdown"): "same cluster",
}


class ByNote:
    """A scripted decider that answers by the note in the prompt, so the order notes are proposed
    in does not matter. `drafts`: note title -> draft; anything else gets `fallback`. Like a good
    model, it keeps the related-link candidates filed where the note is going and vetoes the rest.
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
        keep = [c for c in candidates if c.startswith(d.dest_folder + "/")]
        related = [RelatedLink(path=c, reason=REASONS[title, Path(c).stem])
                   for c in keep if (title, Path(c).stem) in REASONS]
        return d.model_copy(update={"unrelated": [c for c in candidates if c not in keep],
                                    "related": related})


def scripted(drafts):
    model = FakeModel(investigate=[AIMessage(content="ready")] * 200)
    model.decider = ByNote(drafts, FALLBACK)
    return model


class DemoLog(ActivityLog):
    """The activity log, with a plausible time per proposal (the fake model answers in 0 s)."""

    rng = random.Random(7)

    def proposed(self, batch, path, pending, seconds):
        super().proposed(batch, path, pending, self.rng.uniform(9.0, 26.0))


# ---- the made-up notes ----------------------------------------------------------------------

# Filed already: folders the conventions doc does not list but the vault has, so proposals have
# somewhere to go and the Index and Audit pages have something to show.
FILED = {
    "Areas/Garden/Garden — Index.md": ("index", "garden", "# Garden\nBeds, seeds and what grew."),
    "Areas/Garden/Raised beds.md": ("note", "garden", "# Raised beds\nFour beds, 1.2 m wide."),
    "Areas/Homelab/NAS layout.md": (None, None, "# NAS layout\nPools, datasets and snapshots."),
    "Resources/Recipes/Sourdough.md": ("how-to", None, "# Sourdough\n75% hydration, cold proof."),
    "Resources/Recipes/Chilli.md": (None, None, "# Chilli\nThree beans, smoked paprika."),
    "Projects/alpha/Ops/Alpha release checklist.md": ("ops", "alpha", "# Release checklist\nTag."),
    "Projects/beta/Design/Beta sync protocol.md": ("design", "beta", "# Sync protocol\nCRDTs?"),
}

# (title, body, draft, what the human did). Filed over the two weeks before NOW.
D = ProposalDraft


def draft(folder, kind, conf, why, project=None, area=None, tags=(), status="draft"):
    return D(dest_folder=folder, type=kind, project=project, area=area, status=status,
             tags=list(tags), rationale=why, confidence=conf)


HISTORY = [
    ("Backup rotation", "Keep 7 daily, 4 weekly, 6 monthly snapshots on the NAS.",
     draft("Areas/Homelab", "ops", 0.86, "Backup policy for the homelab NAS.", area="homelab",
           tags=["backup"]), "approve"),
    ("Tomato varieties", "Sungold, San Marzano and a cherry for the greenhouse.",
     draft("Areas/Garden", "note", 0.81, "Planting notes for the garden.", area="garden"),
     "approve"),
    ("Alpha onboarding flow", "Three screens: welcome, import, first sync.",
     draft("Projects/alpha/Design", "design", 0.78, "A screen flow for the alpha app.",
           project="alpha"), "approve"),
    ("Focaccia", "Same dough as the sourdough, more oil, dimple it.",
     draft("Resources/Recipes", "how-to", 0.9, "A recipe, filed with the others.",
           tags=["baking"]), "approve"),
    ("Beta rollout plan", "Staged: 5%, 25%, everyone. Watch error rates.",
     draft("Projects/beta/Design", "design", 0.55, "Planning for the beta release.",
           project="beta"), "edit"),
    ("Router firmware", "Update to 24.10 once the bug with VLANs is fixed.",
     draft("Areas/Homelab", "todo", 0.72, "A homelab task.", area="homelab"), "approve"),
    ("Book list", "Things people recommended this month.",
     draft("Resources", "note", 0.41, "Unclear; general reference.", tags=["books"]), "reject"),
    ("Compost bins", "Two-bin system, turn every fortnight.",
     draft("Areas/Garden", "how-to", 0.83, "Garden how-to.", area="garden"), "approve"),
    ("Alpha pricing", "Free for one vault, paid for sync.",
     draft("Projects/alpha/Design", "idea", 0.64, "A product idea for alpha.", project="alpha"),
     "approve"),
    ("Beta deploy rollback", "kubectl rollout undo, then check the queue drains.",
     draft("Projects/beta/Ops", "ops", 0.88, "Ops runbook step for beta.", project="beta",
           tags=["runbook"]), "approve"),
    ("Pizza dough", "Tipo 00, 65% hydration, 48 h in the fridge.",
     draft("Resources/Recipes", "how-to", 0.91, "Another recipe.", tags=["baking"]), "approve"),
    ("Grafana alerts", "Disk over 85% on any pool pages me.",
     draft("Areas/Homelab", "ops", 0.8, "Monitoring for the homelab.", area="homelab",
           tags=["monitoring"]), "approve"),
    ("Seed order", "Order before February: peas, beans, chard.",
     draft("Areas/Garden", "todo", 0.77, "A garden task.", area="garden"), "skip"),
    ("Alpha offline mode", "Queue writes, replay on reconnect, show a badge.",
     draft("Projects/alpha/Design", "design", 0.84, "Design for an alpha feature.",
           project="alpha"), "approve"),
    ("Curry paste", "Lemongrass, galangal, chillies, shrimp paste.",
     draft("Resources/Recipes", "how-to", 0.89, "A recipe.", tags=["cooking"]), "approve"),
    ("UPS shutdown", "NUT on the NAS, clients shut down at 30% battery.",
     draft("Areas/Homelab", "how-to", 0.82, "A homelab how-to.", area="homelab"), "approve"),
    ("Beta metrics", "Daily active vaults, sync conflicts per 1k writes.",
     draft("Projects/beta/Design", "design", 0.61, "Metrics for beta.", project="beta"), "edit"),
    ("Pruning", "Apple trees in late winter, never in frost.",
     draft("Areas/Garden", "how-to", 0.85, "Garden how-to.", area="garden"), "approve"),
]

# The fixture's own Inbox notes: one is filed already, one is a stray thought.
FALLBACK = draft("Resources", "note", 0.35, "Nothing in it says where it belongs.")
FIXTURE_DRAFTS = {
    "Filed note": draft("Projects/alpha/Design", "note", 0.7, "Already marked as alpha.",
                        project="alpha"),
    "Loose idea": draft("Resources", "idea", 0.38, "A one-line idea; no project or area fits.",
                        tags=["idea"]),
}

UNDONE = "Alpha pricing"  # applied, then undone from History a day later
PARKED = "Holiday ideas"

# Left in the Inbox for the screenshots: proposed when the app opens.
WAITING = [
    ("Proxmox upgrade", "Upgrade the cluster to 9.1 one node at a time. Migrate VMs first, then "
     "check Ceph health before the next node.\n\nSee the backup note before starting.",
     draft("Areas/Homelab", "how-to", 0.87, "Step-by-step upgrade for the homelab cluster, next to "
           "the backup note it refers to.", area="homelab", tags=["proxmox"])),
    ("Sync conflict UI", "When two devices edit one note, show both and let the user pick.",
     draft("Projects/beta/Design", "design", 0.74, "A UI design for the beta sync feature.",
           project="beta", tags=["sync"])),
    ("Garlic", "Plant in October, harvest when half the leaves are brown.",
     draft("Areas/Garden", "how-to", 0.82, "Growing notes for the garden.", area="garden")),
    ("Bread rolls", "Enriched dough: milk, butter, an egg. 12 rolls.",
     draft("Resources/Recipes", "how-to", 0.9, "A recipe, filed with the others.",
           tags=["baking"])),
    ("Weekly review", "Inbox to zero, check the calendar, pick three things.",
     draft("Resources/Notes", "how-to", 0.48, "A personal routine; no folder fits, so a new one "
           "under Resources.", tags=["routine"])),
]


def note_text(title: str, body: str, kind: str | None = None, project: str | None = None,
              area: str | None = None, created: str | None = None) -> str:
    meta = {"type": kind, "project": project, "area": area, "created": created}
    lines = [f"{k}: {v}" for k, v in meta.items() if v]
    header = "---\n" + "\n".join(lines) + "\n---\n" if lines else ""
    return header + (body if body.startswith("#") else f"# {title}\n{body}") + "\n"


def write_note(root: Path, rel: str, text: str, when: datetime) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, (when.timestamp(), when.timestamp()))


def eval_results(state: Path) -> None:
    """Saved `eval` results, in the shape `eval` writes them. Made up for the demo."""
    import json

    out = state / "eval"
    out.mkdir(parents=True, exist_ok=True)
    runs = [("20261109", "qwen3:8b", 0.62), ("20261112", "qwen3:14b", 0.66),
            ("20261116", "qwen3:8b", 0.70), ("20261121", "qwen3:8b", 0.73),
            ("20261125", "qwen3:8b", 0.75)]
    for n, (day, model, acc) in enumerate(runs):
        meta = {"model": model, "arch": "v1", "provider": "ollama", "seed": n}
        summary = {"folder": {"accuracy": acc, "n": 60}}
        name = f"{day}-120000-{model.replace(':', '-')}-v1-seed{n}.json"
        (out / name).write_text(json.dumps({"meta": meta, "summary": summary, "results": []}))


def build(root: Path) -> Vault:
    """A demo vault at `root`, with two weeks of history behind it."""
    from vault_librarian.graph import build_graph
    from vault_librarian.intake import park
    from vault_librarian.triage import advance, open_checkpointer
    from vault_librarian.writer import STATE_DIR, UndoLog, undo_entry

    if root.exists():
        raise SystemExit(f"{root} exists; the demo vault is always built fresh")
    shutil.copytree(FIXTURE, root)
    start = (NOW - timedelta(days=14)).replace(hour=0, minute=0)
    for rel, (kind, slug, body) in FILED.items():
        project = slug if rel.startswith("Projects/") else None
        area = slug if rel.startswith("Areas/") else None
        write_note(root, rel, note_text("", body, kind, project, area), start - timedelta(days=30))

    vault = Vault(root, FIXTURE_EXCLUDES)
    log = DemoLog.for_vault(vault, model=MODEL)
    rng = random.Random(3)
    days = sorted(rng.sample(range(13), 9))  # nine days with a batch in the last two weeks
    groups = [HISTORY[i::len(days)] for i in range(len(days))]
    applied: dict[str, dict] = {}

    for day, group in zip(days, groups, strict=True):
        when = start + timedelta(days=day, hours=9 + rng.randint(0, 9), minutes=rng.randint(0, 59))
        at(when - timedelta(hours=3))
        for title, body, *_ in group:
            write_note(root, f"Inbox/{title}.md", note_text(title, body), when - timedelta(hours=3))
        log.track_inbox(vault, [n.path for n in vault.inbox()])
        at(when)
        batch = when.strftime("%Y%m%d-%H%M%S")
        model = scripted({t: d for t, _, d, _ in group})
        with ExitStack() as stack:
            saver = stack.enter_context(open_checkpointer(vault))
            graph = build_graph(model, vault, approval=True, checkpointer=saver, links=False)
            for title, _, d, action in group:
                rel = f"Inbox/{title}.md"
                advance(graph, batch, rel, log=log)
                at(when := when + timedelta(seconds=rng.randint(20, 90)))
                if action == "edit":  # the form shows it again with the edit; then approve
                    edits = {"dest_folder": d.dest_folder, "type": d.type, "tags": ["planning"]}
                    advance(graph, batch, rel, {"action": "edit", "edits": edits}, log=log)
                    action = "approve"
                step = advance(graph, batch, rel, {"action": action}, log=log)
                if step.values.get("applied"):
                    applied[title] = step.values["applied"]
        log.track_inbox(vault, [n.path for n in vault.inbox()])

    # One change undone the day after it was made.
    entry = next(e for e in UndoLog.for_vault(vault).applied()
                 if e["src"] == f"Inbox/{UNDONE}.md")
    at(min(datetime.fromisoformat(entry["time"]) + timedelta(hours=26), NOW - timedelta(hours=3)))
    undo_entry(vault, entry, UndoLog.for_vault(vault))

    # One note parked for a week.
    at(NOW - timedelta(days=2))
    write_note(root, f"Inbox/{PARKED}.md", note_text(PARKED, "Lisbon in spring? Porto?"),
               NOW - timedelta(days=2, hours=1))
    log.track_inbox(vault, [n.path for n in vault.inbox()])
    park(vault, f"Inbox/{PARKED}.md", NOW - timedelta(days=2))

    # Today's arrivals, waiting for the screenshots.
    at(NOW - timedelta(hours=1))
    for n, (title, body, _) in enumerate(WAITING):
        write_note(root, f"Inbox/{title}.md", note_text(title, body),
                   NOW - timedelta(hours=1, minutes=10 * n))
    log.track_inbox(vault, [n.path for n in vault.inbox()])

    eval_results(root / STATE_DIR)
    at(NOW - timedelta(days=1))
    from vault_librarian.index import Index

    with Index(vault, TopicEmbedder(), "nomic-embed-text") as index:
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

    drafts = {t: d for t, _, d, _ in HISTORY} | {t: d for t, _, d in WAITING} | FIXTURE_DRAFTS
    embedder = TopicEmbedder()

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
    status = ModelStatus([Loaded(MODEL, 7.4, None)],
                         [Installed(MODEL, 5.2, "8B", "fits", 78, True),
                          Installed("qwen3:14b", 9.3, "14B", "fits", 64, True),
                          Installed("nomic-embed-text", 0.3, "137M", "fits", None, False)])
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


async def until(pilot, cond, timeout=10.0):
    for _ in range(int(timeout / 0.05)):
        if cond():
            return
        await pilot.pause(0.05)
    raise SystemExit("timed out waiting for the TUI")


DEMO = Path(tempfile.gettempdir()) / "vault-librarian-demo"  # fixed: its path shows on screen
MARK = ".made-by-media-py"


def fresh_demo() -> Vault:
    """The demo vault at DEMO/Vault, rebuilt. Only a folder this script made is ever removed."""
    if DEMO.exists():
        if not (DEMO / MARK).exists():
            raise SystemExit(f"{DEMO} exists and was not made by this script; not touching it")
        shutil.rmtree(DEMO)
    DEMO.mkdir()
    (DEMO / MARK).touch()
    return build(DEMO / "Vault")


async def take(out: Path) -> list[Path]:
    """Every screenshot and the animation's frames, as SVG. Returns the frames in order."""
    from vault_librarian.audit_page import AuditPage
    from vault_librarian.history import HistoryPage
    from vault_librarian.home import ConfirmScreen, HomeScreen, LibrarianApp
    from vault_librarian.index_page import IndexPage
    from vault_librarian.tui import EditScreen, InboxScreen

    vault = fresh_demo()
    frames: list[Path] = []

    def save(app, name):
        app.save_screenshot(f"{name}.svg", str(out))
        return out / f"{name}.svg"

    def frame(app):
        frames.append(save(app, f"frame-{len(frames):02d}"))

    def text(app, selector):
        return str(app.screen.query_one(selector).render())

    def state(app, title):
        return next(it.state for it in app.inbox.items if it.path == f"Inbox/{title}.md")

    async def select(pilot, app, title):
        n = next(n for n, it in enumerate(app.inbox.items) if it.path == f"Inbox/{title}.md")
        app.screen.query_one("#queue").index = n
        await until(pilot, lambda: state(app, title) in ("ready", "needs-human"))
        await pilot.pause(0.4)

    app = LibrarianApp(context(vault))
    async with app.run_test(size=WIDE) as pilot:
        await until(pilot, lambda: isinstance(app.screen, HomeScreen)
                    and "waiting" in text(app, "#inbox-line") and "loaded" in text(app, "#models"))
        await pilot.pause(1.0)
        save(app, "home")
        await pilot.press("q")

    app = LibrarianApp(context(vault))
    async with app.run_test(size=SIZE) as pilot:
        await until(pilot, lambda: isinstance(app.screen, HomeScreen))
        await pilot.press("1")
        await until(pilot, lambda: isinstance(app.screen, InboxScreen))
        await select(pilot, app, "Weekly review")  # no folder fits: the form warns about a new one
        await pilot.press("e")
        await until(pilot, lambda: isinstance(app.screen, EditScreen))
        await pilot.pause(0.5)
        save(app, "edit")
        await pilot.press("escape")
        await until(pilot, lambda: isinstance(app.screen, InboxScreen))

        # The animation: file a note, then undo it from History.
        await select(pilot, app, "Proxmox upgrade")
        save(app, "inbox")
        frame(app)
        await pilot.press("a")
        await pilot.pause(0.3)
        frame(app)
        await pilot.press("ctrl+s")
        await until(pilot, lambda: state(app, "Proxmox upgrade") == "applied")
        await pilot.pause(0.4)  # on the next note: the list shows ✓, the tally "1 applied"
        frame(app)
        await pilot.press("2")
        await until(pilot, lambda: isinstance(app.screen, HistoryPage))
        await pilot.pause(0.6)
        frame(app)
        save(app, "history")
        await pilot.press("enter")
        await until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.pause(0.3)
        frame(app)
        await pilot.press("y")
        await until(pilot, lambda: isinstance(app.screen, HistoryPage))
        await pilot.pause(0.6)
        frame(app)

        await pilot.resize_terminal(*SMALL)  # the Index and Audit pages are short
        await pilot.press("3")
        await until(pilot, lambda: isinstance(app.screen, IndexPage))
        await pilot.pause(1.0)
        save(app, "index")
        await pilot.press("4")
        await until(pilot, lambda: isinstance(app.screen, AuditPage))
        await pilot.pause(1.0)
        save(app, "audit")
        await pilot.press("q")
    return frames


# ---- SVG to PNG and GIF -----------------------------------------------------------------------


def browser() -> str:
    for name in (os.environ.get("CHROMIUM", ""), "chromium", "google-chrome-stable",
                 "google-chrome", "chrome"):
        if name and (found := shutil.which(name)):
            return found
    raise SystemExit("needs Chromium (or set CHROMIUM) to render the SVGs")


def png(svg: Path, dest: Path) -> Path:
    """Render a Textual SVG with headless Chromium: Rich's SVGs set every text run's length,
    which librsvg gets wrong. Local fonts only (the SVG's web-font links are dropped), and crisp
    edges so block characters do not show seams."""
    import re
    import subprocess

    text = svg.read_text(encoding="utf-8")
    text = re.sub(r',\s*url\("[^"]+"\) format\("[^"]+"\)', "", text)
    text = text.replace("<style>", "<style>\n    rect { shape-rendering: crispEdges; }", 1)
    w, h = (float(v) for v in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', text).groups())
    local = dest.with_suffix(".tmp.svg")
    local.write_text(text, encoding="utf-8")
    try:
        subprocess.run([browser(), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        "--force-device-scale-factor=1", f"--window-size={int(w)},{int(h) + 1}",
                        f"--screenshot={dest}", local.as_uri()],
                       check=True, capture_output=True)
    finally:
        local.unlink()
    return dest


def gif(frames: list[Path], dest: Path, width: int = 1200) -> None:
    """The frames as a GIF, `width` pixels wide: a held first and last frame, quick in between."""
    import subprocess

    delays = [250, 120, 200, 220, 150, 400]  # hundredths of a second
    args = []
    for frame, delay in zip(frames, delays, strict=True):
        args += ["-delay", str(delay), str(frame)]
    subprocess.run(["magick", *args, "-resize", f"{width}x", "-layers", "Optimize",
                    "-loop", "0", str(dest)], check=True)


def shots(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="librarian-shots-"))
    try:
        frames = asyncio.run(take(work))
        for svg in sorted(work.glob("*.svg")):
            png(svg, (out if not svg.name.startswith("frame-") else work) / f"{svg.stem}.png")
        gif([work / f"{f.stem}.png" for f in frames], out / "file-and-undo.gif")
    finally:
        shutil.rmtree(work)
        if DEMO.exists() and (DEMO / MARK).exists():
            shutil.rmtree(DEMO)
    for path in sorted(out.iterdir()):
        print(f"{path}  {path.stat().st_size // 1024} KB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo").add_argument("dir", type=Path)
    sub.add_parser("shots").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.cmd == "demo":
        vault = build(args.dir.resolve())
        print(f"demo vault at {vault.root}")
    else:
        shots(args.out.resolve())


if __name__ == "__main__":
    main()
