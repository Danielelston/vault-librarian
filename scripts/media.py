"""Build a demo vault and take the README's screenshots from it.

    uv run python scripts/media.py demo DIR       # a demo vault at DIR (must not exist)
    uv run python scripts/media.py shots OUT      # demo vault in a temp dir, screenshots into OUT

Everything comes from the invented example vault in `examples/vault/` (filed notes and an Inbox) and
the notes in `examples/arrivals/`, which arrive and are filed over two weeks by running the real
graph, writer and logs with a scripted model and a scripted clock. So the home charts, History and
the activity panel show what they would after real use. No network, no Ollama, and never a real
vault: the demo vault is always a fresh copy.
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
sys.path.insert(0, str(REPO / "tests"))  # the scripted model the tests use

from langchain_core.messages import AIMessage  # noqa: E402

from fakes import FakeModel  # noqa: E402
from vault_librarian.activity import ActivityLog  # noqa: E402
from vault_librarian.schemas import ProposalDraft  # noqa: E402
from vault_librarian.vault import Vault  # noqa: E402

NOW = datetime(2026, 11, 27, 16, 40)  # the demo's "now": fixed so the images are reproducible
MODEL = "qwen3:8b"
SIZE = (150, 44)  # terminal columns x rows for each screenshot
WIDE = (200, 58)  # the home screen with both chart columns
SMALL = (140, 26)  # the Index and Audit pages, and the edit form, are short
FORM = (150, 30)


# ---- the scripted clock -------------------------------------------------------------------

_real_strftime = time.strftime
_clock = [NOW]


def _strftime(fmt, t=None):
    return _real_strftime(fmt, t if t is not None else _clock[0].timetuple())


def at(moment: datetime) -> None:
    """Every timestamp the librarian writes from here on reads `moment`."""
    _clock[0] = moment


time.strftime = _strftime  # the librarian stamps its logs with time.strftime


STOP = frozenset("""a an and are as at be before but by can for from has have how if in into is it
its no not of on one or so than that the then there these this to up use was what when where which
while with without you your we our i my me after all any each every more most new only other same
some""".split())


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


# ---- the scripted answers ---------------------------------------------------------------------

D = ProposalDraft


def draft(folder, kind, conf, why, project=None, area=None, tags=(), status="draft"):
    return D(dest_folder=folder, type=kind, project=project, area=area, status=status,
             tags=list(tags), rationale=why, confidence=conf)


def area(name, kind, conf, why, tags=()):
    return draft(f"Areas/{name}", kind, conf, why, area=name.lower(), tags=tags)


def project(path, kind, conf, why, tags=()):
    return draft(f"Projects/{path}", kind, conf, why, project=path.split("/")[0], tags=tags)


def recipe(conf, why, tags=()):
    return draft("Resources/Recipes", "recipe", conf, why, tags=tags)


# Notes in examples/arrivals/, filed over the two weeks before NOW: (title, answer, what the human
# did). Two batches a week or so, as a person would.
HISTORY = [
    ("Tomato varieties", area("Garden", "reference", 0.84, "Varieties for the greenhouse border; "
     "sits with the other garden notes.", ["tomatoes"]), "approve"),
    ("Router firmware", area("Homelab", "todo", 0.81, "A task for the home network; the VLAN notes "
     "are in Homelab."), "approve"),
    ("Offline mode", project("garden-planner/Design", "design", 0.62, "A feature design for an "
     "app; the garden planner is the app project with a Design folder."), "edit"),
    ("Pizza dough", recipe(0.93, "A recipe; the conventions put every recipe in Resources/Recipes.",
     ["baking"]), "approve"),
    ("Book list from lunch", draft("Resources/Reading", "reference", 0.44, "Book "
     "recommendations; closest to the reading list.", tags=["books"]), "reject"),
    ("Grafana alerts", area("Homelab", "ops", 0.86, "Alerting for the NAS pools and nodes.",
     ["monitoring"]), "approve"),
    ("Pruning the apples", area("Garden", "how-to", 0.88, "Winter pruning for the apple trees."),
     "approve"),
    ("Bank CSV quirks", project("home-budget/Design", "design", 0.79, "Importer details for the "
     "home budget app."), "approve"),
    ("Splitting bills", area("Finances", "reference", 0.58, "A rule for shared money; no envelope "
     "design note mentions sharing yet."), "edit"),
    ("Compost thermometer", area("Garden", "log", 0.76, "A reading from the compost bays."),
     "approve"),
    ("Seed order", area("Garden", "todo", 0.8, "A garden task with a deadline."), "skip"),
    ("Cabinet handles", project("kitchen-renovation", "reference", 0.83, "A fitting for the "
     "kitchen renovation."), "approve"),
    ("Curry night", recipe(0.71, "A meal plan built on the green curry paste recipe.",
     ["thai"]), "approve"),
    ("Interval sessions", area("Health", "reference", 0.87, "Part of the running plan.",
     ["running"]), "approve"),
    ("Certificate renewal", area("Homelab", "reference", 0.82, "About the reverse proxy's "
     "certificates."), "approve"),
    ("Printable bed plan", project("garden-planner/Design", "design", 0.77, "A feature the "
     "allotment club asked for at the kickoff."), "approve"),
    ("Lightning talk", area("Career", "idea", 0.85, "A talk idea, like the others in Career."),
     "approve"),
    ("Bread rolls", recipe(0.92, "A recipe.", ["baking"]), "approve"),
    ("Restore test November", area("Homelab", "log", 0.83, "The monthly restore test from the "
     "backup rotation note."), "approve"),
    ("Worktop sample", project("kitchen-renovation", "log", 0.8, "A decision for the kitchen "
     "worktops."), "approve"),
]

UNDONE = "Curry night"  # applied, then undone from History the next day
PARKED = "Holiday ideas"

# Notes waiting in examples/vault/Inbox/: proposed when the app opens.
WAITING = {
    "Proxmox 9.1 upgrade": area("Homelab", "how-to", 0.87, "Step-by-step upgrade for the cluster, "
                                "next to the backup note it says to read first.", ["proxmox"]),
    "Sync conflicts": project("garden-planner/Design", "design", 0.74, "How the planner handles "
                              "two people editing one bed plan."),
    "Garlic": area("Garden", "how-to", 0.86, "Growing notes for the garden."),
    "Cinnamon buns": recipe(0.94, "A recipe; recipes go in Resources/Recipes.", ["baking"]),
    "Weekly review": draft("Resources/Routines", "how-to", 0.46, "A personal routine. No folder "
                           "fits, so a new one under Resources.", tags=["routine"]),
    "thoughts on the electrician": project("kitchen-renovation", "todo", 0.68, "About the "
                                           "electrician the kitchen renovation needs."),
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
    groups = [HISTORY[i::len(days)] for i in range(len(days))]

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
    entry = next(e for e in UndoLog.for_vault(vault).applied()
                 if e["src"] == f"Inbox/{UNDONE}.md")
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
        await pilot.resize_terminal(*FORM)
        await select(pilot, app, "Weekly review")  # no folder fits: the form warns about a new one
        await pilot.press("e")
        await until(pilot, lambda: isinstance(app.screen, EditScreen))
        await pilot.pause(0.5)
        save(app, "edit")
        await pilot.press("escape")
        await until(pilot, lambda: isinstance(app.screen, InboxScreen))
        await pilot.resize_terminal(*SIZE)

        # The animation: file a note, then undo it from History.
        await select(pilot, app, "Proxmox 9.1 upgrade")
        save(app, "inbox")
        frame(app)
        await pilot.press("a")
        await pilot.pause(0.3)
        frame(app)
        await pilot.press("ctrl+s")
        await until(pilot, lambda: state(app, "Proxmox 9.1 upgrade") == "applied")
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

        await pilot.resize_terminal(*SMALL)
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
