"""Take the README's screenshots and animation from the demo vault.

    uv run python scripts/media.py demo DIR       # the demo vault at DIR (must not exist)
    uv run python scripts/media.py shots OUT      # screenshots and the animation into OUT

The demo vault (`tests/demo.py`) is the invented example vault in `examples/` with two weeks of
scripted history. Needs Chromium (to render Textual's SVGs) and ImageMagick (for the GIF). No
network, no Ollama, never a real vault.
"""

import argparse
import asyncio
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))  # the demo vault and scripted model live with the tests

import demo  # noqa: E402

SIZE = (150, 44)  # terminal columns x rows for each screenshot
WIDE = (200, 58)  # the home screen with both chart columns
SMALL = (140, 26)  # the Index and Audit pages, and the edit form, are short
FORM = (150, 30)
DEMO = Path(tempfile.gettempdir()) / "vault-librarian-demo"  # fixed: its path shows on screen


async def until(pilot, cond, timeout=10.0):
    for _ in range(int(timeout / 0.05)):
        if cond():
            return
        await pilot.pause(0.05)
    raise SystemExit("timed out waiting for the TUI")


async def take(out: Path) -> list[Path]:
    """Every screenshot and the animation's frames, as SVG. Returns the frames in order."""
    from vault_librarian.audit_page import AuditPage
    from vault_librarian.history import HistoryPage
    from vault_librarian.home import ConfirmScreen, HomeScreen, LibrarianApp
    from vault_librarian.index_page import IndexPage
    from vault_librarian.tui import EditScreen, InboxScreen

    vault = demo.fresh(DEMO)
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

    app = LibrarianApp(demo.context(vault))
    async with app.run_test(size=WIDE) as pilot:
        await until(
            pilot,
            lambda: (
                isinstance(app.screen, HomeScreen)
                and "waiting" in text(app, "#inbox-line")
                and "loaded" in text(app, "#models")
            ),
        )
        await pilot.pause(1.0)
        save(app, "home")
        await pilot.press("q")

    app = LibrarianApp(demo.context(vault))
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
    for name in (
        os.environ.get("CHROMIUM", ""),
        "chromium",
        "google-chrome-stable",
        "google-chrome",
        "chrome",
    ):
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
        subprocess.run(
            [
                browser(),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                f"--window-size={int(w)},{int(h) + 1}",
                f"--screenshot={dest}",
                local.as_uri(),
            ],
            check=True,
            capture_output=True,
        )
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
    subprocess.run(
        ["magick", *args, "-resize", f"{width}x", "-layers", "Optimize", "-loop", "0", str(dest)],
        check=True,
    )


def shots(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="librarian-shots-"))
    try:
        with demo.clock():  # the Inbox's batch id and the undo log read the demo's time too
            frames = asyncio.run(take(work))
        for svg in sorted(work.glob("*.svg")):
            png(svg, (out if not svg.name.startswith("frame-") else work) / f"{svg.stem}.png")
        gif([work / f"{f.stem}.png" for f in frames], out / "file-and-undo.gif")
    finally:
        shutil.rmtree(work)
        demo.remove(DEMO)
    for path in sorted(out.iterdir()):
        print(f"{path}  {path.stat().st_size // 1024} KB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo").add_argument("dir", type=Path)
    sub.add_parser("shots").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.cmd == "demo":
        vault = demo.build(args.dir.resolve())
        print(f"demo vault at {vault.root}")
    else:
        shots(args.out.resolve())


if __name__ == "__main__":
    main()
