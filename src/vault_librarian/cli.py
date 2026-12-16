"""CLI entrypoint."""

import time
from contextlib import ExitStack
from pathlib import Path
from typing import Annotated

import typer

from vault_librarian import __version__
from vault_librarian.config import Settings, VaultNotConfigured
from vault_librarian.doctor import all_required_ok, run_checks
from vault_librarian.vault import Vault

app = typer.Typer(help="File and link notes in an Obsidian vault, with human approval.")

Provider = Annotated[
    str | None,
    typer.Option(
        help="ollama (default, local) or chatgpt (cloud, parked). Overrides LIBRARIAN_PROVIDER."
    ),
]
Yes = Annotated[
    bool, typer.Option("--yes", help="Cloud runs: send without asking (the list is still shown).")
]


def _settings(provider: str | None) -> Settings:
    """Built fresh, not copied, so the cloud exclude rule is always applied."""
    return Settings(provider=provider) if provider else Settings()


def _vault(s: Settings) -> Vault:
    try:
        return s.open_vault()
    except VaultNotConfigured as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


def _model(s: Settings):
    from vault_librarian.chatgpt import ChatGPTUnavailable
    from vault_librarian.config import make_model

    try:
        return make_model(s)
    except ChatGPTUnavailable as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


def _gate(s: Settings, vault: Vault, targets: list[str], *, neighbours: bool, yes: bool):
    """The send log for a cloud run once approved; None for a local run (privacy gate)."""
    from vault_librarian.privacy import SendRefused, gate

    try:
        return gate(
            s,
            vault,
            targets,
            neighbours=neighbours,
            yes=yes,
            echo=typer.echo,
            confirm=lambda q: typer.confirm(q, default=False),
        )
    except SendRefused as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


@app.command()
def config() -> None:
    """Show the effective settings."""
    s = Settings()
    typer.echo(f"vault_root: {s.vault_root or '(not set: LIBRARIAN_VAULT_ROOT)'}")
    typer.echo(f"provider:   {s.provider}")
    typer.echo(f"model:      {s.chat_model}")
    typer.echo(f"num_ctx:    {s.ollama_num_ctx}")
    typer.echo(f"ollama_url: {s.ollama_url}")
    typer.echo(f"private:    {', '.join(s.private_folders) or '(none)'}")
    typer.echo(f"excludes:   {', '.join(s.excludes)}")
    typer.echo(f"intake:     {s.intake}")


@app.command()
def doctor() -> None:
    """Check the vault, conventions docs, excluded folders and model backends."""
    checks = run_checks(Settings())
    for c in checks:
        mark = "ok  " if c.ok else ("FAIL" if c.required else "warn")
        typer.echo(f"[{mark}] {c.name}: {c.detail}")
    if not all_required_ok(checks):
        raise typer.Exit(code=1)


@app.command()
def survey() -> None:
    """Draft a conventions doc from the vault's folders, types and tags (read-only, prints it).

    Review the output, then save it as the conventions doc: librarian survey > draft.md
    """
    from vault_librarian.survey import survey as run_survey

    typer.echo(run_survey(_vault(Settings())), nl=False)


@app.command("login-chatgpt")
def login_chatgpt(
    device: Annotated[
        bool, typer.Option(help="Device-code login, for a machine with no browser.")
    ] = False,
) -> None:
    """Log in with a ChatGPT subscription for the parked cloud backend. Unofficial; see README."""
    from vault_librarian.chatgpt import ChatGPTUnavailable, login

    try:
        store = login(device=device)
    except ChatGPTUnavailable as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"logged in; token saved to {store}")


@app.command("list-inbox")
def list_inbox() -> None:
    """List notes waiting in the Inbox (read-only)."""
    s = Settings()
    notes = _vault(s).inbox()
    if not notes:
        typer.echo("Inbox is empty.")
        return
    for n in notes:
        meta = n.summary()
        tag = "fm" if meta["has_frontmatter"] else "--"
        typer.echo(f"[{tag}] {n.path}  ({n.title})")
    typer.echo(f"\n{len(notes)} note(s)")


@app.command()
def propose(
    paths: Annotated[
        list[str] | None,
        typer.Argument(help="Vault-relative note paths. Default: the Inbox."),
    ] = None,
    provider: Provider = None,
    yes: Yes = False,
) -> None:
    """Propose where each note belongs. Dry run: nothing in the vault is changed."""
    from vault_librarian.graph import build_graph, format_result, run_note

    s = _settings(provider)
    vault = _vault(s)
    targets = list(paths or [n.path for n in vault.inbox()])
    if not targets:
        typer.echo("Nothing to propose: the Inbox is empty.")
        return
    with ExitStack() as stack:
        index = _open_index(s, vault, stack)
        log = _gate(s, vault, targets, neighbours=index is not None, yes=yes)
        graph = build_graph(_model(s), vault, index=index, on_read=log and log.read)
        for target in targets:
            typer.echo(format_result(vault, run_note(graph, target)) + "\n")
    typer.echo(f"{len(targets)} note(s) processed. Dry run: no files were changed.")


def _index(s: Settings, vault: Vault):
    """The related-notes index, opened (not updated) with the configured local embedder."""
    from vault_librarian.config import make_embedder
    from vault_librarian.index import Index

    return Index(vault, make_embedder(s), s.ollama_embed_model)


def _open_index(s: Settings, vault: Vault, stack: ExitStack, echo=typer.echo):
    """The related-notes index, brought up to date; None (with a warning) if it is unavailable."""
    from vault_librarian.config import make_embedder
    from vault_librarian.index import Index

    try:
        idx = stack.enter_context(Index(vault, make_embedder(s), s.ollama_embed_model))
        counts = idx.update()
    except Exception as exc:  # embeddings are an aid; filing still works without them
        echo(f"related notes off (index unavailable: {type(exc).__name__}: {exc})")
        return None
    changed = {k: v for k, v in counts.items() if v and k not in ("unchanged", "chunks")}
    if changed:
        echo("index updated: " + ", ".join(f"{k} {v}" for k, v in changed.items()))
    return idx


@app.command("index")
def index_cmd(
    rebuild: Annotated[bool, typer.Option(help="Re-embed every note from scratch.")] = False,
) -> None:
    """Build or update the related-notes index in <vault>/.librarian. Notes are not changed."""
    from vault_librarian.config import make_embedder
    from vault_librarian.index import Index

    s = Settings()
    vault = _vault(s)
    start = time.monotonic()
    done = 0

    def progress(path: str) -> None:
        nonlocal done
        done += 1
        if done % 20 == 0:
            typer.echo(f"  {done} notes embedded...")

    with Index(vault, make_embedder(s), s.ollama_embed_model) as idx:
        counts = idx.update(rebuild=rebuild, progress=progress)
        stats = idx.stats()
    typer.echo(
        ", ".join(f"{k} {v}" for k, v in counts.items())
        + f"  ({time.monotonic() - start:.0f}s)\nindex: {stats['notes']} notes, "
        f"{stats['chunks']} chunks at {vault.root}/.librarian/index.sqlite"
    )


def _show_pending(pending: dict) -> None:
    from vault_librarian.triage import pending_lines

    typer.echo(f"\n{pending['note_path']}")
    for line in pending_lines(pending):
        typer.echo(f"  {line}")


def _ask(pending: dict) -> dict | None:
    """The human's answer for one paused note, or None to quit (the note stays paused)."""
    from vault_librarian.triage import can_approve

    ok = can_approve(pending)
    options = ("[a]pprove " if ok else "") + "[r]eject [e]dit [s]kip [q]uit"
    while True:
        choice = typer.prompt(options, default="e" if not ok else "a").strip().lower()[:1]
        if choice == "a" and ok:
            new = pending.get("new_folders") or []
            if new and not typer.confirm(
                f"  Create {len(new)} new folder(s): {', '.join(f + '/' for f in new)}?"
            ):
                continue
            return {"action": "approve"}
        if choice == "r":
            return {"action": "reject"}
        if choice == "s":
            return {"action": "skip"}
        if choice == "q":
            return None
        if choice == "e":
            from vault_librarian.triage import EDIT_HELP, edit_defaults, format_edit, parse_edit

            defaults = edit_defaults(pending)
            typer.echo(f"  edit: {EDIT_HELP}")
            while True:
                line = typer.prompt("  ", default=format_edit(*defaults))
                edits = parse_edit(line, defaults, pending.get("links", []))
                if isinstance(edits, dict):
                    return {"action": "edit", "edits": edits}
                typer.echo(f"  x {edits}")


@app.command()
def triage(
    paths: Annotated[
        list[str] | None,
        typer.Argument(help="Vault-relative note paths. Default: the Inbox."),
    ] = None,
    batch: Annotated[
        str | None, typer.Option(help="Resume this batch (paused notes continue where they were).")
    ] = None,
    provider: Provider = None,
    yes: Yes = False,
    retry: bool = typer.Option(
        False, "--retry", help="Restart interrupted proposals after checking History."
    ),
) -> None:
    """File notes with your approval: propose, show the change, apply only what you approve.

    Parked notes are left out unless named. Notes made outside the Inbox are reviewed in the TUI.
    """
    from vault_librarian.graph import build_graph
    from vault_librarian.triage import (
        advance,
        new_batch_id,
        open_checkpointer,
        outcome,
        status,
    )

    s = _settings(provider)
    vault = _vault(s)
    if paths:
        targets = list(paths)
    else:
        from datetime import datetime

        from vault_librarian.intake import parked

        skip = parked(vault, datetime.now())
        targets = [n.path for n in vault.inbox() if n.path not in skip]
    if not targets:
        typer.echo("Nothing to triage: the Inbox is empty.")
        return
    batch = batch or new_batch_id()
    log = _activity(s, vault)
    typer.echo(f"vault: {vault.root}\nbatch: {batch}  ({len(targets)} note(s))")
    counts = {"applied": 0, "rejected": 0, "skipped": 0, "failed": 0}
    with ExitStack() as stack:
        saver = stack.enter_context(open_checkpointer(vault))
        index = _open_index(s, vault, stack)
        send_log = _gate(s, vault, targets, neighbours=index is not None, yes=yes)
        graph = build_graph(
            _model(s),
            vault,
            approval=True,
            checkpointer=saver,
            index=index,
            on_read=send_log and send_log.read,
        )
        for path in targets:
            current = status(graph, batch, path)
            if retry and current in ("interrupted", "failed"):
                from vault_librarian.triage import forget

                forget(graph, batch, path)
            if current == "done":
                typer.echo(f"\n{path}: already handled in this batch")
                continue
            try:
                step = advance(graph, batch, path, log=log)
            except Exception as exc:
                typer.echo(
                    f"Proposal failed for {path} ({type(exc).__name__}). "
                    f"Retry with librarian triage --batch {batch} --retry",
                    err=True,
                )
                raise typer.Exit(code=1) from exc
            while step.pending is not None:
                _show_pending(step.pending)
                answer = _ask(step.pending)
                if answer is None:
                    typer.echo(f"\nPaused. Resume with: librarian triage --batch {batch}")
                    _summary(counts, batch)
                    return
                step = advance(graph, batch, path, answer, log=log)
            kind, line = outcome(step.values)
            counts[kind] += 1
            if kind in ("applied", "failed"):
                typer.echo(f"  {'! ' if kind == 'failed' else ''}{line}")
    _summary(counts, batch)


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """File and link notes in an Obsidian vault, with human approval. No command: open the TUI."""
    if ctx.invoked_subcommand is None:
        _run_tui("home")


Paths = Annotated[
    list[str] | None, typer.Argument(help="Vault-relative note paths. Default: the Inbox.")
]
BatchOpt = Annotated[
    str | None,
    typer.Option(help="Resume this batch. Default: the newest paused batch, else a new one."),
]


@app.command()
def inbox(paths: Paths = None, batch: BatchOpt = None) -> None:
    """Open the TUI on its Inbox page: triage with a note preview, an edit form and propose-ahead.

    Same approval and undo as `triage`. Keys: a/r/s mark, ctrl+s submit, e edit, ctrl+r rerun,
    h home, q quit (pauses the batch).
    """
    _run_tui("inbox", batch=batch, targets=list(paths) if paths else None)


@app.command(hidden=True)
def tui(paths: Paths = None, batch: BatchOpt = None) -> None:
    """Old name of `inbox`."""
    _run_tui("inbox", batch=batch, targets=list(paths) if paths else None)


def _run_tui(start: str, batch: str | None = None, targets: list[str] | None = None) -> None:
    from vault_librarian.home import Context, FirstRunApp, LibrarianApp

    s = Settings()
    if s.cloud:
        typer.echo("The TUI runs local models only; use `vlib triage` for a cloud run.", err=True)
        raise typer.Exit(code=1)
    if s.vault_root is None:
        FirstRunApp(lambda: run_checks(Settings())).run()
        return
    vault = _vault(s)
    app_ref: list[LibrarianApp] = []

    def setup():  # a fresh Inbox session's graph setup, run on that session's graph thread
        from vault_librarian.config import make_model
        from vault_librarian.graph import build_graph
        from vault_librarian.triage import open_checkpointer

        def run(stack: ExitStack):
            saver = stack.enter_context(open_checkpointer(vault))
            app = app_ref[0]
            say = lambda m: app.call_from_thread(app.notify, m)  # noqa: E731
            index = _open_index(s, vault, stack, echo=say)
            return build_graph(make_model(s), vault, approval=True, checkpointer=saver, index=index)

        return run

    from vault_librarian.activity import ActivityLog

    ctx = Context(
        vault=vault,
        setup=setup,
        log=ActivityLog.for_vault(vault, model=s.chat_model),
        eval_dirs=[eval_dir(vault)],
        checks=lambda: run_checks(Settings()),
        models=_model_status(s, vault),
        intake=s.intake,
        open_index=lambda: _index(s, vault),
    )
    app = LibrarianApp(ctx, start=start, batch=batch, targets=targets)
    app_ref.append(app)
    try:
        result = app.run()
    finally:
        app.stop_all()  # however the app ended, let a step in progress (an apply) finish
    if result is None:
        return
    counts = {
        k: result.counts.get(k, 0)
        for k in ("applied", "rejected", "skipped", "parked", "kept", "failed")
    }
    if result.unfinished:
        typer.echo(
            f"Paused, {result.unfinished} note(s) open. Resume with: vlib inbox --batch "
            f"{result.batch} (or open vlib and press 1)"
        )
    _summary(counts, result.batch)


def _model_status(s: Settings, vault: Vault):
    """For home's model panel: Ollama's loaded and installed models. The GPU is detected once."""
    from functools import cache

    from vault_librarian.hardware import detect_gpus
    from vault_librarian.models import model_status
    from vault_librarian.stats import best_eval

    gpus = cache(detect_gpus)
    return lambda: model_status(
        s.ollama_url, s.chat_model, s.ollama_num_ctx, gpus(), best_eval([eval_dir(vault)])
    )


def eval_dir(vault: Vault) -> Path:
    """Where `eval` saves results and frozen samples, and where home reads them: in the vault's
    state folder, so they do not depend on where the command is run."""
    from vault_librarian.writer import STATE_DIR

    return vault.root / STATE_DIR / "eval"


def _activity(s: Settings, vault: Vault):
    """The activity log for this run, after noting what is in the Inbox now (for the charts)."""
    from vault_librarian.activity import ActivityLog

    log = ActivityLog.for_vault(vault, model=s.chat_model)
    log.track_inbox(vault, [n.path for n in vault.inbox()])
    return log


def _summary(counts: dict[str, int], batch: str) -> None:
    typer.echo("\n" + ", ".join(f"{k} {v}" for k, v in counts.items()))
    if counts["applied"]:
        typer.echo(f"Undo with: librarian undo --batch {batch}")


@app.command()
def compact(
    days: int = typer.Option(90, min=1, help="Keep all checkpoints for this many days."),
    apply: bool = typer.Option(
        False, "--apply", help="Remove intermediate steps. Default is a preview."
    ),
) -> None:
    """Compact old completed threads, keeping final outcomes and the entire undo log."""
    from vault_librarian.triage import compact as compact_threads

    count = compact_threads(_vault(Settings()), days, apply=apply)
    typer.echo(
        f"{count} completed thread(s) "
        + ("compacted." if apply else "eligible. Use --apply to compact.")
    )


@app.command()
def undo(
    last: Annotated[int | None, typer.Option(help="Undo the newest N changes.")] = None,
    batch: Annotated[str | None, typer.Option(help="Undo every change in this batch.")] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
) -> None:
    """Reverse applied changes, newest first (default: the last one)."""
    from vault_librarian.writer import UndoLog, undo_entries

    if last is not None and batch is not None:
        raise typer.BadParameter("use --last or --batch, not both")
    s = Settings()
    vault = _vault(s)
    entries = [
        e
        for e in UndoLog.for_vault(vault).applied()
        if not any(vault.is_excluded(vault.root / e[k]) for k in ("src", "dst"))
    ]
    if batch is not None:
        entries = [e for e in entries if e["batch"] == batch]
    else:
        last = 1 if last is None else last
        entries = entries[-last:] if last > 0 else []
    if not entries:
        typer.echo("Nothing to undo.")
        return
    for e in reversed(entries):
        typer.echo(f"  {e['dst']}  ->  {e['src']}   ({e['batch']}, {e['time']})")
    if not yes and not typer.confirm(f"Undo {len(entries)} change(s) in {vault.root}?"):
        raise typer.Exit()
    failed = 0
    for entry, error in undo_entries(vault, [e["id"] for e in entries]):
        if error:
            failed += 1
            typer.echo(f"  ! {entry['dst']}: {error}")
        else:
            typer.echo(f"  restored {entry['src']}")
    if failed:
        raise typer.Exit(code=1)


@app.command()
def history(
    limit: Annotated[int, typer.Option(help="How many entries to show.")] = 20,
) -> None:
    """List applied changes from the undo log, newest first."""
    from vault_librarian.writer import UndoLog

    s = Settings()
    vault = _vault(s)
    log = UndoLog.for_vault(vault)
    records = log.visible(vault)
    undone = {r["undo"] for r in records if "undo" in r}
    entries = [r for r in records if "id" in r][-limit:]
    if not entries:
        typer.echo("No changes applied yet.")
        return
    for e in reversed(entries):
        mark = "undone " if e["id"] in undone else "applied"
        typer.echo(f"{mark}  {e['time']}  {e['batch']}  {e['src']}  ->  {e['dst']}")


@app.command("eval")
def eval_cmd(
    sample: Annotated[int, typer.Option(help="How many filed notes to test.")] = 30,
    seed: Annotated[int, typer.Option(help="Sampling seed; same seed = same notes.")] = 1,
    model: Annotated[
        str | None, typer.Option(help="Chat model of the provider, e.g. qwen3:14b.")
    ] = None,
    num_ctx: Annotated[int | None, typer.Option(help="Context window override.")] = None,
    out: Annotated[
        Path | None,
        typer.Option(help="Where to save results and samples. Default: <vault>/.librarian/eval."),
    ] = None,
    resample: Annotated[
        bool, typer.Option(help="Draw a new sample instead of reusing the saved one.")
    ] = False,
    neighbours: Annotated[
        bool, typer.Option(help="Show the nearest filed notes as a hint (needs the index).")
    ] = True,
    arch: Annotated[
        str, typer.Option(help="v1: single agent. v2: classifier + critic (experimental).")
    ] = "v1",
    critic_model: Annotated[
        str | None, typer.Option(help="v2: Ollama model for the critic (default: --model).")
    ] = None,
    critic: Annotated[
        str, typer.Option(help="v2: llm (a model reviews) or rules (vault facts only).")
    ] = "llm",
    checks: Annotated[bool, typer.Option(help="v1: fact-based checks after validation.")] = True,
    provider: Provider = None,
    yes: Yes = False,
) -> None:
    """Score the agent on already-filed notes (location and frontmatter hidden). Read-only.

    The first run for a seed and size saves which notes were picked; later runs reuse that list so
    new notes in the vault do not reshuffle the sample. Use --resample to draw a fresh one.
    """
    from vault_librarian.config import make_model
    from vault_librarian.evaluation import (
        format_summary,
        frozen_cases,
        run_eval,
        sample_path,
        save,
        score,
    )

    s = _settings(provider)
    if model:
        s = s.with_model(model)
    if num_ctx:
        s = s.model_copy(update={"ollama_num_ctx": num_ctx})
    vault = _vault(s)
    out = out or eval_dir(vault)
    cases, population, missing = frozen_cases(
        vault, sample=sample, seed=seed, store=out, resample=resample
    )
    frozen = sample_path(out, seed=seed, sample=sample)
    if arch not in ("v1", "v2"):
        raise typer.BadParameter("use v1 or v2", param_hint="--arch")
    if critic not in ("llm", "rules"):
        raise typer.BadParameter("use llm or rules", param_hint="--critic")
    if s.cloud and arch != "v1":
        # v2 is experimental and its linker reads notes outside the tools, so no send log.
        raise typer.BadParameter("cloud runs are v1 only", param_hint="--arch")
    critic_llm = None
    if arch == "v2" and critic == "llm" and critic_model:
        critic_llm = make_model(s.model_copy(update={"ollama_model": critic_model}))
    typer.echo(
        f"arch={arch} provider={s.provider} model={s.chat_model} "
        f"critic={critic if arch == 'v2' else '-'}"
        f"{'/' + critic_model if critic_model else ''} "
        f"ctx={s.ollama_num_ctx} seed={seed}: "
        f"{len(cases)} of {len(population)} candidate notes (read-only), sample {frozen}"
    )
    for path in missing:
        typer.echo(f"  dropped from sample (moved or no longer a candidate): {path}")

    def progress(i: int, r) -> None:
        got = r.pred_folder or ("ERROR" if r.error else "needs-human")
        mark = "ok " if r.answered and r.pred_folder == r.case.folder else "   "
        typer.echo(f"[{i:>3}/{len(cases)}] {mark}{r.case.folder}  <-  {got}  ({r.seconds:.0f}s)")

    with ExitStack() as stack:
        index = _open_index(s, vault, stack) if neighbours else None
        if neighbours and index is None:
            raise typer.Exit(code=1)  # don't silently score a run without the hint it was asked for
        log = _gate(s, vault, [c.path for c in cases], neighbours=neighbours, yes=yes)
        results = run_eval(
            vault,
            _model(s),
            cases,
            progress,
            index=index,
            neighbours=neighbours,
            arch=arch,
            critic_model=critic_llm,
            critic=critic,
            checks=checks,
            on_read=log and log.read,
        )
    summary = score(results, population)
    meta = {
        "provider": s.provider,
        "model": s.chat_model,
        "num_ctx": s.ollama_num_ctx,
        "seed": seed,
        "sample": len(cases),
        "sample_file": str(frozen),
        "dropped": missing,
        "population": len(population),
        "neighbours": neighbours,
        "arch": arch,
        "checks": checks if arch == "v1" else None,
        "critic": critic if arch == "v2" else None,
        "critic_model": critic_model if arch == "v2" and critic == "llm" else None,
        "date": time.strftime("%Y-%m-%d"),
        "send_log": str(log.path) if log else None,
    }
    typer.echo("\n" + format_summary(summary))
    typer.echo(f"\nsaved: {save(out, meta, summary, results)}")


if __name__ == "__main__":
    app()
