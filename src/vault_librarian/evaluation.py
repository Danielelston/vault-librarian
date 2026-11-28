"""Eval harness: hide where already-filed notes live, ask the agent, score the answer.

Reads only. Each test note is presented as an Inbox file with its frontmatter stripped and is hidden
from the agent's tools, so the agent cannot look up its own location.
"""

import json
import random
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

from vault_librarian.graph import State, build_graph, run_note
from vault_librarian.schemas import FOLDER_DEPTH
from vault_librarian.vault import INBOX, Note, Vault

# Filing there is by age or status, not by topic, so it is not a fair label.
SKIP_TOP_LEVEL = frozenset({INBOX, "Archive"})
MIN_BODY_CHARS = 100


@dataclass(frozen=True)
class Case:
    path: str
    folder: str  # true folder, truncated to what the agent is shown (FOLDER_DEPTH levels)
    top: str  # first path component
    owner: str | None  # "project:<slug>" / "area:<slug>", derived from the folder
    type: str | None  # true `type` property, if the note had one


@dataclass
class Result:
    case: Case
    pred_folder: str | None = None
    pred_type: str | None = None
    pred_owner: str | None = None
    confidence: float | None = None
    answered: bool = False  # produced a valid proposal (low confidence still counts)
    needs_human: bool = False
    seconds: float = 0.0
    error: str | None = None  # the run itself failed (e.g. model unreachable)
    reasons: list[str] = field(default_factory=list)
    # cost (all architectures) and the critic trace (v2)
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    first_folder: str | None = None  # v2: the classifier's answer before any critic bounce
    first_type: str | None = None
    bounces: int = 0
    critiques: list[dict] = field(default_factory=list)


class Usage(BaseCallbackHandler):
    """Counts chat-model calls and tokens for one note."""

    def __init__(self) -> None:
        self.calls = self.tokens_in = self.tokens_out = 0

    def on_llm_end(self, response, **kwargs) -> None:
        self.calls += 1
        for gens in response.generations:
            for g in gens:
                um = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                self.tokens_in += um.get("input_tokens", 0)
                self.tokens_out += um.get("output_tokens", 0)


def truncate_folder(folder: str, depth: int = FOLDER_DEPTH) -> str:
    return "/".join(folder.split("/")[:depth])


def owner_of(folder: str) -> str | None:
    parts = folder.split("/")
    if len(parts) > 1 and parts[0] in {"Projects", "Areas"}:
        return f"{'project' if parts[0] == 'Projects' else 'area'}:{parts[1].lower()}"
    return None


def build_cases(
    vault: Vault, *, sample: int, seed: int, min_chars: int = MIN_BODY_CHARS
) -> tuple[list[Case], list[Case]]:
    """Return (sampled cases, whole candidate population). Seeded, so runs are comparable."""
    population: list[Case] = []
    for path in vault.iter_notes():
        rel = vault.rel(path)
        parts = rel.split("/")
        if len(parts) < 2 or parts[0] in SKIP_TOP_LEVEL:
            continue
        note = vault.read_note(rel)
        if note.parse_error or len(note.body.strip()) < min_chars:
            continue
        folder = truncate_folder("/".join(parts[:-1]))
        kind = note.meta.get("type")
        population.append(
            Case(rel, folder, parts[0], owner_of(folder), str(kind) if kind else None)
        )
    rng = random.Random(seed)
    picked = rng.sample(population, min(sample, len(population)))
    return sorted(picked, key=lambda c: c.path), population


def frozen_cases(
    vault: Vault,
    *,
    sample: int,
    seed: int,
    store: Path,
    resample: bool = False,
    min_chars: int = MIN_BODY_CHARS,
) -> tuple[list[Case], list[Case], list[str]]:
    """Like build_cases, but the sampled paths are saved on first use and reused afterwards.

    New notes in the vault would otherwise reshuffle a seeded sample, making runs incomparable.
    Labels (folder, type) are always read fresh from the vault. Returns (cases, population,
    missing), where `missing` lists saved paths that are no longer candidates (moved or deleted).
    """
    picked, population = build_cases(vault, sample=sample, seed=seed, min_chars=min_chars)
    path = sample_path(store, seed=seed, sample=sample)
    if resample or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seed": seed,
            "sample": sample,
            "created": time.strftime("%Y-%m-%d"),
            "paths": [c.path for c in picked],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        return picked, population, []
    saved = json.loads(path.read_text())["paths"]
    by_path = {c.path: c for c in population}
    return (
        [by_path[p] for p in saved if p in by_path],
        population,
        [p for p in saved if p not in by_path],
    )


def sample_path(store: Path, *, seed: int, sample: int) -> Path:
    return store / "samples" / f"seed{seed}-n{sample}.json"


def present_as_inbox(vault: Vault, case: Case) -> tuple[str, Note]:
    """The note as an unfiled Inbox arrival: same filename and body, no frontmatter or real path."""
    real = vault.read_note(case.path)
    fake_path = f"{INBOX}/{case.path.rsplit('/', 1)[-1]}"
    return fake_path, Note(fake_path, {}, real.body)


def result_from_state(
    case: Case, state: State, seconds: float, usage: Usage | None = None
) -> Result:
    res = _result(case, state, seconds)
    if usage is not None:
        res.llm_calls, res.tokens_in, res.tokens_out = (
            usage.calls,
            usage.tokens_in,
            usage.tokens_out,
        )
    if state.get("checked"):  # v1 fact check asked the model to reconsider once
        res.bounces = 1
    first = state.get("first_draft")
    if first is not None:
        res.first_folder, res.first_type = truncate_folder(first.dest_folder), first.type
    res.bounces = max(res.bounces, state.get("bounces", 0))
    res.critiques = list(state.get("critiques", []))
    return res


def _result(case: Case, state: State, seconds: float) -> Result:
    draft = state.get("draft")
    if state.get("error"):
        return Result(case, seconds=seconds, error=state["error"])
    answered = draft is not None and not state.get("errors")
    return Result(
        case,
        pred_folder=truncate_folder(draft.dest_folder) if answered else None,
        pred_type=draft.type if answered else None,
        pred_owner=owner_of(draft.dest_folder.strip("/")) if answered else None,
        confidence=draft.confidence if answered else None,
        answered=answered,
        needs_human=state.get("needs_human", False),
        seconds=seconds,
        reasons=list(state.get("reasons", [])),
    )


def run_eval(
    vault: Vault,
    model,
    cases: list[Case],
    on_result: Callable[[int, Result], None] | None = None,
    index=None,
    neighbours: bool = True,
    arch: str = "v1",
    critic_model=None,
    critic: str = "llm",
    checks: bool = True,
    on_read: Callable[[str], None] | None = None,
) -> list[Result]:
    # Link candidates stay off: they list paths, so they would leak folders even without neighbours.
    if arch == "v2":
        if on_read is not None:
            raise ValueError("v2 reads notes outside the tools, so it cannot keep a send log")
        from vault_librarian.graph_v2 import build_graph_v2

        graph = build_graph_v2(
            model,
            vault,
            index=index,
            critic_model=critic_model,
            critic=critic,
            neighbours=neighbours,
            links=False,
        )
    elif arch == "v1":
        graph = build_graph(
            model,
            vault,
            index=index,
            neighbours=neighbours,
            links=False,
            checks=checks,
            on_read=on_read,
        )
    else:
        raise ValueError(f"unknown architecture: {arch!r}")
    results: list[Result] = []
    for i, case in enumerate(cases, 1):
        start = time.monotonic()
        usage = Usage()
        try:
            fake_path, note = present_as_inbox(vault, case)
            with vault.held_out(case.path):
                state = run_note(graph, fake_path, note, callbacks=[usage])
            res = result_from_state(case, state, time.monotonic() - start, usage)
        except Exception as exc:  # a dead model must not kill the whole run
            res = Result(
                case, seconds=time.monotonic() - start, error=f"{type(exc).__name__}: {exc}"
            )
        results.append(res)
        if on_result:
            on_result(i, res)
    return results


# ---- scoring ---------------------------------------------------------------


def _rate(hits: int, total: int) -> float | None:
    return hits / total if total else None


def _metric(
    results: list[Result], correct: Callable[[Result], bool], labelled=lambda r: True
) -> dict:
    pool = [r for r in results if labelled(r)]
    answered = [r for r in pool if r.answered]
    hits = sum(1 for r in pool if r.answered and correct(r))
    return {
        "n": len(pool),
        "correct": hits,
        "accuracy": _rate(hits, len(pool)),  # abstaining counts as wrong
        "accuracy_when_answered": _rate(hits, len(answered)),
    }


def score(results: list[Result], population: list[Case]) -> dict:
    n = len(results)
    answered = [r for r in results if r.answered]
    right = [r for r in answered if r.pred_folder == r.case.folder]
    wrong = [r for r in answered if r.pred_folder != r.case.folder]

    def mean_conf(rs: list[Result]) -> float | None:
        return sum(r.confidence for r in rs) / len(rs) if rs else None

    top_folder, _ = Counter(c.folder for c in population).most_common(1)[0]
    baseline_hits = sum(1 for r in results if r.case.folder == top_folder)
    return {
        "n": n,
        "answered": len(answered),
        "needs_human": sum(1 for r in results if r.needs_human),
        "errors": sum(1 for r in results if r.error),
        "folder": _metric(results, lambda r: r.pred_folder == r.case.folder),
        "top_level": _metric(results, lambda r: r.pred_folder.split("/")[0] == r.case.top),
        "owner": _metric(results, lambda r: r.pred_owner == r.case.owner),
        "type": _metric(
            results, lambda r: r.pred_type == r.case.type, lambda r: r.case.type is not None
        ),
        "confidence_when_right": mean_conf(right),
        "confidence_when_wrong": mean_conf(wrong),
        "mean_seconds": sum(r.seconds for r in results) / n if n else None,
        "mean_llm_calls": sum(r.llm_calls for r in results) / n if n else None,
        "mean_tokens": sum(r.tokens_in + r.tokens_out for r in results) / n if n else None,
        "critic": critic_stats(results),
        "baseline_majority_folder": {"folder": top_folder, "accuracy": _rate(baseline_hits, n)},
    }


def critic_stats(results: list[Result]) -> dict | None:
    """v2 only: how often the critic bounced, and whether each bounce fixed or broke the answer."""
    if not any(r.critiques for r in results):
        return None
    bounced = [r for r in results if r.bounces]
    out = {
        "reviewed": sum(1 for r in results if r.critiques),
        "bounced": len(bounced),
        # how good the critic is at spotting errors: bounces on answers that were already right
        "bounced_when_right": sum(1 for r in bounced if r.first_folder == r.case.folder),
    }
    for key, first, final, truth in [
        ("folder", lambda r: r.first_folder, lambda r: r.pred_folder, lambda r: r.case.folder),
        ("type", lambda r: r.first_type, lambda r: r.pred_type, lambda r: r.case.type),
    ]:
        pool = [r for r in bounced if truth(r) is not None]
        out[key] = {
            "fixed": sum(1 for r in pool if first(r) != truth(r) and final(r) == truth(r)),
            "broke": sum(1 for r in pool if first(r) == truth(r) and final(r) != truth(r)),
            "changed": sum(1 for r in pool if first(r) != final(r)),
        }
    out["still_objecting"] = sum(
        1
        for r in results
        if any(x.startswith(("critic still objects", "check: ")) for x in r.reasons)
    )
    out["critic_errors"] = sum(1 for r in results for c in r.critiques if "error" in c)
    return out


def _pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{x * 100:4.0f}%"


def format_summary(summary: dict) -> str:
    rows = []
    for key, label in [
        ("folder", "folder (exact)"),
        ("top_level", "top-level folder"),
        ("owner", "project/area"),
        ("type", "type"),
    ]:
        m = summary[key]
        rows.append(
            f"  {label:<18}{_pct(m['accuracy'])}  ({m['correct']}/{m['n']})"
            f"   when answered: {_pct(m['accuracy_when_answered'])}"
        )
    b = summary["baseline_majority_folder"]
    cw, cr = summary["confidence_when_wrong"], summary["confidence_when_right"]
    return "\n".join(
        [
            f"notes: {summary['n']}   answered: {summary['answered']}   "
            f"needs-human: {summary['needs_human']}   run errors: {summary['errors']}",
            *rows,
            f"  baseline (always '{b['folder']}'): folder {_pct(b['accuracy'])}",
            f"  mean confidence  right: {cr if cr is None else round(cr, 2)}   "
            f"wrong: {cw if cw is None else round(cw, 2)}",
            f"  mean time per note: {summary['mean_seconds']:.1f}s   "
            f"LLM calls: {summary.get('mean_llm_calls') or 0:.1f}   "
            f"tokens: {summary.get('mean_tokens') or 0:.0f}",
            *_critic_lines(summary.get("critic")),
        ]
    )


def _critic_lines(c: dict | None) -> list[str]:
    if not c:
        return []
    f, t = c["folder"], c["type"]
    return [
        f"  critic: bounced {c['bounced']}/{c['reviewed']}"
        f" (folder already right in {c['bounced_when_right']})"
        f"   still objecting: {c['still_objecting']}"
        f"   errors: {c['critic_errors']}",
        f"    folder: fixed {f['fixed']}, broke {f['broke']}, changed {f['changed']}"
        f"   type: fixed {t['fixed']}, broke {t['broke']}, changed {t['changed']}",
    ]


def save(out_dir: Path, meta: dict, summary: dict, results: list[Result]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = str(meta["model"]).replace(":", "-").replace("/", "-") + f"-{meta.get('arch', 'v1')}"
    path = out_dir / f"{stamp}-{tag}-seed{meta['seed']}.json"
    payload = {"meta": meta, "summary": summary, "results": [asdict(r) for r in results]}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return path
