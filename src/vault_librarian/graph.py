"""The librarian graph: ingest -> investigate (tool loop) -> decide -> validate -> render.

With `approval=True` it continues render -> approve (interrupt) -> apply. `apply` is the only
node that writes, through `writer.apply_change`. Without approval (propose, eval) nothing can write.
The model is injected so tests can pass a scripted fake.
"""

from collections import Counter
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import ValidationError

from vault_librarian.checks import rule_problems
from vault_librarian.schemas import (
    LOW_CONFIDENCE,
    ProposalDraft,
    RelatedLink,
    VaultFacts,
    folder_check,
    folder_profiles,
    normalize_draft,
    note_types,
    validate_draft,
)
from vault_librarian.tools import make_tools
from vault_librarian.vault import Note, Vault, VaultPathError
from vault_librarian.writer import (
    ApplyError,
    apply_change,
    as_tags,
    link_targets,
    linked_targets,
    planned_changes,
    sha256,
)

MAX_NOTE_PROMPT_CHARS = 6000
MAX_FOLDER_LINES = 150
MAX_PROFILE_TYPES = 3
NEIGHBOURS = 5  # nearest filed notes shown as a hint
CANDIDATES = 8  # search hits fetched per note
MAX_LINKS = 5  # top hits proposed as related links; the model may veto some

SYSTEM_PROMPT = """\
You file notes in an Obsidian vault. For ONE note, decide where it belongs and which
properties it should have. You never rewrite the note's text.

Follow the vault's own rules, quoted below.

{conventions}

Allowed `type` values: {types}
Allowed `status` values: {statuses}
Known projects: {projects}
Known areas: {areas}

Existing folders (prefer one of these). In brackets: the `type` values the notes already
filed there use, most common first. A note usually takes the most common type of its folder:
{folders}

You may call `list_notes` or `read_note` at most {rounds} times to look at similar notes,
for example the other notes in a candidate folder. Then stop and answer.
Lower your confidence if the note is ambiguous or too short to place."""


class State(TypedDict, total=False):
    note_path: str
    note: Note  # optional override (eval): present this note instead of reading note_path
    messages: Annotated[list[AnyMessage], add_messages]
    tool_rounds: int
    draft: ProposalDraft | None
    attempts: int
    errors: list[str]
    needs_human: bool
    reasons: list[str]
    meta: dict[str, Any]  # the note's current frontmatter
    error: str  # ingest failure: the note could not be read
    # approval mode
    batch: str
    source_sha: str  # the file as proposed; apply refuses if it changed since
    edited: bool  # the current draft came from a human edit
    keep_folder: str  # a note made in place: propose keeping it here (a move is only suggested)
    decision: str  # approve / reject / skip / park / keep (only approve goes on to apply)
    applied: dict[str, Any]  # the undo-log entry, once written
    apply_error: str
    # related links
    candidates: list[dict[str, Any]]  # notes the model may link to: path, title
    # multi-agent v2: a critic's objections to an earlier proposal for this note
    feedback: list[str]
    # fact-based checks: nearest notes' folders, and the check's findings for one reconsider
    neighbour_folders: list[str]
    check_notes: list[str]
    checked: int
    folder_warned: bool  # the model was told once its new folder breaks the structure (D23)
    first_draft: ProposalDraft | None  # the answer before a reconsider (for the eval)
    critiques: list[dict[str, Any]]  # one entry per check, as in v2's trace


def _fmt(values: Any) -> str:
    return ", ".join(sorted(values)) or "(none)"


def _folder_lines(folders: tuple[str, ...], profiles: dict[str, Counter[str]]) -> str:
    lines = []
    for folder in folders[:MAX_FOLDER_LINES]:
        counts = profiles.get(folder)
        if counts:
            top = counts.most_common(MAX_PROFILE_TYPES)
            folder += "  [" + ", ".join(f"{kind} {n}" for kind, n in top) + "]"
        lines.append(folder)
    return "\n".join(lines)


def build_graph(
    model: BaseChatModel,
    vault: Vault,
    *,
    max_tool_rounds: int = 3,
    max_attempts: int = 2,
    approval: bool = False,
    checkpointer: Any = None,
    index: Any = None,
    neighbours: bool = True,
    links: bool = True,
    checks: bool = True,
    on_read: Any = None,
):
    """`index` enables search: `neighbours` shows the nearest notes as a hint, `links` offers
    them as related-link candidates. The eval turns `links` off: candidates reveal folders too."""
    facts = VaultFacts.from_vault(vault)
    types_index = note_types(vault)  # per-note, so the eval's held-out note can be dropped
    current: dict[str, str] = {}  # the note being filed, so search never returns it
    tools = make_tools(vault, index, current, on_read)
    tool_map = {t.name: t for t in tools}
    investigator = model.bind_tools(tools)
    decider = model.with_structured_output(ProposalDraft)

    conventions = vault.conventions()

    def system_prompt() -> str:
        profiles = folder_profiles(types_index, hidden=vault.held_out_paths)
        return SYSTEM_PROMPT.format(
            conventions=conventions,
            types=_fmt(facts.types),
            statuses=_fmt(facts.statuses),
            projects=_fmt(facts.projects),
            areas=_fmt(facts.areas),
            folders=_folder_lines(facts.folders, profiles),
            rounds=max_tool_rounds,
        )

    def ingest(state: State) -> State:
        try:
            if "note" in state:
                raw, note = None, state["note"]
            else:
                raw, note = vault.read_source(state.get("note_path", ""))
        except (VaultPathError, FileNotFoundError, UnicodeDecodeError) as exc:
            return {"error": str(exc)}
        body = note.body[:MAX_NOTE_PROMPT_CHARS]
        human = (
            f"Note to file: {note.path}\nCurrent frontmatter: {note.meta or '(none)'}\n---\n{body}"
        )
        current["path"] = state["note_path"]
        hints, candidates, near = _search_hints(note)
        if hints:
            human += "\n---\n" + hints
        if state.get("feedback"):
            human += (
                "\n---\nA reviewer rejected an earlier proposal for this note:\n- "
                + "\n- ".join(state["feedback"])
                + "\nTake this into account, but decide for yourself."
            )
        return {
            "candidates": candidates,
            "neighbour_folders": near,
            "check_notes": [],
            "checked": 0,
            "critiques": [],
            "messages": [SystemMessage(system_prompt()), HumanMessage(human)],
            "meta": note.meta,
            "tool_rounds": 0,
            "attempts": 0,
            "errors": [],
            "needs_human": False,
            "reasons": [],
            "edited": False,
            **({"source_sha": sha256(raw)} if raw is not None else {}),
        }

    def _search_hints(note: Note) -> tuple[str, list[dict[str, Any]], list[str]]:
        if index is None or not (neighbours or links):
            return "", [], []
        hits = index.search(f"{note.title}\n{note.body}", k=CANDIDATES, exclude=[note.path])
        parts: list[str] = []
        if neighbours and hits:
            lines = [f"- {h.path}  [type: {h.type or 'none'}]" for h in hits[:NEIGHBOURS]]
            parts.append("Most similar filed notes:\n" + "\n".join(lines))
        candidates: list[dict[str, Any]] = []
        if links:
            candidates = link_candidates(note, hits)
            if candidates:
                listed = "\n".join(f"{i}. {c['path']}" for i, c in enumerate(candidates, 1))
                parts.append(
                    "Candidate related notes, found by search. They will all be linked unless "
                    "you list a path in `unrelated` (copy it exactly). Only list a note there "
                    "if its topic is clearly unrelated. In `related` you may give a short "
                    "reason for the ones you keep:\n" + listed
                )
        near = [h.folder for h in hits[:NEIGHBOURS]] if neighbours else []
        return "\n\n".join(parts), candidates, near

    def investigate(state: State) -> State:
        ai = investigator.invoke(state["messages"])
        return {"messages": [ai], "tool_rounds": state["tool_rounds"] + 1}

    def route_investigate(state: State) -> str:
        last = state["messages"][-1]
        wants_tools = isinstance(last, AIMessage) and bool(last.tool_calls)
        return "tools" if wants_tools and state["tool_rounds"] <= max_tool_rounds else "decide"

    def run_tools(state: State) -> State:
        out: list[ToolMessage] = []
        for call in state["messages"][-1].tool_calls:
            tool = tool_map.get(call["name"])
            result = tool.invoke(call["args"]) if tool else f"error: unknown tool {call['name']}"
            out.append(ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"]))
        return {"messages": out}

    def decide(state: State) -> State:
        ask = "Now give your filing proposal for the note."
        if state["errors"]:
            ask += "\nYour previous proposal was rejected:\n- " + "\n- ".join(state["errors"])
            ask += "\nFix every problem."
        elif state.get("check_notes") and state.get("draft") is not None:
            prev = state["draft"]
            ask += (
                f"\nYour previous proposal was folder `{prev.dest_folder}`, type `{prev.type}`. "
                "A check against the vault found:\n- "
                + "\n- ".join(state["check_notes"])
                + "\nReconsider. Keep your answer if you still think it is right."
            )
        # Drop a dangling tool-call AIMessage so providers don't see unanswered calls.
        history = list(state["messages"])
        if isinstance(history[-1], AIMessage) and history[-1].tool_calls:
            history[-1] = AIMessage(content=history[-1].content or "(looked around)")
        try:
            draft = decider.invoke([*history, HumanMessage(ask)])
            errors: list[str] = [] if isinstance(draft, ProposalDraft) else ["no structured output"]
            draft = draft if isinstance(draft, ProposalDraft) else None
            if draft is not None:
                draft = _links_from_candidates(draft, state.get("candidates") or [])
        except Exception as exc:  # malformed JSON / schema mismatch from the model
            draft, errors = None, [f"output could not be parsed: {type(exc).__name__}: {exc}"]
        return {
            "draft": draft,
            "errors": errors,
            "attempts": state["attempts"] + 1,
            "check_notes": [],
        }

    def validate(state: State) -> State:
        draft = state.get("draft")
        if draft is None:
            return {}  # errors already set by decide
        reasons = []
        keep = state.get("keep_folder")
        if keep and not state.get("edited") and draft.dest_folder.strip("/") != keep:
            # Made in place: where the person put it wins; the agent's folder is a suggestion.
            reasons.append(f"suggested move to {draft.dest_folder.strip('/')} (edit to move it)")
            draft = draft.model_copy(update={"dest_folder": keep})
        draft = normalize_draft(draft, state.get("meta"))  # folder decides project/area
        draft = _keep_candidates(draft, state.get("candidates") or [])
        errors = validate_draft(draft, facts, vault, state.get("meta"))
        warned = state.get("folder_warned", False)
        if not errors and not state.get("edited") and not warned:
            # The model may suggest a new folder (D23), but one that breaks the structure is sent
            # back once: an existing folder is usually right. If it insists, the human decides.
            dest = folder_check(draft.dest_folder, vault)
            if dest.warnings:  # a new folder, or a note straight into Projects/ or Areas/
                errors = [
                    f"folder {draft.dest_folder.strip('/')!r} does not exist, and "
                    + "; ".join(dest.warnings)
                    + ". Use an existing folder unless none fits; "
                    "if none does, propose it again and it is offered as a new folder"
                ]
                warned = True
        if not errors and draft.confidence < LOW_CONFIDENCE:
            reasons.append(f"low confidence ({draft.confidence:.2f})")
        return {"draft": draft, "errors": errors, "reasons": reasons, "folder_warned": warned}

    def route_validate(state: State) -> str:
        if not state["errors"]:
            return "check"
        if state.get("edited"):
            return "approve"  # a human's edit failed validation: back to the human, not the model
        allowed = max_attempts + state.get("checked", 0)  # a reconsider doesn't use up a retry
        return "decide" if state["attempts"] < allowed else "give_up"

    def check(state: State) -> State:
        """Fact-based checks. One reconsider with the facts; still flagged -> needs-human.
        A human's edit is final and is not checked."""
        if not checks or state.get("edited"):
            return {}
        draft = state["draft"]
        profiles = folder_profiles(types_index, hidden=vault.held_out_paths)
        problems, alt = rule_problems(draft, profiles, state.get("neighbour_folders") or [])
        entry = {
            "accept": not problems,
            "problems": problems,
            "alternative": alt,
            "folder": draft.dest_folder,
            "type": draft.type,
        }
        trace = {"critiques": [*(state.get("critiques") or []), entry]}
        if not problems:
            return trace
        if not state.get("checked"):
            return {**trace, "check_notes": problems, "checked": 1, "first_draft": draft}
        return {**trace, "reasons": [*state["reasons"], *(f"check: {p}" for p in problems)]}

    def route_check(state: State) -> str:
        return "decide" if state.get("check_notes") else "render"

    def give_up(state: State) -> State:
        return {
            "needs_human": True,
            "reasons": ["invalid proposal after retries", *state["errors"]],
        }

    def render(state: State) -> State:
        return {"needs_human": bool(state["reasons"])}

    def route_ingest(state: State) -> str:
        return END if state.get("error") else "investigate"

    def approve(state: State) -> State:
        draft = state.get("draft")
        meta = state.get("meta") or {}
        changes = planned_changes(meta, draft.model_dump()) if draft and not state["errors"] else {}
        dest = folder_check(draft.dest_folder, vault) if draft and not state["errors"] else None
        related = draft.related if draft and not state.get("errors") else []
        targets = link_targets(vault, [r.path for r in related])
        answer = interrupt(
            {
                "note_path": state["note_path"],
                "draft": draft.model_dump() if draft else None,
                "changes": changes,
                "current": {k: meta.get(k) for k in changes},
                "existing_tags": as_tags(meta.get("tags")),
                "links": [
                    {"path": r.path, "reason": r.reason, "link": target}
                    for r, target in zip(related, targets, strict=True)
                ],
                "errors": state["errors"],
                "reasons": state["reasons"],
                "new_folders": dest.new if dest else [],  # created on approve, after a confirm
                "folder_warnings": dest.warnings if dest else [],
            }
        )
        action = answer.get("action")
        if action != "edit":
            return {"decision": action}
        base = draft.model_dump() if draft else {}
        human = {
            "rationale": "edited by hand",
            "confidence": 1.0,
        }  # the model's reasons no longer apply
        try:
            new = ProposalDraft(**{**base, **human, **answer.get("edits", {})})
        except ValidationError:
            return {
                "decision": "edit_invalid",
                "errors": ["an edit needs at least dest_folder and type"],
            }
        return {"decision": "edit", "draft": new, "edited": True, "errors": [], "reasons": []}

    def route_approve(state: State) -> str:
        # Every pass through `approve` sets `decision` afresh, so an old answer never carries over.
        decision = state.get("decision")
        if decision == "edit":
            return "validate"
        if decision == "edit_invalid":
            return "approve"
        if decision == "approve":
            return "apply" if state.get("draft") and not state["errors"] else "approve"
        return END

    def apply(state: State) -> State:
        """The only node that writes, after approval. Re-checks everything against the vault now."""
        draft = state["draft"]
        errors = validate_draft(draft, VaultFacts.from_vault(vault), vault, state.get("meta"))
        if errors:
            return {"apply_error": "; ".join(errors)}
        changes = planned_changes(state.get("meta") or {}, draft.model_dump())
        try:
            entry = apply_change(
                vault,
                state["note_path"],
                draft.dest_folder,
                changes,
                expected_sha=state["source_sha"],
                batch=state.get("batch", "adhoc"),
                links=link_targets(vault, [r.path for r in draft.related]),
            )
        except ApplyError as exc:
            return {"apply_error": str(exc)}
        return {"applied": entry}

    g = StateGraph(State)
    g.add_node("ingest", ingest)
    g.add_node("investigate", investigate)
    g.add_node("tools", run_tools)
    g.add_node("decide", decide)
    g.add_node("validate", validate)
    g.add_node("give_up", give_up)
    g.add_node("render", render)
    g.add_node("check", check)
    g.add_conditional_edges("check", route_check, ["decide", "render"])
    g.add_edge(START, "ingest")
    g.add_conditional_edges("ingest", route_ingest, ["investigate", END])
    g.add_conditional_edges("investigate", route_investigate, ["tools", "decide"])
    g.add_edge("tools", "investigate")
    g.add_edge("decide", "validate")
    if not approval:
        g.add_conditional_edges("validate", route_validate, ["check", "decide", "give_up"])
        g.add_edge("give_up", END)
        g.add_edge("render", END)
        return g.compile(checkpointer=checkpointer)
    g.add_node("approve", approve)
    g.add_node("apply", apply)
    g.add_conditional_edges("validate", route_validate, ["check", "decide", "give_up", "approve"])
    g.add_edge("give_up", "approve")
    g.add_edge("render", "approve")
    g.add_conditional_edges("approve", route_approve, ["validate", "apply", "approve", END])
    g.add_edge("apply", END)
    return g.compile(checkpointer=checkpointer)


def link_candidates(note: Note, hits: list[Any]) -> list[dict[str, Any]]:
    """The top search hits the note doesn't already link to: the links search proposes."""
    have = linked_targets(note.body)
    out = [
        {"path": h.path, "title": h.title}
        for h in hits
        if Path(h.path).stem.lower() not in have and h.path.lower() not in have
    ]
    return out[:MAX_LINKS]


def _candidate_lookup(candidates: list[dict[str, Any]]):
    """Resolve a path, path without .md, title or file name the model wrote to a candidate."""
    lookup: dict[str, str] = {}
    for c in candidates:
        for key in (c["path"], c["path"].removesuffix(".md"), c["title"], Path(c["path"]).stem):
            lookup.setdefault(key.strip().lower(), c["path"])

    def resolve(text: str) -> str | None:
        raw = text.strip().strip("[]").lower()
        return lookup.get(raw) or lookup.get(raw.removesuffix(".md"))

    return resolve


def _links_from_candidates(draft: ProposalDraft, candidates: list[dict[str, Any]]) -> ProposalDraft:
    """Search proposes, the model vetoes: every candidate becomes a link unless listed in
    `unrelated`. `related` only supplies reasons. Hand review 2026-11-24: search was 95% precise,
    while letting the model pick kept only 41% of the useful links (it often picked none)."""
    resolve = _candidate_lookup(candidates)
    vetoed = {p for p in map(resolve, draft.unrelated) if p}
    reasons: dict[str, str] = {}
    for link in draft.related:
        path = resolve(link.path)
        if path and link.reason:
            reasons.setdefault(path, link.reason)
    related = [
        RelatedLink(path=c["path"], reason=reasons.get(c["path"], f"similar (search rank {i})"))
        for i, c in enumerate(candidates, 1)
        if c["path"] not in vetoed
    ]
    return draft.model_copy(update={"related": related})


def _keep_candidates(draft: ProposalDraft, candidates: list[dict[str, Any]]) -> ProposalDraft:
    """Keep only links to offered candidates (matched by path, path without .md, or title)."""
    resolve = _candidate_lookup(candidates)
    kept: dict[str, RelatedLink] = {}
    for link in draft.related:
        path = resolve(link.path)
        if path and path not in kept:
            kept[path] = RelatedLink(path=path, reason=link.reason)
    related = list(kept.values())[:MAX_LINKS]
    return draft if related == draft.related else draft.model_copy(update={"related": related})


def run_note(graph, note_path: str, note: Note | None = None, callbacks: list | None = None):
    state: State = {"note_path": note_path}
    if note is not None:
        state["note"] = note
    config: dict[str, Any] = {"recursion_limit": 40}
    if callbacks:
        config["callbacks"] = callbacks
    return graph.invoke(state, config)


def format_result(vault: Vault, result: State) -> str:
    """Dry-run view of one result: the move, the property changes, and why."""
    path = result["note_path"]
    if result.get("error"):
        return f"{path}\n  ! could not read: {result['error']}"
    draft = result.get("draft")
    flag = "  [NEEDS HUMAN: " + "; ".join(result["reasons"]) + "]" if result["needs_human"] else ""
    if draft is None or result["errors"]:
        shown = f"\n  last attempt: {draft.model_dump_json()}" if draft else ""
        return f"{path}{flag}{shown}"
    meta = result.get("meta") or {}
    lines = [f"{path}{flag}", *diff_lines(path, meta, draft)]
    lines.append(f"  confidence {draft.confidence:.2f}: {draft.rationale}")
    return "\n".join(lines)


def diff_lines(path: str, meta: dict[str, Any], draft: ProposalDraft) -> list[str]:
    """The move and the frontmatter changes, exactly as `apply` would write them."""
    name = path.rsplit("/", 1)[-1]
    lines = [f"  move  -> {draft.dest_folder.strip('/')}/{name}"]
    for key, new in planned_changes(meta, draft.model_dump()).items():
        old = meta.get(key)
        shown_new = "(removed)" if new is None else new
        lines.append(f"  {key}: {old if old is not None else '(none)'} -> {shown_new}")
    for r in draft.related:
        lines.append(f"  link  + [[{Path(r.path).stem}]]  {r.reason}".rstrip())
    return lines
