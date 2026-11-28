"""v2 (experimental): a code supervisor over three specialists.

    ingest -> classifier -> critic --accept--> linker -> render
                 ^             |
                 +-- revise ---+   (at most `max_bounces`; still objecting -> needs-human)

The classifier is the v1 graph (links off) run as a subgraph. The critic and linker are one
structured-output call each. Nothing here writes: v2 is propose/eval only: it did not beat v1.
"""

from pathlib import Path
from typing import Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from vault_librarian.checks import rule_problems
from vault_librarian.graph import (
    CANDIDATES,
    MAX_NOTE_PROMPT_CHARS,
    NEIGHBOURS,
    _links_from_candidates,
    build_graph,
    link_candidates,
)
from vault_librarian.schemas import (
    ProposalDraft,
    RelatedLink,
    VaultFacts,
    folder_profiles,
    note_types,
)
from vault_librarian.vault import Note, Vault, VaultPathError

CRITIC_NOTE_CHARS = 2500
EXCERPT_CHARS = 300


class CriticVerdict(BaseModel):
    """A second opinion on one filing proposal."""

    best_alternative: str = Field(
        description="The most plausible OTHER folder for this note, from the folders listed, "
        "and in a few words why. Always fill this in, even if you accept the proposal."
    )
    problems: list[str] = Field(
        default_factory=list,
        description="Concrete problems with the proposal (wrong folder, wrong type, wrong "
        "project), each one line saying what should change. Empty if there are none.",
    )
    accept: bool = Field(
        description="True if the proposal should stand. False only if a problem is listed."
    )


class LinkVerdict(BaseModel):
    """Which proposed related links to drop."""

    unrelated: list[str] = Field(
        default_factory=list,
        description="Paths of candidates whose topic is clearly unrelated to the note. "
        "Leave empty to keep them all.",
    )
    reasons: list[RelatedLink] = Field(
        default_factory=list, description="Optional: a few words on why a kept candidate fits."
    )


CRITIC_PROMPT = """\
You review where a note is being filed in an Obsidian vault. Another assistant proposed a
folder and properties. Check the proposal against the vault's rules and the evidence below.
First name the best alternative folder, then list concrete problems, then decide.
Most proposals are right; object only when the evidence points elsewhere.

{conventions}

Allowed `type` values: {types}"""

LINKER_PROMPT = """\
You check related-note links in an Obsidian vault. A search proposed the candidates below as
related to the note. They will all be linked unless you list a path in `unrelated`. List a
candidate there only if its topic is clearly unrelated to the note."""


class State2(TypedDict, total=False):
    note_path: str
    note: Note  # optional override (eval)
    error: str
    meta: dict[str, Any]
    draft: ProposalDraft | None
    errors: list[str]
    needs_human: bool
    reasons: list[str]
    feedback: list[str]  # the critic's problems, passed to the classifier on a bounce
    first_draft: ProposalDraft | None  # the classifier's first answer, before any bounce
    bounces: int
    critiques: list[dict[str, Any]]  # one per critic call: the trace of where agents disagree
    candidates: list[dict[str, Any]]


def build_graph_v2(
    model: BaseChatModel,
    vault: Vault,
    *,
    index: Any = None,
    critic_model: BaseChatModel | None = None,
    critic: str = "llm",
    max_bounces: int = 1,
    neighbours: bool = True,
    links: bool = True,
    max_tool_rounds: int = 3,
):
    classifier = build_graph(
        model,
        vault,
        index=index,
        neighbours=neighbours,
        links=False,
        checks=False,  # in v2 the critic node is the check
        max_tool_rounds=max_tool_rounds,
    )
    if critic not in ("llm", "rules"):
        raise ValueError(f"unknown critic: {critic!r}")
    critic_llm = (critic_model or model).with_structured_output(CriticVerdict)
    linker_llm = model.with_structured_output(LinkVerdict)
    facts = VaultFacts.from_vault(vault)
    types_index = note_types(vault)
    conventions = vault.conventions()

    def load(state: State2) -> Note:
        return state.get("note") or vault.read_note(state["note_path"])

    def ingest(state: State2) -> State2:
        try:
            load(state)
        except (VaultPathError, FileNotFoundError, UnicodeDecodeError) as exc:
            return {"error": str(exc)}
        return {"bounces": 0, "critiques": [], "feedback": [], "needs_human": False}

    def classify(state: State2) -> State2:
        sub: dict[str, Any] = {"note_path": state["note_path"], "feedback": state["feedback"]}
        if "note" in state:
            sub["note"] = state["note"]
        out = classifier.invoke(sub, {"recursion_limit": 40})
        update: State2 = {
            "draft": out.get("draft"),
            "errors": out.get("errors", []),
            "needs_human": out.get("needs_human", False),
            "reasons": list(out.get("reasons", [])),
            "meta": out.get("meta") or {},
        }
        if out.get("error"):
            update["error"] = out["error"]
        if "first_draft" not in state:
            update["first_draft"] = out.get("draft") if not out.get("errors") else None
        return update

    def route_classify(state: State2) -> str:
        if state.get("error"):
            return END
        if state["errors"] or state.get("draft") is None:
            return "render"  # an invalid proposal goes to the human, not the critic
        return "critic"

    def _evidence(note: Note, draft: ProposalDraft) -> str:
        profiles = folder_profiles(types_index, hidden=vault.held_out_paths)
        dest = draft.dest_folder.strip("/")
        counts = profiles.get(dest)
        lines = [
            f"Proposed folder `{dest}` holds: "
            + (
                ", ".join(f"{k} {n}" for k, n in counts.most_common(3))
                if counts
                else "no notes yet"
            )
        ]
        parent = (
            "/".join(dest.split("/")[:2])
            if dest.split("/")[0] in {"Projects", "Areas"}
            else dest.split("/")[0]
        )
        siblings = [f for f in facts.folders if f == parent or f.startswith(parent + "/")]
        hits = (
            index.search(f"{note.title}\n{note.body}", k=NEIGHBOURS, exclude=[note.path])
            if index is not None and neighbours
            else []
        )
        near = sorted({h.folder for h in hits} - set(siblings))
        folders = []
        for f in [*siblings, *near][:40]:
            c = profiles.get(f)
            folders.append(
                f"- {f}"
                + (f"  [{', '.join(f'{k} {n}' for k, n in c.most_common(3))}]" if c else "")
            )
        lines.append(
            "Folders to consider (with the `type` values their notes use):\n" + "\n".join(folders)
        )
        if hits:
            lines.append(
                "Most similar filed notes:\n"
                + "\n".join(
                    f"- {h.folder}  ({Path(h.path).stem})  [type: {h.type or 'none'}]" for h in hits
                )
            )
        return "\n\n".join(lines)

    def review(state: State2) -> State2:
        if critic == "rules":
            return rule_review(state)
        return llm_review(state)

    def rule_review(state: State2) -> State2:
        note, draft = load(state), state["draft"]
        profiles = folder_profiles(types_index, hidden=vault.held_out_paths)
        hits = (
            index.search(f"{note.title}\n{note.body}", k=NEIGHBOURS, exclude=[note.path])
            if index is not None
            else []
        )
        problems, alternative = rule_problems(draft, profiles, [h.folder for h in hits])
        return verdict(state, draft, problems, alternative, objects=bool(problems))

    def llm_review(state: State2) -> State2:
        note, draft = load(state), state["draft"]
        human = (
            f"Note: {note.title}\n---\n{note.body[:CRITIC_NOTE_CHARS]}\n---\n"
            f"Proposal: folder `{draft.dest_folder}`, type `{draft.type}`, "
            f"project `{draft.project}`, area `{draft.area}`\n"
            f"Proposer's reason: {draft.rationale}\n---\n{_evidence(note, draft)}"
        )
        system = CRITIC_PROMPT.format(conventions=conventions, types=", ".join(sorted(facts.types)))
        try:
            v = critic_llm.invoke([SystemMessage(system), HumanMessage(human)])
        except Exception as exc:  # a broken critic must not block filing: note it and move on
            entry = {
                "error": f"{type(exc).__name__}: {exc}",
                "folder": draft.dest_folder,
                "type": draft.type,
            }
            return {"critiques": [*state["critiques"], entry]}
        problems = [p for p in (v.problems or []) if p.strip()]
        return verdict(
            state, draft, problems, v.best_alternative, objects=not v.accept and bool(problems)
        )

    def verdict(
        state: State2, draft: ProposalDraft, problems: list[str], alternative: str, *, objects: bool
    ) -> State2:
        entry = {
            "accept": not objects,
            "problems": problems,
            "alternative": alternative,
            "folder": draft.dest_folder,
            "type": draft.type,
        }
        update: State2 = {"critiques": [*state["critiques"], entry]}
        if not objects:
            return update
        if state["bounces"] < max_bounces:
            return {**update, "feedback": problems, "bounces": state["bounces"] + 1}
        return {
            **update,
            "needs_human": True,
            "reasons": [*state["reasons"], "critic still objects: " + "; ".join(problems)],
        }

    def route_critic(state: State2) -> str:
        last = state["critiques"][-1]
        bounced = not last.get("accept", True) and not state.get("needs_human")
        return "classify" if bounced else "linker"

    def linker(state: State2) -> State2:
        if index is None or not links:
            return {"candidates": []}
        note, draft = load(state), state["draft"]
        hits = index.search(f"{note.title}\n{note.body}", k=CANDIDATES, exclude=[note.path])
        candidates = link_candidates(note, hits)
        if not candidates:
            return {"candidates": [], "draft": draft.model_copy(update={"related": []})}
        listed = []
        for i, c in enumerate(candidates, 1):
            try:
                excerpt = " ".join(vault.read_note(c["path"]).body.split())[:EXCERPT_CHARS]
            except (VaultPathError, FileNotFoundError, UnicodeDecodeError):
                excerpt = ""
            listed.append(f"{i}. {c['path']}\n   {excerpt}")
        human = (
            f"Note: {note.title}\n---\n{note.body[: MAX_NOTE_PROMPT_CHARS // 3]}\n---\n"
            "Candidates (path, then the start of the note):\n" + "\n".join(listed)
        )
        try:
            v = linker_llm.invoke([SystemMessage(LINKER_PROMPT), HumanMessage(human)])
            verdict = draft.model_copy(update={"related": v.reasons, "unrelated": v.unrelated})
        except Exception:  # search alone is 95% precise: keep its proposal
            verdict = draft.model_copy(update={"related": [], "unrelated": []})
        return {"candidates": candidates, "draft": _links_from_candidates(verdict, candidates)}

    def render(state: State2) -> State2:
        return {"needs_human": state.get("needs_human", False) or bool(state.get("reasons"))}

    g = StateGraph(State2)
    g.add_node("ingest", ingest)
    g.add_node("classify", classify)
    g.add_node("critic", review)
    g.add_node("linker", linker)
    g.add_node("render", render)
    g.add_edge(START, "ingest")
    g.add_conditional_edges(
        "ingest", lambda s: END if s.get("error") else "classify", ["classify", END]
    )
    g.add_conditional_edges("classify", route_classify, ["critic", "render", END])
    g.add_conditional_edges("critic", route_critic, ["classify", "linker"])
    g.add_edge("linker", "render")
    g.add_edge("render", END)
    return g.compile()
