# vault-librarian

A local-first [LangGraph](https://langchain-ai.github.io/langgraph/) agent that files and links notes in an
Obsidian vault. For each new note it proposes a folder, frontmatter properties, tags and related links. You
approve, edit or reject each proposal in a terminal UI, and every change it applies is logged and can be
undone.

It runs on [Ollama](https://ollama.com). It needs no API keys, has no metered spend, and your notes never
leave the machine.

![The home screen: Inbox, History, Index and Audit cards, with charts of how often proposals are taken as is, where notes went, eval results and proposal times](https://raw.githubusercontent.com/Danielelston/vault-librarian/main/docs/media/home.png)

<sub>Screenshots are from [`examples/vault/`](https://github.com/Danielelston/vault-librarian/tree/main/examples/vault), an invented PARA vault, with a scripted model
standing in for Ollama (`scripts/media.py`). No real vault is shown.</sub>

## What it does

- **Files new notes.** Notes in `Inbox/`, and notes written straight into a folder, get a proposed home
  and frontmatter (`type`, `status`, `tags`, `project`/`area`), checked against facts from your vault.
- **Links related notes.** A local embedding index finds similar notes and offers them as a `## Related`
  list. You keep the ones you want.
- **Follows your rules.** It reads your vault's own conventions doc at runtime, and `survey` drafts one
  from your folders, types and tags.
- **Asks first, and undoes anything.** Nothing is written until you approve. Every change goes to an undo
  log first, and the History page undoes a change, a batch or any set you choose.
- **Shows how it is doing.** A home screen shows what needs attention, how often you accept its
  proposals, where you corrected it, eval accuracy per model and whether each model fits your GPU.
- **Cleans up older notes.** Audit checks the notes that were in the vault before the librarian
  against the same rules, and fixes their frontmatter with your approval and undo.
- **Keeps private things private.** Private folders are never read, indexed or shown even to the local
  model.
- **Measures itself.** `eval` scores it on notes you have already filed, so you can compare models and
  settings on your own vault.

## Why local

This project exists to organise and maintain vaults that hold information that must never go to a public or
hosted model. The author's vault, for example, holds resumes full of personal details (name, address, phone,
employment history) and business plans and documents. Cloud assistants could file notes like these well, but
filing them means sending every note to someone else's servers.

The librarian keeps all of it on your machine:

- The chat model and the embedding model both run in Ollama, on your hardware. The default setup makes no
  network calls beyond your Ollama server (`localhost` unless you point `LIBRARIAN_OLLAMA_URL` elsewhere).
- Folders listed in `LIBRARIAN_PRIVATE_FOLDERS` are never read, indexed or shown to even the local model.
  Use this for anything that shouldn't be touched at all, such as a folder shared with other people.
- The two cloud backends in the code are off by default and not used by the terminal UI (see
  [Experimental](#experimental)). Both sit behind a privacy gate that lists everything before sending and
  always keeps private folders out.

If your notes are sensitive, keep `LIBRARIAN_PROVIDER` at its default (`ollama`) and check with
`librarian config`.

<sub>If you don't mind your vault's contents going to OpenAI, there is experimental support for a ChatGPT
subscription through `langchain-openai` (`--provider chatgpt`). It filed more accurately in testing, but it
uses a sign-in route OpenAI's terms do not allow, so it is parked. Read
[ChatGPT backend](#chatgpt-backend-parked-do-not-use) before you use it.</sub>

## How it works

1. **Read the rules.** The agent reads your vault's own conventions doc at runtime, so your rules live in
   your vault, not in this code.
2. **Look around.** It lists the existing folders and the `type` values each folder uses. It is shown the 5
   most similar filed notes (local embeddings), and it can open a few notes with its tools.
3. **Propose.** It drafts a destination and properties. Code checks the draft against facts from the vault:
   the `type` is allowed, the project matches the folder, and the folder is a real place for a note. A
   failed check is sent back to the model once. If it still fails, the note is marked as needing a human.
   The model may suggest a folder that does not exist yet (see [New folders](#new-folders)).
4. **Ask you.** The terminal UI (or `librarian triage` at a prompt) shows the move and the frontmatter
   diff. Nothing is written until you approve.
5. **Apply and log.** One write step moves the note, edits only the frontmatter keys it changes, and can
   append a `## Related` link list. Each change goes to an undo log first.

## Requirements

- Python 3.13 and [uv](https://docs.astral.sh/uv/)
- Ollama, with a chat model and `nomic-embed-text`
- A GPU is strongly recommended. See [Hardware and models](#hardware-and-models).

## Quick start

**1. Install.** Clone the repo and install the command. `uv tool install -e .` puts `librarian` and its
short alias `vlib` on your PATH, and `-e` keeps them tracking this checkout, so a `git pull` updates them.

```bash
git clone https://github.com/Danielelston/vault-librarian.git
cd vault-librarian
uv tool install -e .
```

**2. Pull the models.** One chat model and one embedding model. `qwen3:8b` fits a 12 GB GPU; `vlib doctor`
in step 4 says whether a bigger one would fit yours.

```bash
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

**3. Try it on the example vault (optional).** [`examples/vault/`](https://github.com/Danielelston/vault-librarian/tree/main/examples/vault) is an invented vault with
notes waiting in its Inbox. Work on a copy; nothing you do there touches your own notes.

```bash
cp -r examples/vault /tmp/example-vault
LIBRARIAN_VAULT_ROOT=/tmp/example-vault LIBRARIAN_PRIVATE_FOLDERS=Private vlib
```

**4. Point it at your vault.** Settings go in `~/.config/vault-librarian/.env`, so they apply wherever you
run it. Start with a **copy** of your vault until you trust it. List any folder that must never be read in
`LIBRARIAN_PRIVATE_FOLDERS`. Then check the setup:

```bash
mkdir -p ~/.config/vault-librarian
cp .env.example ~/.config/vault-librarian/.env   # then set LIBRARIAN_VAULT_ROOT (and private folders)
vlib doctor      # vault, conventions doc, private folders, GPU, Ollama and models: fix anything marked FAIL
```

**5. Write your conventions doc.** The agent files by the rules in your vault's
`Resources/Vault/Vault conventions.md`: what each folder holds and which `type` values you use. If you
don't have one, draft it from your vault, edit the draft, and save it there (see
[Other layouts](#other-layouts) for what to put in it):

```bash
vlib survey > draft.md   # reads your folders, types and tags; writes nothing to the vault
```

**6. See proposals, then file.** `propose` is a dry run. The terminal UI asks before every change, and
every change can be undone.

```bash
vlib propose     # what it would do with each Inbox note; nothing is written
vlib             # the terminal UI: the home screen, then 1 for the Inbox
vlib undo        # reverse the last change (the UI's History page does the same)
```

`vlib triage` does the same as the Inbox page at a line prompt, for scripts. Working on the code instead?
`uv sync` and `uv run librarian ...` run it from the checkout without installing it.

All commands:

| Command | Writes? | What it does |
|---|---|---|
| `version` | no | Print the version |
| `config` | no | Show effective settings |
| `doctor` | no | Check vault, conventions doc, private folders, hardware, Ollama models |
| `survey` | no | Print a draft conventions doc built from your folders, types and tags |
| `list-inbox` | no | List notes waiting in `Inbox/` |
| `propose [PATHS]` | no | Dry-run proposals for the Inbox or the given notes |
| *(no command)* | **yes, with approval** | The terminal UI: a home screen with what needs attention, and its pages |
| `inbox [PATHS]` | **yes, with approval** | The terminal UI on its Inbox page. `--batch ID` resumes a batch (`tui` is the old name) |
| `triage [PATHS]` | **yes, with approval** | Propose, ask, apply at a line prompt. `--batch ID` resumes a paused batch |
| `undo` | yes | Reverse the last change (`--last N`, `--batch ID`). The UI's History page does the same |
| `compact` | state only | Preview old completed threads. Use `--days 90` to set the age and `--apply` to remove intermediate checkpoints |
| `history` | no | Applied and undone changes (the UI's History page shows them by batch) |
| `index` | state only | Build or update the related-notes embedding index |
| `eval` | no | Score the agent on notes you have already filed |
| `login-chatgpt` | no | Sign in for the parked ChatGPT backend. Do not use; see [Experimental](#experimental) |

## Configuration

Settings are read from `LIBRARIAN_*` environment variables, then `./.env`, then
`~/.config/vault-librarian/.env`. The first one found wins. Keep personal values, like your vault path and
private folders, in the user file so they apply wherever you run the tool. `.env.example` lists them all.

| Variable | Default | Meaning |
|---|---|---|
| `LIBRARIAN_VAULT_ROOT` | *(required)* | Path to the vault. Use a copy while you try it out. |
| `LIBRARIAN_PRIVATE_FOLDERS` | *(none)* | Comma-separated folder names or vault-relative subtrees that are never read, indexed or sent anywhere. |
| `LIBRARIAN_INTAKE` | `strict` | Notes made outside the Inbox: `strict` reviews every one; `hydrated` lets one through when its frontmatter and folder already pass the checks |
| `LIBRARIAN_EXCLUDES` | `.obsidian,.trash,Attachments,.librarian` | Additional folders the agent ignores. Mandatory defaults and private folders are always added. |
| `LIBRARIAN_PROVIDER` | `ollama` | Keep `ollama` for sensitive vaults: nothing leaves the machine. |
| `LIBRARIAN_OLLAMA_MODEL` | `qwen3:8b` | Chat model. Pull it first with `ollama pull <name>`. |
| `LIBRARIAN_OLLAMA_NUM_CTX` | `16384` | Context window. Lower it if `ollama ps` shows CPU offload. |
| `LIBRARIAN_OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model for related notes |
| `LIBRARIAN_OLLAMA_URL` | `http://localhost:11434` | Ollama server, e.g. a GPU box on your network |
| `LIBRARIAN_OLLAMA_NUM_PREDICT` | `2048` | Output token cap per call (stops runaway generations) |
| `LIBRARIAN_OLLAMA_TIMEOUT_S` | `300` | Per-request timeout |
| `LIBRARIAN_ANTHROPIC_MODEL` | `claude-sonnet-5-5` | Model for the set-aside Anthropic backend. See [Experimental](#experimental). |
| `LIBRARIAN_CHATGPT_MODEL` | `gpt-6.2-sol` | Model for the parked ChatGPT backend. Do not use; see [Experimental](#experimental). |

`librarian eval --model NAME --num-ctx N` overrides the model for one eval run, so you can compare models
before you switch.

## Your vault

### Built for PARA

The librarian was built and tested on a [PARA](https://fortelabs.com/blog/para/) vault (Projects, Areas,
Resources, Archive) with an Inbox. The fixture vault in `tests/fixtures/vault/` has the same shape. The
reference vault looks like this (project names made up):

```text
Archive/                     finished projects, retired notes
Areas/                       ongoing responsibilities, one folder each
  Career/
  Homelab/
Attachments/                 images and files (excluded)
Inbox/                       new, unfiled notes: what the librarian files
Projects/                    one folder per project, with subfolders such as Design/ or Ops/
  garden-planner/
  home-budget/
Resources/                   reference material by topic
  Jev research/
  Vault/                     the conventions doc the librarian reads
```

### What the code assumes

Most of what the agent knows comes from your vault at runtime: the folder list, the `type` values in use,
and similar notes. A few things are fixed in code:

| Assumption | If your vault differs |
|---|---|
| New notes arrive in `Inbox/` | Create an `Inbox/` folder, or point your capture tool at one |
| The conventions doc is at `Resources/Vault/Vault conventions.md` | Create it there, even if you don't otherwise use `Resources/` |
| `Projects/<name>/` and `Areas/<name>/` set the `project` and `area` properties | Outside these folders, notes simply get no `project`/`area` |
| Notes use a `type` property, plus optionally `status` and `tags` | `survey` lists the values you already use. Notes without `type` get no type hint. |

### Other layouts

A non-PARA vault (Johnny.Decimal, Zettelkasten, a flat folder per topic, a custom system) should work. The
agent learns folders from the vault, but the project/area checks will not help you, and **results are not
measured or guaranteed** for layouts other than the reference one. The more consistent your folders and
`type` values are, the better it files. Before trusting it on your notes:

1. Run `librarian survey > draft.md`. It prints your folder tree with note counts, the `type`, `status` and
   tag values in use, and anything it could not parse. It writes nothing.
2. Edit the draft: say what each folder holds, delete values you don't want, and add any rules the folder
   names don't make obvious. Save it as `Resources/Vault/Vault conventions.md` in the vault. A second,
   optional doc, `Resources/Vault/note structure.md`, can describe the layout inside your project folders.
3. Run `librarian eval --sample 30` to see how well it places notes you have already filed.

The `type` and `status` rows of the conventions table are parsed, so keep their format:

```markdown
| `type` | what kind of note it is | short, lowercase. In use: `design`, `how-to`, `reference` |
| `status` | where it stands | for new notes prefer `draft`, `active`, `done`, `archived` |
```

## Safety

- Note files change only with your approval. `propose` and `eval` can write local state
  (indexes, samples and results); `survey` prints to standard output. Audit's fixes
  and History's undos each ask first, listing what changes.
- Only the `type`, `project`, `area`, `status` and `tags` frontmatter lines change, and only when needed.
  The note body is copied byte for byte. The one addition is an optional `## Related` link list at the
  end, which undo removes exactly. Carriage-return line endings (CRLF or mixed endings) are
  refused before mutation. Convert those files yourself if you want the librarian to edit them.
- Before writing, the apply step re-checks that the note is unchanged since the proposal and that the
  destination is free. Writers are serialized across processes. Original inodes are retained before
  publication, so concurrent saves remain recoverable. A folder is created only after you confirm it
  by name, and undo removes it again when empty. Apply and undo refuse symlinked mutation paths.
- `.obsidian/`, `.trash/`, `Attachments/`, the tool's own `.librarian/` folder and your private folders are
  never read.
- State lives in `<vault>/.librarian/`, hidden from Obsidian and from the agent: `undo.jsonl`
  (append-only), `checkpoints.sqlite`, `index.sqlite`, `ledger.sqlite` (notes it filed or checked),
  `parked.jsonl` (parked notes and when each comes back), the activity logs (`decisions.jsonl`,
  `inbox.jsonl`), `eval/` results, and retained note versions in `recovery/`. New undo entries also
  contain the original text and permission mode; older undo records remain supported.
- A bare exclusion such as `Restricted` matches a folder name anywhere. `Areas/Restricted` excludes
  that subtree relative to the vault root while leaving `Areas/Public` accessible. Use slash-separated
  relative paths without leading/trailing slashes, empty components, `.` or `..`. Matching ignores
  case and Unicode normalization, because case-insensitive filesystems (macOS by default) open
  `private/` as `Private/`; excluding `Work` therefore also excludes `work`. Custom exclusions
  always add to the mandatory defaults, for local and cloud models alike. Forbidden conventions
  documents cause an error; they are never sent to the model.
- Adding an exclusion filters current reads and search results; it does **not** securely erase old
  checkpoints, logs, SQLite pages, retained versions or backups. Those can contain previously read
  text. Protect `.librarian/` and any copies as carefully as the notes themselves.
- Apply and undo preserve ordinary permission bits, including `0600`, and keep writer state, indexes,
  checkpoints, ledgers, activity and parked logs, eval results and cloud send logs private, and refuse
  symlinks in their place.
  Notes with ACLs, extended attributes, special mode bits, or a different owner/group are refused for
  manual handling. Destination ACLs or extended attributes inherited by a new file also cause refusal.
  An SELinux label is not treated as an access attribute. Python can only list extended attributes
  on Linux, so on macOS ACLs are not checked.
  Timestamps and other filesystem metadata are not preserved.
- The writer syncs the log, note data and affected directories and retains recoverable originals.
  This assumes a local POSIX filesystem honoring `fsync`, rename and hard links on one filesystem.
  Network filesystems and sync services may provide different guarantees. Tests inject process-level
  I/O failures; actual power-loss durability has not been certified.
- For recovery after an interruption or a changed privacy rule, see the instructions below.
  Report vulnerabilities using [SECURITY.md](https://github.com/Danielelston/vault-librarian/blob/main/SECURITY.md).
- **Start on a copy of your vault.** Run `LIBRARIAN_VAULT_ROOT=/path/to/copy librarian triage` until you
  trust it.

### Recovering interrupted changes

First stop the librarian and pause editors and sync tools. Copy the vault **including `.librarian/`**
before attempting repair. Ordinary `librarian undo --last N` resumes interrupted changes when paths
and note versions remain safe. It refuses paths that now escape the vault, contain symlinks, or are
private under the current settings; the outstanding undo record remains available.

`undo.jsonl` records the source, destination, and (for new changes) a `recovery` path. Recovery-only
records identify versions captured during undo. Retained originals remain in `.librarian/recovery/`
even after success, because an editor with an open file descriptor can save to them later. Inspect
those copies for later edits and restore them manually to an allowed location if needed. Do not
remove recovery copies while an editor might still have an original file open. Recovery storage grows
with changes; back it up and prune only after you have reconciled versions and no longer need them.

Run `vlib compact` to preview how many threads finished over 90 days ago and still have
intermediate checkpoints. `vlib compact --apply` removes those steps and keeps the final checkpoint, paused
work, older records without completion markers and the entire undo log. SQLite can reuse the
space internally. The database file may stay the same size.

An incomplete final undo-log append produces a warning while earlier history stays available. Before
the next append, its exact bytes are preserved in `undo-torn-*.json`. Corruption in a complete or middle
record stops recovery with a line number. Keep the original log and repair a separate copy by comparing
it with your backup and retained versions; never delete an outstanding apply record to silence an error.
Unknown record kinds are retained and ignored by this version. A newer apply record with an unsupported
shape requires a compatible librarian version.

## Using it

### Home screen

`librarian` (or `vlib`) with no command opens the terminal UI on a **home screen**. It shows what
needs attention and never calls the model, so it opens at once (about 0.6 s on the reference vault):

- **Cards** for each page, with live counts: `1` Inbox (notes waiting, and the paused batch it will
  resume), `2` History (applied this week, the last few changes, `u` to undo the newest after asking),
  `3` Index (notes new or changed since the last update, new folders), `4` Audit (findings in notes
  from before the librarian), `p` Parked. `0` (or `h`, `esc`) returns home. `r` refreshes home and the
  History, Index and Audit pages (on the Inbox page, `r` is reject).
- **Paused batches** (`b`): resume one with `enter`, or discard it with `x` (forgets the paused
  proposals; nothing was written for them). `1` resumes the newest paused batch, or starts a new one.
- **Charts** on wider terminals (110+ columns, more at 170+): notes arriving and filed per day, how long
  notes have waited, how often proposals are taken as proposed / edited / rejected, whether the model's
  confidence predicts that, where filed notes went, eval accuracy per run, and proposal time. They read
  the librarian's own logs in `<vault>/.librarian/` and saved `eval` results.
- **On tall terminals** (50+ rows) the Inbox card lists the waiting notes (age, title, first line; `i` then
  `enter` opens one in the Inbox), an **activity** panel fills the rest of the column with what happened,
  newest first (arrived, proposed, approved, edited, rejected, undone, parked), and medium-width
  terminals stack every chart instead of hiding some. When the cards leave the activity panel too little
  room, it moves to the bottom of the chart column with the most spare height, and back when there is
  room again.
- **Corrections** (where you disagreed with the agent: proposed folder → where the note went, or
  rejected, most frequent first) and a **models** panel: what Ollama has loaded now, and each installed
  chat model with its size, whether it fits your GPU (an estimate from its size plus the context) and its
  best eval score. Lists show more rows on taller terminals.
- **Health** along the bottom: the model, conventions doc, private folders and free GPU memory, plus any
  other `doctor` check that is failing.

While home is shown, the Inbox page opens its index and checkpoints in the background, so `1` is quick.
Nothing is proposed until you open it.

Press **?** for keyboard shortcuts. Home refreshes the active queue when you return or press
**r**, including new arrivals and unparked notes. A session opened with explicit paths keeps its
original selection. Submit or unmark decisions before switching batches.

### Inbox page

The Inbox page (`1`, or `librarian inbox` to go straight there) is where notes are filed. Notes are listed
on the left, each marked with its state. The note on screen shows the proposed change above the note's own
text.

![The Inbox page: notes on the left, and the proposed move, properties and related links above the note](https://raw.githubusercontent.com/Danielelston/vault-librarian/main/docs/media/inbox.png)

Approving a note, submitting, then undoing it from History:

![Animation: mark a note approved, submit with ctrl+s, see it applied, then undo it from the History page](https://raw.githubusercontent.com/Danielelston/vault-librarian/main/docs/media/file-and-undo.gif)

- **Large queues** show 100 notes at a time. Use **←** and **→** to switch pages. Marks and the
  open count cover the whole queue. The Inbox has no discovery limit.
- **Answers are marked first, then submitted.** `a` approve, `r` reject, `s` skip, `p` park and (for a
  note made in place) `k` keep as is mark the note and move to the next one. Nothing is sent until you
  press **`ctrl+s`**, which submits every marked note. Until then you can change your mind: the same key again unmarks, and another key replaces the mark.
  Approve is greyed out while the proposal has errors. A marked note's icon shows your choice (`✓`, `✗`,
  `–`, `⏸`, `=`), and the bottom of the list counts what is marked, what is done (applied, rejected,
  skipped, parked, kept) and what is still open.
- **Rerun** (`ctrl+r`) forgets the note's proposal in this batch and asks the model again, re-reading
  the note (useful after you change it). It works on any note not yet applied.
- **Edit** (`e`) opens a form instead of the one-line edit. It is sent straight away, because an edit
  writes nothing: the agent re-checks it and shows the new proposal, which you then mark. The folder field
  completes as you type, and a list under it shows the folders at the level you have typed (`↓` to pick
  from it). You may type any folder, including a new one: what a new folder would break shows under the
  field as a warning (see [New folders](#new-folders)). Type is a list of your vault's
  types, and related links are checkboxes. Existing tags are shown and always kept.
- **The next note is proposed while you read this one**, so you usually don't wait for the model.
  Proposing never writes; only an approve does. One note at a time is proposed ahead.
- **Quit** (`q`, from any page) asks for a second `q` if notes are marked but not submitted. It waits
  for a step already running and all submitted decisions, then pauses the batch and prints
  the `librarian inbox --batch ID` that resumes it (or open the UI and press `1`). `triage --batch ID` resumes the same batch at the prompt.

It runs local models only. The Inbox page never writes: it sends your answers to the same approval graph
as `triage`, so the safety rules above hold unchanged.

If startup fails, **Ctrl+R** retries setup. After a model interruption, check History before
retrying the selected proposal with **Ctrl+R** or `librarian triage --batch ID --retry`.
The retry starts a new proposal and requires approval again.

### History page

The History page (`2`) groups changes by batch, newest first. If you exclude a folder later,
changes involving that folder are hidden. The original recovery records stay in the undo log.
Undone changes stay listed, struck through. The panel on the right shows the highlighted change: where
the note came from and went, the frontmatter it changed (before → after) and the Related links it added.

![The History page: applied changes grouped by batch, one struck through as undone, and the highlighted change's frontmatter and links on the right](https://raw.githubusercontent.com/Danielelston/vault-librarian/main/docs/media/history.png)

- **`u`** undoes the newest change, **`enter`** the highlighted change, or the whole batch when a batch
  row is highlighted.
- **`space`** marks a change (on a batch row, all of the batch); **`ctrl+s`** undoes everything marked,
  across batches.
- Every undo first asks, listing each note and where it goes back to. It runs the same undo as
  `librarian undo`: the frontmatter is restored and the appended links removed, body edits made since
  are kept, and a note whose frontmatter or links were edited since is left alone and reported. Undo
  waits while the Inbox page is applying a change.

### Index page

The Index page (`3`) shows how current the related-notes index is: notes current out of all filed
notes, the embedding model, and when it was last updated. Below that it lists what is behind: notes new
since the last update, notes changed since they were embedded, notes gone from the vault, and folders
that appeared (or went) since the last update.

![The Index page: the index is up to date, with the vault's folders and note counts on the right](https://raw.githubusercontent.com/Danielelston/vault-librarian/main/docs/media/index.png)

- **`u`** updates the index with a progress bar, embedding only what changed. It is the same update as
  `librarian index`. **`c`** cancels after the note being embedded; what was embedded is kept, and the
  next update carries on. If embedding fails, the alert identifies the note. Press **`u`** to
  retry. **`R`** rebuilds from scratch after asking.
- **The folder tree** on the right is the folder list the agent is shown, with a note count for each
  folder (subfolders included). The panel under it shows the folder's `type` hint (the mix of types the
  agent sees for it), or the types below it when it holds none itself. **`/`** filters the tree.
- The page writes only the index in `.librarian/`; notes are never changed.

The Inbox page's top bar warns when the index is behind, since related-note suggestions would then miss
notes. An Inbox session updates the index as it starts, so this mostly catches notes changed since.

### Audit page

The Audit page (`4`) checks the notes that were already in the vault when the librarian first ran:
the backlog it never filed or reviewed. Each is checked against your conventions doc, with the same
rules a proposal must pass, and no model call:

![The Audit page: older notes with missing properties, and the fix the facts decide](https://raw.githubusercontent.com/Danielelston/vault-librarian/main/docs/media/audit.png)

- a `type` that is missing or not in the conventions (`Design` → `design` when the match is clear);
- tags that are not kebab-case (`Home Lab` → `home-lab`);
- `project` / `area` that disagree with the folder (a note under `Projects/alpha/` needs
  `project: alpha` and no `area`), or name a project or area that does not exist.

`status` is left alone: the conventions name the values for new notes, and older notes may keep theirs.
Tags are also compared across the whole vault, so one tag spelled two ways (`home-lab`, `homelab`) shows
up once, with a fix that renames the less used spelling everywhere.

- `✎` marks a fix the facts decide; **`enter`** applies it (on a note row, every such fix for the note).
  **`space`** marks fixes and **`ctrl+s`** applies everything marked as one batch.
  The top bar counts processed notes. Navigation and quit resume when the batch finishes.
- `?` marks a finding only you can decide, such as which `type` a note should have: **`e`** sets the
  type and tags by hand.
- **`k`** keeps a note as it is: it is recorded as audited and no longer flagged. Nothing in the note
  changes.
- Every fix first asks, listing each note and the frontmatter lines that change. Only those lines are
  written; the body and the location never change. Fixes go to the undo log first, one batch per
  confirm, and History (`2`) undoes them. A note changed since it was checked is refused.

Audit's progress lives in the ledger: a fixed or kept note becomes `audited`, and undoing a fix puts it
back in the backlog. A note with a finding still left (a type to choose) stays in the backlog.

### New folders

The librarian follows your vault's folders, but you own them. The model may suggest a folder that does
not exist yet, and you may type any folder in the edit form. Where a new folder departs from the
structure your vault already has, it says how, and lets you decide:

![The edit form with a new folder typed in: it says the folder is created on submit and warns that it is new under Resources](https://raw.githubusercontent.com/Danielelston/vault-librarian/main/docs/media/edit.png)

- a new top-level folder, or several new levels at once;
- a new project or area;
- a subfolder name no other project or area uses at that depth (a project gaining the `Ops/` other
  projects have is fine and gets no warning);
- a note straight into `Projects/` or `Areas/` instead of a project or area inside them.

A suggestion like that is sent back to the model once, since an existing folder is usually right; if it
proposes the folder again, it reaches you as a suggestion with its warnings, not as an error. Approving a
note that needs new folders asks once more, naming each folder (the UI before `ctrl+s` sends, `triage`
at the prompt). The folders are created with the note, and undo removes them when they are empty again.

What is never allowed: a folder outside the vault, in `Inbox/`, in an excluded or private folder, a
hidden (dot) folder, or a file name.

### Notes made in place, and parking

**Made in place.** Not every note starts in `Inbox/`: you, or another tool, may write one straight into
a project or area folder. The librarian keeps a ledger in `.librarian/ledger.sqlite` of every note it
filed or checked (path, size, modified time, body hash; notes are never marked), and compares the vault
with it in a few tens of milliseconds. A note it has never seen shows on home as *made in place* and joins
the Inbox page, marked with its folder. Its proposal **keeps it where you put it**; if the agent would put
it elsewhere, that shows as a suggestion, and an edit moves it. Approving writes the frontmatter in place.
**Keep as is** (`k`) accepts the note as you wrote it: nothing is written to it, and the ledger records it
as reviewed, so it does not come back.
Notes moved or edited by hand keep their status. The first run records every note already in the vault
as a baseline, so only notes made from then on count.

`LIBRARIAN_INTAKE` sets the point of truth: `strict` (the default) reviews every note made in place;
`hydrated` lets a note through without review, recorded as checked, when its own `type`, `status`, tags,
`project`/`area` and folder already pass the same checks a proposal must pass.

**Parking.** A note that can't be placed yet: mark it with `p` in the Inbox and submit. It stays in
`Inbox/` untouched and is left out of batches (and of `triage`) until you edit it or 14 days pass. Home's
**Parked** card (`p`) lists them; `enter` unparks one. A note that fits no project or area at all belongs
in a catch-all folder your conventions doc names (for example `Resources/Misc`); the agent can propose
it like any folder.

### Triage at a prompt

`librarian triage` does the same filing at a line prompt, for scripts or when you don't want the UI. It
proposes a home for each Inbox note, shows the move and the frontmatter change, and asks: **a**pprove,
**r**eject, **e**dit, **s**kip or **q**uit. Quitting pauses the batch. `librarian triage --batch ID`
resumes it without asking the model again (the Inbox page resumes the same batches), and
`librarian undo --batch ID` restores a whole batch.

**Edit** shows the proposal as one line, `folder | type | tags | links | project`, for you to change. An
empty part keeps the proposal. Tags are comma-separated, and existing tags are always kept. Links are the
numbers of the suggested links to keep, or `-` for none. Project is a project slug, or `-` to remove the
`project` property. Under `Projects/` and `Areas/` the folder decides the project, so this part matters
only elsewhere. For example, `Resources/Vault | todo | | - | -` files a note in `Resources/Vault` as a
`todo`, with no links and no project.

## Related notes

`librarian index` embeds every filed note, chunked by heading, with `nomic-embed-text`. Later runs re-embed
only notes that changed, and `triage`, `propose` and `eval` update the index first. `Inbox/` and excluded
folders are never indexed.

The index is used two ways:

- **As a filing hint:** the agent sees the 5 most similar filed notes and their folders.
- **As link proposals:** the top 5 matches, minus notes already linked, are offered as related links. The
  model may only veto a match, and you trim the list at the approval prompt. Search proposes rather than
  the model because, on hand review, the model's own picks were precise but found only 41% of good links.
  Search with a model veto found 96% at 95% precision.

## Hardware and models

All results below are from one reference machine:

| | |
|---|---|
| GPU | NVIDIA RTX 4070 Ti, **12 GB VRAM** (~9.7 GB free with a desktop running) |
| CPU | AMD Ryzen 7 9800X3D, 8 cores / 16 threads |
| RAM | 60 GB (not a constraint) |

VRAM is what limits the choice of model. `qwen3:8b` (Q4) at a 16k context loads at 7.4 GB and runs fully on
the GPU at ~80 tokens/s, about 6 s per note. At 32k it spills to the CPU and gets about a third slower.
`qwen3:14b` (~9.3 GB of weights) does not fit with a usable context. It ran 27% on the CPU at ~24 s per note,
so it was measured once for comparison and never adopted. Larger models were not tested.

`librarian doctor` reads your GPU memory (NVIDIA through `nvidia-smi`, AMD through sysfs, Apple silicon
through unified memory) and suggests a model:

| Free VRAM | Suggestion | Tested? |
|---|---|---|
| 14 GB or more | `qwen3:14b`, 16k context | partly: the eval ran on a CPU-offloaded 14B |
| 8–14 GB | `qwen3:8b`, 16k context | **yes**: the reference setup |
| 6–8 GB | `qwen3:8b`, 8k context | no |
| under 6 GB, or no GPU | `qwen3:4b`, 8k context | no: expect lower accuracy, and minutes per note on CPU only |

To switch, run `ollama pull <model>`, then set `LIBRARIAN_OLLAMA_MODEL` (and `LIBRARIAN_OLLAMA_NUM_CTX`).
Afterwards, `ollama ps` should show `100% GPU`.

## Eval

`librarian eval --sample 30 --seed 1` takes notes you have already filed, hides where they live (frontmatter
stripped, note hidden from the agent's tools), presents each as a new Inbox note, and scores the guess. It
reads only. A run reports exact-folder, top-level, project/area and `type` accuracy, plus LLM calls, tokens
and seconds per note.

Results are saved to `<vault>/.librarian/eval/` (`--out` to change it), where the home screen's eval chart
reads them. The first run for a `--seed`/`--sample` pair saves the sample to `eval/samples/` there, and later runs
reuse it, so results stay comparable as the vault grows. `--resample` draws a new one. `--no-neighbours` and
`--no-checks` turn off the similar-notes hint and the fact checks to measure what they add.

Results on the reference vault and machine, 60 notes unless noted (one sample of 60 has about ±5 points of
noise):

| Setup | Exact folder | `type` | Time/note |
|---|---|---|---|
| Baseline: always the most common folder (n=30) | 7% | | |
| `qwen3:8b`, no hints (n=30) | 70% | 55% | 6 s |
| `qwen3:14b`, no hints, 27% on CPU (n=30) | 70% | 72% | 24 s |
| `qwen3:8b` + folder type hints | 72% | 63% | 7 s |
| `qwen3:8b` + similar-notes hint (**default**) | 78% | 75% | 7 s |
| `qwen3:8b` + hint + fact checks, two samples | 80% / 80% | 76% / 84% | 6–7 s |

The model reports ~0.95 confidence whether it is right or wrong, so confidence does not gate anything. The
fact checks rarely trigger (2 flags in 119 notes), but both flags fixed a wrong answer and none broke a right
one.

## Experimental

### Multi-agent v2

`librarian eval --arch v2 [--critic-model qwen3:14b]` runs the v1 classifier, then a **critic** that can
send the proposal back once with objections, then a **linker** that vetoes related-link proposals after
reading an excerpt of each. A plain-code supervisor connects them. On 60 notes it did not beat v1: the 8B
critic never objected, and a 14B critic fixed 2 folders, broke 4 and was 5× slower. v2 is kept for eval
only, and `propose`/`triage` use v1.

### ChatGPT backend (parked, do not use)

The code includes an optional `--provider chatgpt` backend that uses a ChatGPT subscription through
`langchain-openai`'s experimental OAuth model, behind a privacy gate that lists everything it will send and
logs every tool read. It filed better (87–92% exact folder vs 78%, at about twice the latency). It is
**parked**: it signs in with the Codex CLI's client ID and calls `chatgpt.com/backend-api`, both of which
OpenAI's Sign in with ChatGPT terms rule out. A sanctioned route needs your own client ID (currently
waitlisted) and `api.openai.com/v1/responses`. The tool is local-only until then.

### Anthropic API backend (set aside)

`LIBRARIAN_PROVIDER=anthropic` uses Claude through the Anthropic API (`ANTHROPIC_API_KEY`, model set by
`LIBRARIAN_ANTHROPIC_MODEL`). It is a sanctioned route, but it is billed per token and sends notes off the
machine, so it is set aside: it goes through the same privacy gate, `doctor` checks the key only when it is
selected, and the terminal UI refuses to run with it.

## Development

```bash
uv run pytest && uv run ruff check && uv run ruff format --check && uv run basedpyright
```

Tests never touch a real vault or network. They run on `tests/fixtures/vault/` (a small PARA vault with a
`Private/` folder standing in for a private one), or on a temporary copy of it for anything that writes. A
test fixture hides your `LIBRARIAN_*` settings, and a socket guard fails any test that opens a connection.
Language models and embeddings are scripted fakes.

UI snapshot tests (`tests/test_snapshots.py`) compare what each page draws with an approved copy, on the
example vault with two weeks of scripted history. When a change to a page is intended, approve the new
drawing with `uv run pytest tests/test_snapshots.py --snapshot-update` and commit the updated snapshots.
Other tests check that the README and `.env.example` list every command and setting the code has.

GitHub Actions runs the same tests and `ruff`, plus a [TruffleHog](https://github.com/trufflesecurity/trufflehog)
secret scan and a [zizmor](https://docs.zizmor.sh) security lint of the workflows, on every pull request and
push to `main`. It also tests the built package at the oldest and newest dependency versions allowed.
Dependabot opens weekly pull requests for the pinned actions and `uv.lock`.

`examples/vault/` is an invented PARA vault (three projects, five areas, recipes, reading notes, an archive,
a `Private/` folder and a conventions doc) for trying the librarian without your own notes. The screenshots
in this README are made from it by `scripts/media.py`. It copies the vault, files the notes in
`examples/arrivals/` over two weeks of history by running the real graph with a scripted model and clock,
and drives the terminal UI headless. It needs Chromium (to render Textual's SVG screenshots) and ImageMagick
(for the animation), and no network or Ollama:

```bash
uv run python scripts/media.py shots docs/media   # regenerate every image
uv run python scripts/media.py demo /tmp/demo     # the vault with that history, to try the UI on
```

Changes are listed in [`CHANGELOG.md`](https://github.com/Danielelston/vault-librarian/blob/main/CHANGELOG.md).
How releases are versioned, published to PyPI and kept installable is in
[`RELEASING.md`](https://github.com/Danielelston/vault-librarian/blob/main/RELEASING.md).

Coding agents: the project's rules for agents (never write to a real vault, the single write path, no
personal details in the repo) are in [`AGENTS.md`](https://github.com/Danielelston/vault-librarian/blob/main/AGENTS.md). `CLAUDE.md` imports it.

## License

MIT. See [LICENSE](https://github.com/Danielelston/vault-librarian/blob/main/LICENSE).


### Offline performance check

`uv run python scripts/benchmark.py` measures a ledger and index refresh, five link lookups
and warm vector search on 1,000 and 10,000 synthetic notes in temporary directories.
It uses fixed vectors and never loads your configuration. Pass other sizes as arguments.
