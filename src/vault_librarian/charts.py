"""Small terminal charts as Rich text: horizontal bars, stacked bars and columns.

Pure functions of plain data, so they are easy to test and to reuse on later pages.
"""

from rich.text import Text

BLOCKS = " ▁▂▃▄▅▆▇█"
AS_PROPOSED, EDITED, REJECTED = "green", "yellow", "red"


def bar(value: float, top: float, width: int, style: str) -> Text:
    if top <= 0 or value <= 0:
        return Text("")
    full = min(value / top, 1.0) * width
    return Text("█" * int(full) + ("▌" if full - int(full) >= 0.5 else ""), style)


def hbars(
    rows: list[tuple[str, float]],
    width: int,
    style: str = "cyan",
    suffix=None,
    fit: int | None = None,
    limit: int | None = None,
) -> Text:
    """One labelled bar per row, scaled to the largest. `suffix(row)` adds text after the bar.
    With `fit`, `width` is ignored and the bars fill a line of `fit` characters. `limit` keeps the
    first rows only."""
    if not rows:
        return Text("no data yet", style="dim")
    rows = rows[:limit] if limit else rows
    top = max(row[1] for row in rows)
    label_w = max(len(row[0]) for row in rows)
    if fit is not None:
        tail = max(len(suffix(r) if suffix else f" {r[1]:g}") for r in rows)
        width = max(3, fit - label_w - 1 - tail - 1)
    out = Text()
    for i, row in enumerate(rows):
        k, v = row[0], row[1]
        out.append(f"{k:<{label_w}} ", "dim").append_text(bar(v, top, width, style))
        out.append(suffix(row) if suffix else f" {v:g}")
        if i < len(rows) - 1:
            out.append("\n")
    return out


def stacked(weeks: list[tuple[str, int, int, int]], width: int, fit: int | None = None) -> Text:
    """Per week: approved as proposed / edited / rejected, with the share taken as proposed.
    With `fit`, the bars fill a line of `fit` characters."""
    if fit is not None:
        width = max(5, fit - 4 - 1 - 12)  # "W48 " + bars + " 100%  n=99"
    total = [a + e + r for _, a, e, r in weeks]
    if not any(total):
        return Text("no decisions logged yet", style="dim")
    top = max(total)
    out = Text()
    for (label, a, e, r), n in zip(weeks, total, strict=True):
        out.append(f"{label} ", "dim")
        used = 0
        for count, style in ((a, AS_PROPOSED), (e, EDITED), (r, REJECTED)):
            w = round(count / top * width)
            out.append("█" * w, style)
            used += w
        out.append(" " * (width - used + 1))
        if n:
            out.append(f"{a / n:>4.0%}", "bold").append(f"  n={n}")
        out.append("\n")
    short = fit is not None and fit < 36
    out.append("█", AS_PROPOSED).append(" as is " if short else " as proposed  ", "dim")
    out.append("█", EDITED).append(" edited " if short else " edited  ", "dim")
    out.append("█", REJECTED).append(" rejected", "dim")
    return out


def columns(
    rows: list[tuple[str, str, int, bool]], height: int = 8, lo: int = 50, fit: int | None = None
) -> Text:
    """Vertical bars of a percentage from `lo` to 100. Rows: (label, sublabel, value, highlight).
    With `fit`, columns share a line of `fit` characters; the oldest rows are dropped if they would
    be narrower than 6."""
    if not rows:
        return Text("no eval runs found", style="dim")
    hi, col = 100, 9
    if fit is not None:
        room = max(6, fit - 7)
        rows = rows[-max(1, room // 6) :]
        col = max(6, min(10, room // len(rows)))
    out = Text()
    for level in range(height, 0, -1):
        y = lo + (hi - lo) * level / height
        tick = level in (height, (height + 1) // 2)
        out.append(f"{y:>4.0f}% ┤" if tick else "      │", "dim")
        for _, _, v, hl in rows:
            fill = (v - lo) / (hi - lo) * height - (level - 1)
            ch = "█" if fill >= 1 else (BLOCKS[int(fill * 8)] if fill > 0 else " ")
            out.append(f"{ch * (col - 3):^{col}}", "magenta" if hl else "cyan")
        out.append("\n")
    out.append("      └" + "─" * (col * len(rows)) + "\n", "dim")
    out.append("       " + "".join(f"{v:^{col}}" for *_, v, _ in rows) + "\n")
    out.append("       " + "".join(f"{k[: col - 1]:^{col}}" for k, *_ in rows) + "\n", "dim")
    out.append("       " + "".join(f"{s:^{col}}" for _, s, *_ in rows), "dim")
    if any(hl for *_, hl in rows):
        out.append("\n       ").append("█", "magenta").append(" cloud backend, parked", "dim")
    return out


def meter(label: str, done: int, total: int, width: int = 28, style: str = "green") -> Text:
    n = round(done / total * width) if total else 0
    t = Text(f"{label} ", style="dim")
    return t.append("█" * n, style).append("░" * (width - n), "dim").append(f" {done}/{total}")


def cropped(text: Text, width: int | None = None) -> Text:
    """Never wrap a chart: a wrapped line breaks its columns. Crop each line to `width` instead
    (Textual wraps long lines even when a Text says no_wrap)."""
    if width is not None:
        lines = text.split("\n", allow_blank=True)
        for line in lines:
            line.truncate(width, overflow="crop")
        text = Text("\n").join(lines)
    text.no_wrap = True
    text.overflow = "crop"
    return text
