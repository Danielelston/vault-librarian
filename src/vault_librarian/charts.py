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


def hbars(rows: list[tuple[str, float]], width: int, style: str = "cyan", suffix=None) -> Text:
    """One labelled bar per row, scaled to the largest. `suffix(row)` adds text after the bar."""
    if not rows:
        return Text("no data yet", style="dim")
    top = max(row[1] for row in rows)
    label_w = max(len(row[0]) for row in rows)
    out = Text()
    for i, row in enumerate(rows):
        k, v = row[0], row[1]
        out.append(f"{k:<{label_w}} ", "dim").append_text(bar(v, top, width, style))
        out.append(suffix(row) if suffix else f" {v:g}")
        if i < len(rows) - 1:
            out.append("\n")
    return out


def stacked(weeks: list[tuple[str, int, int, int]], width: int) -> Text:
    """Per week: approved as proposed / edited / rejected, with the share taken as proposed."""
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
    out.append("█", AS_PROPOSED).append(" as proposed  ", "dim").append("█", EDITED)
    out.append(" edited  ", "dim").append("█", REJECTED).append(" rejected", "dim")
    return out


def columns(rows: list[tuple[str, str, int, bool]], height: int = 7, lo: int = 50) -> Text:
    """Vertical bars of a percentage from `lo` to 100. Rows: (label, sublabel, value, highlight)."""
    if not rows:
        return Text("no eval runs found", style="dim")
    hi, col = 100, 9
    out = Text()
    for level in range(height, 0, -1):
        y = lo + (hi - lo) * level / height
        tick = level in (height, (height + 1) // 2)
        out.append(f"{y:>4.0f}% ┤" if tick else "      │", "dim")
        for _, _, v, hl in rows:
            fill = (v - lo) / (hi - lo) * height - (level - 1)
            ch = "█" if fill >= 1 else (BLOCKS[int(fill * 8)] if fill > 0 else " ")
            out.append(f"{ch * 5:^{col}}", "magenta" if hl else "cyan")
        out.append("\n")
    out.append("      └" + "─" * (col * len(rows)) + "\n", "dim")
    out.append("       " + "".join(f"{v:^{col}}" for *_, v, _ in rows) + "\n")
    out.append("       " + "".join(f"{k[: col - 1]:^{col}}" for k, *_ in rows) + "\n", "dim")
    out.append("       " + "".join(f"{s:^{col}}" for _, s, *_ in rows), "dim")
    return out


def meter(label: str, done: int, total: int, width: int = 28, style: str = "green") -> Text:
    n = round(done / total * width) if total else 0
    t = Text(f"{label} ", style="dim")
    return t.append("█" * n, style).append("░" * (width - n), "dim").append(f" {done}/{total}")
