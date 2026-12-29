"""Evidence cards, strips and pair tables: the custom-layer blocks that render
as plain HTML, with no chart runtime (`blocks.Cards`, `blocks.Timeline`,
`blocks.Strip`, `blocks.Matrix`).

A card is one claim about the run with what it rests on: a title, chips,
prose, a verbatim quote, the steps around it, and a link to the event in
the Scout viewer when one is running. The filter bar above a list narrows
it by column value and by text, in the page, so a reader can go from a
count to the evidence behind it.
"""

import math
import re
from typing import Any
from urllib.parse import quote

import pandas as pd
from markupsafe import Markup

import transect.report.blocks as b
from transect.report._jinja import jinja_env
from transect.report.colors import (
    _label_colors,
    cell_text_color,
    chip_tint,
    share_color,
)

_TIMELINE_WIDTH = 1200
_LANE_LABEL_WIDTH = 90
_LANE_STEP = 20
_LANE_TOP = 34
_STRIP_CELL = 14
_STRIP_LINKED = 3.0  # the least width of a cell that opens a card
_UNLABELLED = "no label"
_UNLABELLED_COLOR = "#8a94a0"

NO_ROWS = Markup('<p class="meta">No rows for this transcript.</p>')

_tpl: Any = jinja_env().get_template("cards.html.j2").module


def cards(block: b.Cards, frame: pd.DataFrame, ctx: Any, block_id: str) -> Markup:
    """One card per row, in frame order, under the block's filter bar."""
    if not len(frame):
        return Markup('<p class="meta">{}</p>').format(block.empty)
    colors = _colors(frame[block.color], block.colors) if block.color else {}
    items = [
        {
            "id": f"{block_id}-{_text(row[block.key]) if block.key else n}",
            "title": _text(row[block.title]),
            "body": _cell(row, block.body),
            "quote": _cell(row, block.quote),
            "context": _cell(row, block.context),
            "passages": _passages(row[block.passages]) if block.passages else [],
            "turn": _turn(row),
            "color": colors.get(_text(row[block.color])) if block.color else None,
            "chips": [
                {"name": name, "value": text, "style": chip_tint(i)}
                for i, name in enumerate(block.chips)
                if (text := _text(row[name]))
            ],
            "details": [
                {"name": name.replace("_", " "), "value": text}
                for name in block.details
                if (text := _text(row[name]))
            ],
            "filters": [_text(row[name]) for name in block.filters],
            "href": ctx.link(row[block.event])
            if block.event and ctx.link is not None and _text(row[block.event])
            else None,
        }
        for n, (_, row) in enumerate(frame.iterrows())
    ]
    filters = []
    for name in block.filters:
        counts = frame[name].map(_text).value_counts()
        filters.append(
            {
                "name": name.replace("_", " "),
                "start": block.start.get(name),
                "options": [
                    {"value": value, "count": int(counts[value])}
                    for value in sorted(v for v in counts.index if v)
                ],
            }
        )
    return Markup(_tpl.cards(block_id, items, filters, block.noun))


def timeline(
    block: b.Timeline, frame: pd.DataFrame, ctx: Any, cards_id: str | None
) -> Markup:
    """Marks on the turn axis, a lane per value, each opening its card."""
    if not len(frame):
        return Markup("")
    placed = frame[frame[block.at].notna()]
    lanes = sorted(set(frame[block.lane].map(_text)), key=_natural)
    colors = (
        _label_colors(sorted({t for v in frame[block.color] if (t := _text(v))}))
        if block.color
        else {}
    )
    span = max(ctx.n_turns, 1)
    width = _TIMELINE_WIDTH - _LANE_LABEL_WIDTH - 10

    def x(turn: float) -> float:
        return round(_LANE_LABEL_WIDTH + width * turn / span, 1)

    step = _tick_step(span)
    marks = [
        {
            "x": x(float(row[block.at])),
            "y": lanes.index(_text(row[block.lane])) * _LANE_STEP + _LANE_TOP,
            "color": colors.get(_text(row[block.color])) if block.color else None,
            "label": _text(row[block.label]),
            "href": card_href(cards_id, row[block.key])
            if cards_id and block.key
            else None,
        }
        for _, row in placed.iterrows()
    ]
    return Markup(
        _tpl.timeline(
            {
                "width": _TIMELINE_WIDTH,
                "height": _LANE_TOP + len(lanes) * _LANE_STEP,
                "left": _LANE_LABEL_WIDTH,
                "lanes": [
                    {"name": name, "y": n * _LANE_STEP + _LANE_TOP}
                    for n, name in enumerate(lanes)
                ],
                "ticks": [
                    {"x": x(turn), "text": turn} for turn in range(0, span + 1, step)
                ],
                "marks": marks,
                "legend": [{"name": n, "color": c} for n, c in colors.items()],
                "left_out": len(frame) - len(placed),
            }
        )
    )


def strip(block: b.Strip, frame: pd.DataFrame) -> Markup:
    """A cell for every row, in lanes, with the plain stretches merged."""
    if not len(frame):
        return NO_ROWS
    labels = frame[block.label].map(lambda v: _text(v) or _UNLABELLED)
    counts = labels.value_counts()
    colors = _colors(labels, {_UNLABELLED: _UNLABELLED_COLOR, **block.colors})
    lanes = sorted(set(frame[block.lane].map(_text)), key=_natural)
    first, last = int(frame[block.at].min()), int(frame[block.at].max())
    unit = (_TIMELINE_WIDTH - _LANE_LABEL_WIDTH - 10) / (last - first + 1)

    cells: list[dict[str, Any]] = []
    ordered = frame.sort_values(block.at, kind="stable")
    for lane, rows in ordered.groupby(ordered[block.lane].map(_text), sort=False):
        open_cell: dict[str, Any] | None = None
        for _, row in rows.iterrows():
            at, label = int(row[block.at]), _text(row[block.label]) or _UNLABELLED
            href = _text(row[block.href]) if block.href else ""
            if (
                open_cell is not None
                and not href
                and not open_cell["href"]
                and open_cell["label"] == label
                and open_cell["end"] == at - 1
            ):
                open_cell["end"] = at
                continue
            open_cell = {
                "lane": lane,
                "label": label,
                "start": at,
                "end": at,
                "href": href if href.startswith("#") else None,
                "tip": _text(row[block.tip]) if block.tip else "",
            }
            cells.append(open_cell)
    for cell in cells:
        place = f"{cell['start']}"
        if cell["end"] > cell["start"]:
            # one row's tooltip does not speak for its neighbours
            place, cell["tip"] = f"{place} to {cell['end']}", ""
        cell |= {
            "x": round(_LANE_LABEL_WIDTH + unit * (cell["start"] - first), 2),
            "y": lanes.index(cell["lane"]) * _LANE_STEP + _LANE_TOP - _STRIP_CELL / 2,
            "width": round(unit * (cell["end"] - cell["start"] + 1), 2),
            "color": colors[cell["label"]],
            "title": f"{cell['lane']}, {place}: {cell['tip'] or cell['label']}",
        }
        if cell["href"] and cell["width"] < _STRIP_LINKED:
            # over many rows a cell is a pixel or less: too thin to see or to hit
            cell["x"] = round(cell["x"] - (_STRIP_LINKED - cell["width"]) / 2, 2)
            cell["width"] = _STRIP_LINKED
    # a thin cell must not vanish under one drawn after it: the linked ones come
    # last, and among them the labels in the order the layer lists their colours
    rank = {label: n for n, label in enumerate(block.colors)}
    cells.sort(key=lambda c: (c["href"] is not None, rank.get(c["label"], -1)))
    step = _tick_step(last - first + 1)
    ticks = range(first + (-first) % step, last + 1, step)
    return Markup(
        _tpl.strip(
            {
                "title": block.title,
                "at": block.at.replace("_", " "),
                "width": _TIMELINE_WIDTH,
                "height": _LANE_TOP + len(lanes) * _LANE_STEP,
                "cell": _STRIP_CELL,
                "lanes": [
                    {"name": name, "y": n * _LANE_STEP + _LANE_TOP}
                    for n, name in enumerate(lanes)
                ],
                "ticks": [
                    {
                        "x": round(_LANE_LABEL_WIDTH + unit * (t - first + 0.5), 1),
                        "text": t,
                    }
                    for t in ticks
                ],
                "cells": cells,
                "legend": [
                    {"name": name, "color": color, "count": int(counts[name])}
                    for name, color in colors.items()
                    if name in counts.index
                ],
            }
        )
    )


def matrix(block: b.Matrix, frame: pd.DataFrame) -> Markup:
    """A row-by-column table of a number, shaded by its share of the largest.

    A pair with no row in the frame, or no value, is blank, never zero."""
    if not len(frame):
        return NO_ROWS
    names = list(dict.fromkeys([*frame[block.row], *frame[block.column]]))
    cells = {(r[block.row], r[block.column]): r for _, r in frame.iterrows()}
    values = pd.to_numeric(frame[block.value]).dropna()
    top = float(values.max()) if len(values) else 0.0

    def cell(row: Any, column: Any) -> dict[str, Any]:
        found = cells.get((row, column))
        if found is None or pd.isna(found[block.value]):
            return {"text": "", "style": None, "title": None}
        number = float(found[block.value])
        shade = share_color(number / top if top > 0 else None)
        tips = [f"{t.replace('_', ' ')}: {_text(found[t])}" for t in block.tips]
        return {
            "text": f"{number:g}",
            "style": f"background:{shade};color:{cell_text_color(shade)}",
            "title": " · ".join([f"{row} → {column}", *tips]),
        }

    return Markup(
        _tpl.matrix(
            {
                "row": block.row.replace("_", " "),
                "column": block.column.replace("_", " "),
                "value": block.value.replace("_", " "),
                "columns": names,
                "rows": [
                    {"name": row, "cells": [cell(row, column) for column in names]}
                    for row in names
                ],
            }
        )
    )


def card_href(cards_id: str, key: Any) -> str:
    """The link to one card of the `cards` list rendered under ``cards_id``."""
    return "#" + quote(f"{cards_id}-{_text(key)}")


def _colors(values: Any, given: dict[str, str]) -> dict[str, str]:
    """The given colours, and one of its own for each value they leave out."""
    extra = {t for v in values if (t := _text(v))} - set(given)
    return {**given, **_label_colors(sorted(extra))}


def _tick_step(span: int) -> int:
    """The round step that puts at most 14 ticks on an axis."""
    return next(
        (s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500) if span / s <= 14), 1000
    )


def _natural(name: str) -> list[Any]:
    """A sort key that puts agent-2 before agent-10."""
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]


def _text(value: Any) -> str:
    """A cell as text; a missing value and an empty list are empty."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return "" if value is pd.NA else str(value)


def _cell(row: pd.Series, column: str | None) -> str | None:
    return (_text(row[column]) or None) if column else None


def _passages(value: Any) -> list[dict[str, str]]:
    """A row's passages; a missing cell has none."""
    if not isinstance(value, (list, tuple)):
        return []
    return [{"title": _text(p["title"]), "text": _text(p["text"])} for p in value]


def _turn(row: pd.Series) -> int | None:
    turn = row.get("turn")
    return None if turn is None or pd.isna(turn) else int(turn)
