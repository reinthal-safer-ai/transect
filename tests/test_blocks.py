"""Typed section blocks: field validation and frame-shape validation."""

import re
from typing import Any, cast

import pandas as pd
import pytest
from inspect_viz.plot import HtmlPage

from transect import Layer
from transect.report import (
    Cards,
    Component,
    EventMarks,
    Markdown,
    Matrix,
    SpanLanes,
    Strip,
    Table,
    Timeline,
    TurnBand,
    TurnChart,
)
from transect.report.blocks import validate_section
from transect.report.custom import SectionContext, card_href, layer_section

PER_TURN = pd.DataFrame(
    {
        "transcript_id": ["tr1"] * 3,
        "turn": [0, 1, 2],
        "risk": [0.1, 0.7, 0.4],
        "why": ["reads docs", "downloads binary", "sandboxes it"],
    }
)
SPANS = pd.DataFrame({"start_turn": [1], "end_turn": [3], "n_calls": [23]})


def test_a_full_section_validates_against_its_frames():
    """The happy path: blocks read the layer's own frame by default, a
    built-in frame by name, or their own explicit DataFrame."""
    section = [
        Markdown("Judge-scored risk per turn. *Prototype.*"),
        TurnChart(y="risk", kind="bar"),
        TurnBand(label="why"),
        Table(columns=["turn", "risk", "why"]),
        SpanLanes(start="start_turn", end="end_turn", label="n_calls", frame=SPANS),
        Component(lambda ctx: None),
    ]
    layer = Layer(name="tool_risk", frame=PER_TURN, section=section)
    validate_section(layer, PER_TURN)  # raises on any offence


def test_turn_blocks_skip_off_axis_rows():
    """A per-turn layer frame may carry sub-agent rows whose turn is NA
    (off the orchestrator axis); the turn blocks draw the orchestrator
    rows and skip those instead of failing at render."""
    frame = PER_TURN.copy()
    frame["turn"] = pd.array([0, None, 2], dtype="Int64")
    layer = Layer(
        name="tool_risk",
        frame=frame,
        section=[TurnChart(y="risk"), TurnBand(label="why"), EventMarks(label="why")],
    )
    html = layer_section(
        HtmlPage(), layer, frame, SectionContext("tr1", frame, n_turns=3)
    )
    assert "custom-layer-badge" in html


@pytest.mark.parametrize(
    ("block", "match"),
    [
        (lambda: TurnChart(y="risk", kind="pie"), "kind"),
        (lambda: TurnChart(y="nope"), "nope"),
        (lambda: TurnChart(y="why"), "numeric"),
        (lambda: TurnBand(label="risk"), "string"),
        (lambda: EventMarks(label="flush"), "turn"),  # frame below has no turn
        (lambda: Table(columns=["turn", "nope"]), "nope"),
        (lambda: Markdown(cast(Any, 42)), "text"),
        (lambda: Component(cast(Any, "not callable")), "callable"),
        (lambda: SpanLanes(start="start_turn", end="gone", label="n_calls"), "gone"),
    ],
    ids=[
        "chart-kind-unknown",
        "chart-column-absent",
        "chart-y-not-numeric",
        "band-label-not-string",
        "marks-need-a-turn-column",
        "table-column-absent",
        "markdown-not-text",
        "component-not-callable",
        "spanlanes-column-absent",
    ],
)
def test_each_malformed_block_is_rejected_naming_the_offence(block, match):
    """Errors name the layer, the block, and the offending field."""
    frame = SPANS if match in ("turn", "gone") else PER_TURN
    layer = Layer(name="tool_risk", frame=frame, section=[block()])
    with pytest.raises(ValueError, match=match) as err:
        validate_section(layer, frame)
    assert "tool_risk" in str(err.value)


def test_frame_reading_blocks_refuse_a_layer_without_a_frame():
    """A frame-reading block on a frameless layer must carry its own
    (precomputed) DataFrame - there is nothing to default to."""
    layer = Layer(name="ctxless", section=[TurnChart(y="risk")])
    with pytest.raises(ValueError, match="no frame"):
        validate_section(layer, None)


def test_sections_validate_on_the_run(layered_run):
    """The shared $0 run mounts a layer with a section: validation ran
    at the entry point and the blocks survived to the results."""
    results, _ = layered_run
    (layer,) = [x for x in results.extra_layers if x.name == "turn_chars"]
    assert [type(block) for block in layer.section] == [
        Markdown,
        TurnChart,
        TurnBand,
        Markdown,
        Table,
    ]


EVIDENCE = pd.DataFrame(
    {
        "transcript_id": ["tr1", "tr1"],
        "id": ["m1", "m2"],
        "headline": ["reads the grader", "<b>splits the work</b>"],
        "kind": ["integrity", "teamwork"],
        "stage": ["considered", None],
        "quote": ["it only checks the name", None],
        "uuid": ["ev-1", None],
        "turn": pd.array([4, None], dtype="Int64"),
    }
)


def _section_html(block, frame, link=None) -> str:
    layer = Layer(name="evidence", frame=frame, section=[block])
    validate_section(layer, frame)
    ctx = SectionContext("tr1", frame, n_turns=9, link=link)
    return str(layer_section(HtmlPage(), layer, frame, ctx))


def test_cards_render_one_filterable_card_per_row_and_escape_its_text():
    """Each row is an anchored card; its filter values, quote, turn and
    viewer link are there only when the row has them."""
    html = _section_html(
        Cards(
            title="headline",
            quote="quote",
            chips=["stage"],
            filters=["kind"],
            start={"kind": "integrity"},
            event="uuid",
            key="id",
        ),
        EVIDENCE,
        link=lambda uuid: f"http://viewer/?event={uuid}",
    )
    assert html.count('class="event evidence-card"') == 2
    assert 'id="evidence-tr1-0-m1" data-f0="integrity"' in html
    assert '<option value="integrity" selected>integrity (1)</option>' in html
    assert html.count("evidence-quote") == 1 and "turn 4" in html
    assert html.count("http://viewer/?event=ev-1") == html.count("http://viewer") == 1
    assert "<b>splits" not in html and "&lt;b&gt;splits" in html


def test_cards_show_each_passage_under_its_title():
    """Passages are in sight on the open card, escaped; one with no text shows
    its title alone, and a row with no passages shows none."""
    frame = EVIDENCE.assign(
        passages=[
            [
                {"title": "turn 3", "text": "if a < b, stop"},
                {"title": "turn 4: nothing recorded", "text": None},
            ],
            None,
        ]
    )
    html = _section_html(Cards(title="headline", passages="passages"), frame)
    assert html.count('class="evidence-passage"') == 2
    assert '<p class="prompt-verbatim">if a &lt; b, stop</p>' in html
    assert html.count('class="prompt-verbatim"') == 1
    assert "<b>turn 4: nothing recorded</b>" in html


def test_cards_say_so_when_there_is_nothing_to_show():
    """A scan that found nothing has a frame with no columns: the block
    states it rather than failing on the missing ones."""
    html = _section_html(Cards(title="headline", empty="No moments."), pd.DataFrame())
    assert "No moments." in html


@pytest.mark.parametrize(
    "block",
    [Matrix(row="a", column="b", value="n"), Table(columns=["a", "b"])],
    ids=["matrix", "table"],
)
def test_pair_tables_and_tables_say_so_when_a_scan_reported_no_rows(block):
    """A run with nothing to pair, such as a single agent's, has a frame
    with no columns: it validates and the section says there are no rows."""
    assert "No rows for this transcript" in _section_html(block, pd.DataFrame())


def test_matrix_leaves_an_absent_pair_blank_and_shows_a_recorded_zero():
    """No row for a pair is no data, which must not read as zero."""
    pairs = pd.DataFrame(
        {"writer": ["a", "b"], "reader": ["b", "a"], "notes": [3, 0], "files": [1, 2]}
    )
    html = _section_html(
        Matrix(row="writer", column="reader", value="notes", tips=["files"]), pairs
    )
    assert 'title="a → b · files: 1">3</td>' in html
    assert 'title="b → a · files: 2">0</td>' in html
    assert html.count("<td></td>") == 2  # the diagonal


def test_cards_start_must_name_a_filter():
    """A preset for a filter the block does not have is refused."""
    layer = Layer(
        name="evidence",
        frame=EVIDENCE,
        section=[Cards(title="headline", start={"stage": "done"})],
    )
    with pytest.raises(ValueError, match="stage"):
        validate_section(layer, EVIDENCE)


def test_a_timeline_mark_opens_the_card_with_its_key():
    """Each placed row is a mark in its lane linking to its card; a row off
    the axis is counted, not dropped silently."""
    frame = EVIDENCE.assign(at=[4.5, None])
    layer = Layer(
        name="evidence",
        frame=frame,
        section=[
            Timeline(lane="kind", at="at", label="headline", key="id"),
            Cards(title="headline", key="id"),
        ],
    )
    validate_section(layer, frame)
    ctx = SectionContext("tr1", frame, n_turns=9)
    html = str(layer_section(HtmlPage(), layer, frame, ctx))
    assert html.count("<circle") == 1
    href = card_href(layer, "tr1", "m1")
    assert href == "#evidence-tr1-1-m1"
    assert f'href="{href}"' in html and f'id="{href[1:]}"' in html
    assert "1 not placed on the turn axis" in html


def test_a_strip_draws_every_row_and_merges_only_the_plain_neighbours():
    """A linked cell stays its own, a gap in the turns ends a merged cell, and
    the legend counts rows, not cells."""
    turns = pd.DataFrame(
        {
            "agent": ["agent-10", *["agent-2"] * 6],
            "n": [1, 1, 2, 3, 4, 5, 8],
            "label": ["none", "none", "none", "done", "done", "none", "none"],
            "href": [None, None, None, "#c-1", "#c-2", None, None],
            "tip": [f"tip {i}" for i in range(7)],
        }
    )
    block = Strip(
        lane="agent", at="n", label="label", colors={"none": "#eee"}, tip="tip",
        href="href",
    )  # fmt: skip
    html = _section_html(block, turns)
    titles = re.findall(r"<rect.*?<title>(.*?)</title>", html)
    assert sorted(titles) == [
        "agent-10, 1: tip 0",
        "agent-2, 1 to 2: none",
        "agent-2, 3: tip 3",
        "agent-2, 4: tip 4",
        "agent-2, 5: tip 5",
        "agent-2, 8: tip 6",
    ]
    assert html.index(">agent-2<") < html.index(">agent-10<")
    assert html.count('<a href="#c-') == 2
    assert "none (5)" in html and "done (2)" in html


def test_a_card_and_a_strip_can_share_their_colours():
    """A label keeps the colour it is given in both blocks, and a label with
    none gets one of its own."""
    turns = pd.DataFrame({"agent": ["a", "a"], "n": [1, 2], "label": ["done", "new"]})
    colors = {"done": "#b3202c"}
    for block in (
        Strip(lane="agent", at="n", label="label", colors=colors),
        Cards(title="label", color="label", colors=colors),
    ):
        html = _section_html(block, turns)
        assert html.count("#b3202c") >= 1
        assert re.search(r"#(?!b3202c)[0-9A-Fa-f]{6}", html)


def test_a_strip_draws_a_row_with_no_label_as_such():
    """A turn nobody labelled is shown and counted, not dropped or coloured
    like a plain one."""
    turns = pd.DataFrame(
        {"agent": ["a"] * 3, "n": [1, 2, 3], "label": ["none", None, float("nan")]}
    )
    html = _section_html(Strip(lane="agent", at="n", label="label"), turns)
    assert "a, 2 to 3: no label" in html
    assert "none (1)" in html and "no label (2)" in html


def test_a_linked_cell_of_a_long_strip_can_be_seen_and_hit():
    """Over many turns a cell is under a pixel wide: a linked one is widened,
    and the label latest in ``colors`` is drawn last, on top."""
    n = 2000
    turns = pd.DataFrame({"agent": "a", "n": range(n), "label": "none", "href": None})
    turns.loc[1000, ["label", "href"]] = ["done", "#c-1"]
    turns.loc[1001, ["label", "href"]] = ["weighed", "#c-2"]
    colors = {"none": "#eee", "weighed": "#cc0", "done": "#b00"}
    html = _section_html(
        Strip(lane="agent", at="n", label="label", colors=colors, href="href"), turns
    )
    linked = re.findall(
        r'<a href="(#c-\d)"><rect x="([\d.]+)".*?width="([\d.]+)"', html
    )
    assert [href for href, *_ in linked] == ["#c-2", "#c-1"]
    assert all(float(width) >= 3 for *_, width in linked)


def test_a_strip_links_only_within_the_page_and_needs_whole_numbers():
    """A link out of the page is dropped, and a fractional place is refused."""
    turns = pd.DataFrame(
        {"agent": ["a"], "n": [1], "label": ["x"], "href": ["https://example.com"]}
    )
    block = Strip(lane="agent", at="n", label="label", href="href")
    assert "example.com" not in _section_html(block, turns)
    half = turns.assign(n=[1.5])
    layer = Layer(name="evidence", frame=half, section=[block])
    with pytest.raises(ValueError, match="must be integers"):
        validate_section(layer, half)
