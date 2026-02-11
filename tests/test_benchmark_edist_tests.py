from unittest.mock import patch

import pytest
from rapidfuzz import fuzz

from benchpdf2md.bench_tests.benchmark_tsts import (
    TableTest,
    TextOrderTest,
    TextPresenceTest,
)

# Ensure vlmparse mocks are in place if needed, but we rely on installed package if present.
# We will patch the specific function used in TableTest


def test_presence_present_exact_match():
    t = TextPresenceTest(
        pdf="dummy.pdf", page=1, id="1", type="present", text="Hello World"
    )
    passed, msg, score = t.run("Hello World")
    assert passed
    assert score == 0.0


def test_presence_present_partial_match():
    # Test with slight difference to verify fuzzy score
    # "Hello World" vs "Hello Worl"
    t = TextPresenceTest(
        pdf="dummy.pdf", page=1, id="2", type="present", text="Hello World"
    )
    content = "Hello Worl"
    passed, msg, score = t.run(content)

    # Calculate expected ratio
    # TextPresenceTest uses fuzz.partial_ratio
    # partial_ratio("Hello World", "Hello Worl") might match perfectly if looking for "Hello Worl"?
    # No, query is "Hello World". "Hello Worl" is content.
    # partial_ratio looks for alignment.
    # If content is shorter, it might not find full match.

    expected_ratio = (
        fuzz.partial_ratio(t.normalise("Hello World"), t.normalise("Hello Worl"))
        / 100.0
    )

    assert score == pytest.approx(1.0 - expected_ratio)


def test_presence_absent_match_found():
    # If absent test finds a match (high similarity), it fails.
    # Score should be Similarity (ratio).
    t = TextPresenceTest(
        pdf="dummy.pdf", page=1, id="3", type="absent", text="Hello World"
    )
    # Exact match in content
    passed, msg, score = t.run("Hello World is here")
    assert not passed
    assert score == 1.0


def test_presence_absent_no_match():
    # If absent test finds NO match (low similarity), it passes.
    # Score should be Similarity (ratio) - which should be low.
    t = TextPresenceTest(
        pdf="dummy.pdf", page=1, id="4", type="absent", text="Hello World"
    )
    passed, msg, score = t.run("Goodbye Universe")
    assert passed

    expected_ratio = fuzz.partial_ratio("Hello World", "Goodbye Universe") / 100.0
    assert score == pytest.approx(expected_ratio)


def test_order_exact_match():
    t = TextOrderTest(
        pdf="dummy.pdf", page=1, id="5", type="order", before="First", after="Second"
    )
    passed, msg, score = t.run("First Second")
    assert passed
    assert score == 0.0


def test_order_fuzzy_match():
    # before="First", after="Second"
    before_text = "First"
    after_text = "Second"

    # Simulate content where "First" is "Fist" (dist 1) and "Second" is "Secomd" (dist 1)
    content = "Fist matches before Secomd"

    # Needs tolerance
    t = TextOrderTest(
        pdf="dummy.pdf",
        page=1,
        id="6",
        type="order",
        before=before_text,
        after=after_text,
        max_diffs=2,
    )

    passed, msg, score = t.run(content)
    assert passed

    # Expected calculation
    # "Fist" vs "First" (len 5, dist 1) -> NED = 1/5 = 0.2
    # "Secomd" vs "Second" (len 6, dist 1) -> NED = 1/6 = 0.1666...
    expected_score = (0.2 + (1 / 6)) / 2

    assert score == pytest.approx(expected_score)


# Mocking the conversion function that is imported inside TableTest.run
@patch("vlmparse.clients.pipe_utils.html_to_md_conversion.md_tables_to_html")
def test_table_html_exact_match(mock_md_to_html):
    # Mock to return content as is (treating it as HTML)
    mock_md_to_html.side_effect = lambda x: x

    html = """
    <table>
        <tr>
            <th>Header</th>
            <td>Target</td>
            <td>Right</td>
        </tr>
    </table>
    """

    # "Header" is left of "Target".
    t = TableTest(
        pdf="dummy.pdf",
        page=1,
        id="8",
        type="table",
        cell="Target",
        right="Right",
        left="Header",
        left_heading="Header",
    )

    passed, msg, score = t.run(html)
    assert passed
    assert score == 0.0


@patch("vlmparse.clients.pipe_utils.html_to_md_conversion.md_tables_to_html")
def test_table_html_fuzzy_match(mock_md_to_html):
    mock_md_to_html.side_effect = lambda x: x

    # cell="Target" -> content "Targett" (in table)
    # right="Right" -> content "Rigt"

    html = "<table><tr><td>Targett</td><td>Rigt</td></tr></table>"

    cell_query = "Target"
    right_query = "Right"

    t = TableTest(
        pdf="dummy.pdf",
        page=1,
        id="9",
        type="table",
        cell=cell_query,
        right=right_query,
        max_diffs=2,  # Allow fuzzy matching
    )

    passed, msg, score = t.run(html)

    sim_cell = fuzz.ratio(cell_query, "Targett") / 100.0
    sim_right = fuzz.ratio(right_query, "Rigt") / 100.0

    expected_avg_sim = (sim_cell + sim_right) / 2
    expected_score = 1.0 - expected_avg_sim

    assert score == pytest.approx(expected_score)
