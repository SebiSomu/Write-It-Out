"""F2: the How We Feel grid file and the positions it gives."""
import pytest

from app import feelings


def test_the_grid_file_fills_every_cell_once():
    assert feelings.GRID, "backend/datasets/feelings/how-we-feel-emotions.txt is missing"
    assert len(feelings.GRID) == feelings.GRID_SIZE ** 2
    assert len(set(feelings.GRID.values())) == feelings.GRID_SIZE ** 2
    assert feelings.WORDS == list(feelings.GRID)


def test_grid_positions_and_quadrants():
    assert feelings.grid_scale(1) == -1 and feelings.grid_scale(12) == 1
    assert feelings.grid_scale(6) < 0 < feelings.grid_scale(7)
    v = {w["word"]: w for w in feelings.vocabulary()["words"]}
    corners = {(1, 1): "unpleasant-low", (1, 12): "unpleasant-high", (12, 1): "pleasant-low", (12, 12): "pleasant-high",
               (6, 6): "unpleasant-low", (7, 7): "pleasant-high", (6, 7): "unpleasant-high", (7, 6): "pleasant-low"}
    by_cell = {(w["col"], w["row"]): w for w in v.values()}
    for cell, q in corners.items():
        assert by_cell[cell]["quadrant"] == q, cell
    assert sum(w["quadrant"] == "pleasant-high" for w in v.values()) == 36


def test_position_prefers_the_grid_and_normalises():
    x, y = feelings.GRID[feelings.WORDS[0]]
    assert feelings.position("  " + feelings.WORDS[0].upper() + " ") == (feelings.grid_scale(x), feelings.grid_scale(y))


@pytest.mark.parametrize("text, error", [
    ("calm, 7\n", "expected"),
    ("calm, 7, x\n", "whole numbers"),
    ("calm, 13, 1\n", "1-12"),
    ("calm, 1, 1\ncalm, 2, 2\n", "twice"),
    ("calm, 1, 1\nsad, 1, 1\n", "already taken"),
])
def test_a_bad_grid_file_names_the_line(tmp_path, text, error):
    path = tmp_path / "grid.txt"
    path.write_text("# comment\n" + text, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        feelings._read_grid(path)
