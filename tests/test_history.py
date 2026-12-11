from pandas_edit.history import CellState, DeleteCell, History, InsertCell, ReplaceTexts


class FakeNotebook:
    def __init__(self, *texts):
        self.cells = [[i + 1, t] for i, t in enumerate(texts)]

    def cell_ids(self):
        return [c[0] for c in self.cells]

    def _get(self, cid):
        return next(c for c in self.cells if c[0] == cid)

    def cell_state(self, cid):
        return CellState(self._get(cid)[1])

    def cell_text(self, cid):
        return self._get(cid)[1]

    def set_cell_text(self, cid, text):
        self._get(cid)[1] = text

    def insert_cell(self, cid, state, after):
        i = 0 if after is None else self.cell_ids().index(after) + 1
        self.cells.insert(i, [cid, state.code])

    def remove_cell(self, cid):
        self.cells.remove(self._get(cid))

    def snapshot(self):
        return repr(self.cells)

    def texts(self):
        return [c[1] for c in self.cells]


def delete(nb, h, cid):
    ids = nb.cell_ids()
    i = ids.index(cid)
    op = DeleteCell("delete cell", nb.snapshot(), cid=cid, state=nb.cell_state(cid), after_cid=ids[i - 1] if i else None)
    nb.remove_cell(cid)
    op.after = nb.snapshot()
    h.record(op)


def test_delete_undo_redo():
    nb, h = FakeNotebook("a", "b", "c"), History()
    delete(nb, h, 2)
    assert nb.texts() == ["a", "c"]
    assert h.can_undo(nb, fresh_only=True)
    h.undo(nb)
    assert nb.texts() == ["a", "b", "c"]
    assert h.can_redo(nb)
    h.redo(nb)
    assert nb.texts() == ["a", "c"]


def test_first_cell_comes_back_first():
    nb, h = FakeNotebook("a", "b"), History()
    delete(nb, h, 1)
    h.undo(nb)
    assert nb.texts() == ["a", "b"]


def test_restores_next_to_its_neighbour_even_after_other_changes():
    nb, h = FakeNotebook("a", "b", "c"), History()
    delete(nb, h, 2)
    nb.set_cell_text(3, "c edited")  # typing since: the operation is no longer fresh
    assert not h.can_undo(nb, fresh_only=True)
    assert h.can_undo(nb, fresh_only=False)
    h.undo(nb)
    assert nb.texts() == ["a", "b", "c edited"]


def test_neighbour_deleted_too_falls_back_to_the_top():
    nb, h = FakeNotebook("a", "b", "c"), History()
    delete(nb, h, 2)  # "b" followed "a"
    delete(nb, h, 1)
    h.undo_stack.pop()  # forget deleting "a": it is gone for good
    h.undo(nb)  # bring back "b": its neighbour is missing, so it goes first
    assert nb.texts() == ["b", "c"]


def test_insert_undo_keeps_typed_text_for_redo():
    nb, h = FakeNotebook("a"), History()
    before = nb.snapshot()
    nb.insert_cell(9, CellState(""), after=1)
    op = InsertCell("insert cell", before, cid=9, after_cid=1)
    op.after = nb.snapshot()
    h.record(op)
    nb.set_cell_text(9, "typed")
    h.undo(nb)
    assert nb.texts() == ["a"]
    h.redo(nb)
    assert nb.texts() == ["a", "typed"]


def test_replace_all_is_one_step_and_skips_cells_edited_since():
    nb, h = FakeNotebook("x = 1", "y = x", "z"), History()
    op = ReplaceTexts("replace all", nb.snapshot(), changes=[(1, "x = 1", "v = 1"), (2, "y = x", "y = v")])
    nb.set_cell_text(1, "v = 1")
    nb.set_cell_text(2, "y = v")
    op.after = nb.snapshot()
    h.record(op)
    nb.set_cell_text(2, "y = v + 1")
    _, warning = h.undo(nb)
    assert nb.texts() == ["x = 1", "y = v + 1", "z"]
    assert "1 cell" in warning


def test_redo_only_straight_after_undo():
    nb, h = FakeNotebook("a", "b"), History()
    delete(nb, h, 2)
    h.undo(nb)
    nb.set_cell_text(1, "changed")
    assert not h.can_redo(nb)


def test_a_new_operation_clears_redo():
    nb, h = FakeNotebook("a", "b", "c"), History()
    delete(nb, h, 2)
    h.undo(nb)
    delete(nb, h, 3)
    assert not h.redo_stack


def test_split_and_join_texts():
    from pandas_edit.history import join_texts, split_text

    text = "a = 1\n\nb = 2\n"
    assert split_text(text, text.index("b")) == ("a = 1", "b = 2")
    assert split_text(text, 0) is None  # nothing above the cursor
    assert split_text(text, len(text)) is None  # nothing below
    joined, at = join_texts("a = 1\n", "b = 2")
    assert joined == "a = 1\nb = 2" and joined[at:] == "b = 2"
