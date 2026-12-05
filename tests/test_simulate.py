from src import simulate


def test_batches_have_expected_sizes(batches):
    assert len(batches["reference"]) == 3000
    assert len(batches["week_1"]) == simulate.BATCH_SIZE
    assert len(batches["week_2"]) == simulate.BATCH_SIZE
    assert 0 < len(batches["week_3"]) <= simulate.BATCH_SIZE


def test_batches_do_not_overlap(batches):
    seen = set()
    for frame in batches.values():
        rows = set(frame.index)
        assert not rows & seen, "the same district appears in two batches"
        seen |= rows


def test_week_2_income_is_scaled(batches):
    original = simulate.load_data().loc[batches["week_2"].index, "MedInc"]
    assert (batches["week_2"]["MedInc"] / original).round(6).eq(1.5).all()


def test_week_3_is_northern_california_only(batches):
    assert (batches["week_3"]["Latitude"] >= 38.0).all()


def test_batches_are_reproducible(batches):
    again = simulate.make_batches(simulate.load_data())
    for name in batches:
        assert batches[name].equals(again[name])
