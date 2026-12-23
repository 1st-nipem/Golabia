from src.monde import _BoundedList as BoundedWorldList
from src.tribus import _BoundedList as BoundedTribeList


def test_bounded_world_collection_keeps_only_the_most_recent_items():
    values = BoundedWorldList(3)
    values.extend([1, 2, 3, 4, 5])

    assert values == [3, 4, 5]


def test_bounded_tribe_collection_bounds_append_and_insert():
    values = BoundedTribeList(3)
    values.append("a")
    values.append("b")
    values.insert(0, "c")
    values.append("d")

    assert len(values) == 3
    assert values == ["b", "a", "d"]


def test_bounded_list_preserves_slicing_and_iadd():
    values = BoundedWorldList(4)
    values += [1, 2, 3, 4, 5]

    assert values[-2:] == [4, 5]
    assert values == [2, 3, 4, 5]
