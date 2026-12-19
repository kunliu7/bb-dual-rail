from qldpc_layout.commons.base_layout import BaseLayout


def test_shortest_shift():
    assert BaseLayout.shortest_shift(2, 3, 7) == 1
    assert BaseLayout.shortest_shift(3, 2, 7) == -1
    assert BaseLayout.shortest_shift(1, 6, 7) == -2
    assert BaseLayout.shortest_shift(6, 1, 7) == 2
