from qldpc_layout.combinatorial import Monomial, find_monomial_pairs, solve_mixed_field_system


def test_find_monomial_pairs():
    l, m = 12, 6  # Parameters for the [[144, 12, 12]] code

    monomial_pairs = find_monomial_pairs(l, m)
    assert monomial_pairs
    assert all(mu * period == l * m for _, _, mu, period in monomial_pairs)


def test_solve_mixed_field_system():
    l, m = 15, 21
    p1, p2, c1 = 2, 7, 11  # coefficients for mod 15
    q1, q2, d1 = 3, 4, 10  # coefficients for mod 21

    # print(f"gcd(l,m) = {gcd(l,m)}")

    result = solve_mixed_field_system(p1, p2, c1, l, l, q1, q2, d1, m, m)
    assert result == [(2, 1)]


def test_monomial():
    g = Monomial(3, 4)
    assert g**2 == Monomial(6, 8)

    h = Monomial(2, 1)
    assert h**3 == Monomial(6, 3)
    assert g * h == Monomial(5, 5)

    b = Monomial(5, 6)
    assert b / (g**2 * h**3) == Monomial(-7, -5)
