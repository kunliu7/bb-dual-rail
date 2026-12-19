import numpy as np


def find_monomial_pairs(l: int, m: int) -> list[tuple[tuple[int, int], tuple[int, int], int, int]]:
    """
    Find monomial pairs that satisfy the lemmas for a well-defined mapping.

    Parameters:
    l : int
        First dimension of the code.
    m : int
        Second dimension of the code.

    Returns:
    List of valid pairs, where each pair is ((x1, y1), (x2, y2), mu, lamb)
    """
    pairs = []
    lm = l * m

    for x1 in range(l):
        for y1 in range(m):
            asum = np.array([x1, y1])
            aset = {(0, 0)}

            while tuple(asum) != (0, 0):
                aset.add(tuple(asum))
                asum += np.array([x1, y1])
                asum[0] %= l
                asum[1] %= m

            mu = len(aset)

            if lm % mu != 0:
                # no way to satisfy the lemma
                continue

            for x2 in range(x1, l):
                for y2 in range(y1, m):
                    bsum = np.array([x2, y2])
                    bset = {(0, 0)}

                    while tuple(bsum) != (0, 0):
                        bset.add(tuple(bsum))
                        bsum += np.array([x2, y2])
                        bsum[0] %= l
                        bsum[1] %= m

                    lamb = len(bset)

                    if mu * lamb == lm and len(aset.intersection(bset)) == 1:
                        pairs.append(((x1, y1), (x2, y2), mu, lamb))

    return pairs


def solve_mixed_field_system(p1: int, p2: int, c: int, l: int, mu: int,
                             q1: int, q2: int, d: int, m: int, lamb: int):
    """Solve a system of two linear equations in mixed fields.
    a*p1 + b*p2 ≡ c (mod l),
    a*q1 + b*q2 ≡ d (mod m) where a in Z_mu, b in Z_lamb
    """
    # print(f"a, b in Z_{mu}, Z_{lamb}")
    # print(f"{p1}a + {p2}b ≡ {c} mod {l}")
    # print(f"{q1}a + {q2}b ≡ {d} mod {m}")
    solutions = []
    for a in range(mu):
        for b in range(lamb):
            # Solve for a2 in the first equation
            if (p1 * a + p2 * b) % l == c % l and (q1 * a + q2 * b) % m == d % m:
                solutions.append((a, b))
                continue

    return solutions


class Monomial():
    def __init__(self, xexp: int, yexp: int) -> None:
        self.xexp = xexp
        self.yexp = yexp

    def __pow__(self, other: int) -> "Monomial":
        return Monomial(self.xexp * other, self.yexp * other)

    def __mul__(self, other: "Monomial") -> "Monomial":
        return Monomial(self.xexp + other.xexp, self.yexp + other.yexp)

    def __truediv__(self, other: "Monomial") -> "Monomial":
        return Monomial(self.xexp - other.xexp, self.yexp - other.yexp)

    def __eq__(self, other: "Monomial") -> bool:
        return self.xexp == other.xexp and self.yexp == other.yexp

    def __str__(self) -> str:
        return f"exp=({self.xexp},{self.yexp})"

    def __repr__(self) -> str:
        return f"Mono({self.xexp}, {self.yexp})"

    def __mod__(self, moduli: tuple[int, int]) -> "Monomial":
        return Monomial(self.xexp % moduli[0], self.yexp % moduli[1])

    def T(self, l: int, m: int) -> "Monomial":
        return Monomial(l - self.xexp, m - self.yexp) % (l, m)

    def as_tuple(self) -> tuple[int, int]:
        return self.xexp, self.yexp


class Polynomial():
    def __init__(self, monomials: list[Monomial]):
        self.monomials = monomials

    def __str__(self) -> str:
        return f"Polynomial({self.monomials})"

    def __mul__(self, other: "Polynomial") -> "Polynomial":
        rst = []
        for mono in self.monomials:
            for other_mono in other.monomials:
                rst.append(mono * other_mono)
        return Polynomial(rst)

    def __mod__(self, moduli: tuple[int, int]) -> "Polynomial":
        rst = [mono % moduli for mono in self.monomials]
        return Polynomial(rst)

    def T(self, l: int, m: int) -> "Polynomial":
        rst = [mono.T(l, m) for mono in self.monomials]
        return Polynomial(rst)

    def as_tuple(self) -> list[tuple[int, int]]:
        return [mono.as_tuple() for mono in self.monomials]
