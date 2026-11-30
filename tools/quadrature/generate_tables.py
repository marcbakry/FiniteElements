#!/usr/bin/env python3
"""Generates the quadrature tables of module 0 (fe::reference), in modules/reference/src/tables/.

* line_tables.cpp: Gauss-Legendre (1 to 21 points) and Gauss-Lobatto (2 to 22 points) rules on [0, 1],
  computed by Newton's method in 70-digit decimal arithmetic.
* triangle_tables.cpp, tetrahedron_tables.cpp: fully symmetric rules with positive weights and interior points,
  degrees 1 to 40, by Z. A. Worku, J. E. Hicken and D. W. Zingg, read from their 128-digit data
  (folder pi_quadrature_data/high_precision of SummationByParts.jl, MIT licence) and stored by symmetry orbit.

Every rule is checked before anything is written: exactness up to its degree (on monomials for the line, on
symmetric polynomials for the simplices, which is enough for symmetric rules), symmetry, positive weights and
points inside the element. Only the Python standard library is used.

Usage: python generate_tables.py [--download]
    --download  fetch the data files that are missing from data/worku_hicken_zingg/ (needs network access)
"""

import argparse
import decimal
import json
import math
import re
import sys
import urllib.request
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
from pathlib import Path

decimal.getcontext().prec = 70
DIGITS = 40  # significant digits written to the C++ files
TOLERANCE = Decimal(10) ** -50  # accepted error on the moments
# The published tetrahedron rules of degrees 31 to 40 are only accurate to about 6e-31 (the others to 1e-62 or
# better): far below the precision of the C++ types, so they are accepted with this tolerance.
DATA_TOLERANCE = {("tet", degree): Decimal(10) ** -30 for degree in range(31, 41)}
MAX_ORDER = 40
GAUSS_LEGENDRE_POINTS = range(1, 22)  # exact up to degree 41
GAUSS_LOBATTO_POINTS = range(2, 23)  # exact up to degree 41

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "worku_hicken_zingg"
OUTPUT = HERE.parents[1] / "modules" / "reference" / "src" / "tables"
REPOSITORY = "OptimalDesignLab/SummationByParts.jl"
HEADERS = {"User-Agent": "fe-quadrature-table-generator"}

# Sections of the data files: orbit type, number of listed parameters, orbit size
TRIANGLE_SECTIONS = {"S1": ("s3", 1, 1), "S21": ("s21", 1, 3), "S111": ("s111", 2, 6)}
TETRAHEDRON_SECTIONS = {"S1": ("s4", 1, 1), "S4": ("s4", 1, 1), "S31": ("s31", 1, 4), "S22": ("s22", 1, 6),
                        "S211": ("s211", 2, 12), "S1111": ("s1111", 3, 24)}


class RuleError(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------------
# Data files
# ---------------------------------------------------------------------------------------------------------------

def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS)) as response:
        return response.read()


def download():
    """Fetches the licence and the compact high-precision files of degrees 1 to MAX_ORDER that are missing."""
    DATA.mkdir(parents=True, exist_ok=True)
    licence = DATA / "LICENSE.md"
    if not licence.exists():
        licence.write_bytes(fetch(f"https://raw.githubusercontent.com/{REPOSITORY}/master/LICENSE.md"))
    for shape in ("tri", "tet"):
        folder = DATA / shape
        folder.mkdir(exist_ok=True)
        api = f"https://api.github.com/repos/{REPOSITORY}/contents/pi_quadrature_data/high_precision/{shape}/compact"
        for entry in json.loads(fetch(api)):
            match = re.fullmatch(rf"{shape}_q(\d+)_n\d+_cmp\.dat", entry["name"])
            if match and int(match.group(1)) <= MAX_ORDER and not (folder / entry["name"]).exists():
                (folder / entry["name"]).write_bytes(fetch(entry["download_url"]))
                print(f"downloaded {shape}/{entry['name']}")


def data_file(shape, degree):
    files = sorted((DATA / shape).glob(f"{shape}_q{degree}_n*_cmp.dat"))
    if len(files) != 1:
        raise RuleError(f"expected one data file for {shape} degree {degree} in {DATA / shape}, found {len(files)} "
                        "(run with --download)")
    return files[0]


def read_rule(path, sections):
    """Orbits (type, parameters, weight of each point, size) of a compact data file."""
    lines = path.read_text().splitlines()
    names = lines[0].split()
    values = re.sub(r"\(\d+\)", " ", lines[1]).split()
    expected = {}
    for name, value in zip(names, values):
        if name == "centroid":
            expected["S1"] = 1 if value.lower() == "true" else 0
        else:
            expected[name[3:]] = int(value)  # numS21 -> S21
    numbers = {}
    current = None
    for line in lines[2:]:
        token = line.strip()
        if not token:
            continue
        if token in sections:
            current = token
            numbers.setdefault(current, [])
        elif current is None:
            raise RuleError(f"{path.name}: number outside of a section")
        else:
            numbers[current].append(Decimal(token))
    orbits = []
    counts = {}
    for section, values in numbers.items():
        kind, listed, size = sections[section]
        if len(values) % (listed + 1):
            raise RuleError(f"{path.name}: section {section} has {len(values)} numbers")
        chunks = [values[i:i + listed + 1] for i in range(0, len(values), listed + 1)]
        key = "S1" if kind in ("s3", "s4") else section
        counts[key] = counts.get(key, 0) + len(chunks)
        for chunk in chunks:
            parameters = [] if kind in ("s3", "s4") else chunk[:listed]
            orbits.append((kind, parameters, chunk[-1], size))
    for key in set(expected) | set(counts):
        if counts.get(key, 0) != expected.get(key, 0):
            raise RuleError(f"{path.name}: {counts.get(key, 0)} orbits of type {key}, the header says "
                            f"{expected.get(key, 0)}")
    return orbits


# ---------------------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------------------

def barycentric(kind, p):
    """Barycentric coordinates of the first point of an orbit, and the label of each coordinate."""
    one, half = Decimal(1), Decimal("0.5")
    if kind == "s3":
        return [one / 3] * 3, [0, 0, 0]
    if kind == "s21":
        return [p[0], p[0], one - 2 * p[0]], [0, 0, 1]
    if kind == "s111":
        return [p[0], p[1], one - p[0] - p[1]], [0, 1, 2]
    if kind == "s4":
        return [one / 4] * 4, [0, 0, 0, 0]
    if kind == "s31":
        return [p[0], p[0], p[0], one - 3 * p[0]], [0, 0, 0, 1]
    if kind == "s22":
        return [p[0], p[0], half - p[0], half - p[0]], [0, 0, 1, 1]
    if kind == "s211":
        return [p[0], p[0], p[1], one - 2 * p[0] - p[1]], [0, 0, 1, 2]
    return [p[0], p[1], p[2], one - p[0] - p[1] - p[2]], [0, 1, 2, 3]


def elementary(values):
    """Elementary symmetric polynomials e_0 ... e_n of the values."""
    e = [Decimal(1)]
    for v in values:
        e = [a + v * b for a, b in zip(e + [Decimal(0)], [Decimal(0)] + e)]
    return e


def multiply(p, q):
    r = {}
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            e = tuple(a + b for a, b in zip(e1, e2))
            r[e] = r.get(e, 0) + c1 * c2
    return r


def invariant_means(nv, degree):
    """Exact mean values over the simplex with nv vertices of the products e_2^i e_3^j (e_4^k) of elementary
    symmetric polynomials of the barycentric coordinates, of weighted degree 2i + 3j (+ 4k) <= degree.
    The mean of a monomial is d! alpha! / (|alpha| + d)! (Dirichlet), and the products are homogeneous."""
    d = nv - 1
    factorial = [math.factorial(k) for k in range(degree + d + 8)]
    e = {m: {tuple(1 if i in s else 0 for i in range(nv)): 1 for s in combinations(range(nv), m)}
         for m in range(2, nv + 1)}

    def mean(poly, total):
        numerator = sum(c * math.prod(factorial[a] for a in alpha) for alpha, c in poly.items())
        return Fraction(factorial[d] * numerator, factorial[total + d])

    means = {}
    one = {(0,) * nv: 1}
    k_range = range(degree // 4 + 1) if nv == 4 else range(1)
    base_k = one
    for k in k_range:
        base_j = base_k
        for j in range((degree - 4 * k) // 3 + 1):
            poly = base_j
            for i in range((degree - 4 * k - 3 * j) // 2 + 1):
                exponents = (i, j, k) if nv == 4 else (i, j)
                means[exponents] = mean(poly, 2 * i + 3 * j + 4 * k)
                if 2 * (i + 1) + 3 * j + 4 * k <= degree:
                    poly = multiply(poly, e[2])
            if 2 * 0 + 3 * (j + 1) + 4 * k <= degree:
                base_j = multiply(base_j, e[3])
        if nv == 4 and 4 * (k + 1) <= degree:
            base_k = multiply(base_k, e[4])
    return means


def check_simplex_rule(name, orbits, degree, means, tolerance):
    total = Decimal(0)
    representatives = []
    for kind, parameters, weight, size in orbits:
        values, labels = barycentric(kind, parameters)
        if weight <= 0:
            raise RuleError(f"{name}: non-positive weight")
        if min(values) <= 0:
            raise RuleError(f"{name}: point outside the element or on its boundary")
        distinct = {}
        for value, label in zip(values, labels):
            distinct.setdefault(label, value)
            if abs(distinct[label] - value) > TOLERANCE:
                raise RuleError(f"{name}: orbit {kind} is inconsistent")
        if any(abs(distinct[a] - distinct[b]) < Decimal(10) ** -30 for a, b in combinations(distinct, 2)):
            raise RuleError(f"{name}: degenerate orbit {kind}")
        total += size * weight
        representatives.append((size * weight, elementary(values)))
    if abs(total - 1) > tolerance:
        raise RuleError(f"{name}: the weights sum to {total}")
    for exponents, exact in means.items():
        weighted = sum((m + 2) * i for m, i in enumerate(exponents))
        if weighted > degree:
            continue
        value = Decimal(0)
        for factor, e in representatives:
            term = factor
            for m, i in enumerate(exponents):
                if i:
                    term *= e[m + 2] ** i
            value += term
        if abs(value - Decimal(exact.numerator) / Decimal(exact.denominator)) > tolerance:
            raise RuleError(f"{name}: not exact for the invariant {exponents}")


# ---------------------------------------------------------------------------------------------------------------
# 1D rules
# ---------------------------------------------------------------------------------------------------------------

def legendre(n, x):
    """P_n(x) and P_{n-1}(x)."""
    p0, p1 = Decimal(0), Decimal(1)
    for k in range(n):
        p0, p1 = p1, ((2 * k + 1) * x * p1 - k * p0) / (k + 1)
    return p1, p0


def legendre_derivative(n, x):
    p, q = legendre(n, x)
    return n * (x * p - q) / (x * x - 1)


def newton(function, x):
    for _ in range(100):
        value, derivative = function(x)
        step = value / derivative
        x -= step
        if abs(step) < Decimal(10) ** -65:
            return x
    raise RuleError("Newton's method did not converge")


def symmetric_rule(nonnegative, weight):
    """Rule on [0, 1] from the nonnegative nodes of a symmetric rule on [-1, 1] and its weight function."""
    left = sorted(((1 - r) / 2, weight(r) / 2) for r in nonnegative if r != 0)
    middle = [(Decimal("0.5"), weight(Decimal(0)) / 2)] if Decimal(0) in nonnegative else []
    rule = left + middle + [(1 - x, w) for x, w in reversed(left)]
    return [x for x, _ in rule], [w for _, w in rule]


def gauss_legendre(n):
    roots = [newton(lambda x: (legendre(n, x)[0], legendre_derivative(n, x)),
                    Decimal(math.cos(math.pi * (i - 0.25) / (n + 0.5)))) for i in range(1, n // 2 + 1)]
    if n % 2:
        roots.append(Decimal(0))
    return symmetric_rule(roots, lambda x: 2 / ((1 - x * x) * legendre_derivative(n, x) ** 2))


def gauss_lobatto(n):
    m = n - 1

    def derivative(x):  # P_m'(x) and P_m''(x)
        p, _ = legendre(m, x)
        dp = legendre_derivative(m, x)
        return dp, (2 * x * dp - m * (m + 1) * p) / (1 - x * x)

    roots = [newton(derivative, Decimal(math.cos(math.pi * i / m))) for i in range(1, (m + 1) // 2)]
    if m % 2 == 0:
        roots.append(Decimal(0))
    roots.append(Decimal(1))
    return symmetric_rule(roots, lambda x: Decimal(2) / (n * (n - 1) * legendre(m, x)[0] ** 2))


def check_line_rule(name, points, weights, degree):
    n = len(points)
    if len(weights) != n:
        raise RuleError(f"{name}: wrong number of weights")
    if any(w <= 0 for w in weights):
        raise RuleError(f"{name}: non-positive weight")
    if any(x < 0 or x > 1 for x in points) or any(a >= b for a, b in zip(points, points[1:])):
        raise RuleError(f"{name}: points outside [0, 1] or not increasing")
    for i in range(n):
        if points[i] + points[n - 1 - i] != 1 or weights[i] != weights[n - 1 - i]:
            raise RuleError(f"{name}: not symmetric")
    powers = [Decimal(1)] * n
    for k in range(degree + 1):
        moment = sum(w * p for w, p in zip(weights, powers))
        if abs(moment - Decimal(1) / (k + 1)) > TOLERANCE:
            raise RuleError(f"{name}: not exact for x^{k}")
        powers = [p * x for p, x in zip(powers, points)]


# ---------------------------------------------------------------------------------------------------------------
# C++ output
# ---------------------------------------------------------------------------------------------------------------

NOTICE = "// Generated by tools/quadrature/generate_tables.py: do not edit.\n"


def literal(x):
    return format(x, f".{DIGITS - 1}e") + "L"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, newline="\n")
    print(f"wrote {path}")


def line_tables(rules):
    out = [NOTICE, "// Gauss-Legendre and Gauss-Lobatto rules on [0, 1]: points in increasing order, weights "
                   "summing to 1.\n", '#include "fe/reference/detail/tables.hpp"\n\n',
           "namespace fe::detail::tables {\nnamespace {\n"]
    lookups = []
    for family, sizes in rules:
        for kind in ("points", "weights"):
            out.append(f"\nconstexpr long double {family}_{kind}[] = {{\n")
            for n, points, weights in sizes:
                values = points if kind == "points" else weights
                out.append(f"    // {n} point{'s' if n > 1 else ''}\n")
                out.extend(f"    {literal(v)},\n" for v in values)
            out.append("};\n")
        out.append(f"\nconstexpr LineRule {family}_rules[] = {{\n")
        offset = 0
        for n, _, _ in sizes:
            out.append(f"    {{{n}, {family}_points + {offset}, {family}_weights + {offset}}},\n")
            offset += n
        out.append("};\n")
        lookups.append((family, sizes[0][0], sizes[-1][0]))
    out.append("\n}  // namespace\n")
    for family, first, last in lookups:
        out.append(f"\nconst LineRule* {family}(int num_points) noexcept {{\n"
                   f"  return num_points >= {first} && num_points <= {last} ? &{family}_rules[num_points - {first}] "
                   f": nullptr;\n}}\n")
    out.append("\n}  // namespace fe::detail::tables\n")
    return "".join(out)


def simplex_tables(function, description, rules):
    out = [NOTICE, f"// {description}\n", "// Parameters are barycentric coordinates (see OrbitType); the weight is that "
           "of each point of the orbit, and\n// the weights of a rule sum to 1.\n",
           '#include "fe/reference/detail/tables.hpp"\n\n', "namespace fe::detail::tables {\nnamespace {\n\n",
           "using O = OrbitType;\n\nconstexpr Orbit orbits[] = {\n"]
    entries = []
    offset = 0
    for degree, orbits in rules:
        num_points = sum(size for _, _, _, size in orbits)
        out.append(f"    // degree {degree}: {num_points} point{'s' if num_points > 1 else ''}\n")
        for kind, parameters, weight, _ in orbits:
            p = [literal(v) for v in parameters] + ["0.0L"] * (3 - len(parameters))
            out.append(f"    {{O::{kind}, {p[0]}, {p[1]}, {p[2]}, {literal(weight)}}},\n")
        entries.append(f"    {{{degree}, {num_points}, {len(orbits)}, orbits + {offset}}},\n")
        offset += len(orbits)
    out.append("};\n\nconstexpr SimplexRule rules[] = {\n")
    out.extend(entries)
    out.append("};\n\n}  // namespace\n\n")
    out.append(f"const SimplexRule* {function}(int degree) noexcept {{\n"
               "  if (degree > max_order) return nullptr;\n"
               "  return &rules[degree < 1 ? 0 : degree - 1];\n}\n\n}  // namespace fe::detail::tables\n")
    return "".join(out)


# ---------------------------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--download", action="store_true", help="fetch the missing data files")
    arguments = parser.parse_args()
    if arguments.download:
        download()

    line_rules = []
    for family, sizes, build, exactness in (("gauss_legendre", GAUSS_LEGENDRE_POINTS, gauss_legendre, 1),
                                            ("gauss_lobatto", GAUSS_LOBATTO_POINTS, gauss_lobatto, 3)):
        checked = []
        for n in sizes:
            points, weights = build(n)
            check_line_rule(f"{family} {n} points", points, weights, 2 * n - exactness)
            checked.append((n, points, weights))
        line_rules.append((family, checked))
    print("1D rules checked")

    simplex = {}
    for shape, nv, sections in (("tri", 3, TRIANGLE_SECTIONS), ("tet", 4, TETRAHEDRON_SECTIONS)):
        means = invariant_means(nv, MAX_ORDER)
        rules = []
        for degree in range(1, MAX_ORDER + 1):
            path = data_file(shape, degree)
            orbits = read_rule(path, sections)
            check_simplex_rule(path.name, orbits, degree, means, DATA_TOLERANCE.get((shape, degree), TOLERANCE))
            rules.append((degree, orbits))
        simplex[shape] = rules
        print(f"{shape} rules checked")

    write(OUTPUT / "line_tables.cpp", line_tables(line_rules))
    write(OUTPUT / "triangle_tables.cpp",
          simplex_tables("triangle", "Fully symmetric rules on the triangle with positive weights and interior points, "
                         "degrees 1 to 40,\n// by Z. A. Worku, J. E. Hicken and D. W. Zingg (SummationByParts.jl, MIT "
                         "licence, see THIRD_PARTY_NOTICES.md).", simplex["tri"]))
    write(OUTPUT / "tetrahedron_tables.cpp",
          simplex_tables("tetrahedron", "Fully symmetric rules on the tetrahedron with positive weights and interior "
                         "points, degrees 1 to 40,\n// by Z. A. Worku, J. E. Hicken and D. W. Zingg "
                         "(SummationByParts.jl, MIT licence, see THIRD_PARTY_NOTICES.md).", simplex["tet"]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuleError as error:
        sys.exit(f"error: {error}")
