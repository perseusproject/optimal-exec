"""Display rules of the report's tables (mean ± std, units, Monte-Carlo cells)."""

import pytest

from optimal_exec.experiments._common import tex_seconds, tex_unc
from optimal_exec.experiments.t3 import _ci, _mc_cell


@pytest.mark.parametrize("mean, std, kw, expected", [
    (1.0605, 0.0007, {}, r"$1.0605\pm0.0007$"),
    (1.3e-3, 0.2e-3, {}, r"$(1.3\pm0.2)\cdot10^{-3}$"),
    (0.0039, 0.0009, {"exp": 0}, r"$0.0039\pm0.0009$"),
    (3.9e-5, 2.6e-5, {"exp": -5}, r"$4\pm3$"),
    # std ≥ 10 in a fixed unit: rounded to its first significant digit
    (40.0, 26.0, {"exp": 0}, r"$40\pm30$"),
    (-525.0, 336.0, {"exp": 0}, r"$-500\pm300$"),
    (405.0, 12.0, {}, r"$405\pm12$"),  # leading 1: two digits
])
def test_tex_unc(mean, std, kw, expected):
    assert tex_unc(mean, std, **kw) == expected


def test_tex_unc_exact_value():
    assert tex_unc(0.0) == "$0$"
    assert tex_unc(21.0233, digits=4) == "$21.02$"


def test_seconds_have_no_spread():
    assert tex_seconds([{"seconds": 52.0}, {"seconds": 58.0}]) == "55"
    assert "pm" not in tex_seconds([{"seconds": 150.0}, {"seconds": 160.0}])


def test_mc_cell_rounds_at_the_ci_when_seeds_agree():
    xs = [{"x": 2.061}, {"x": 2.063}, {"x": 2.062}]
    assert _mc_cell(xs, 0.02) == "$2.06$"  # spread ≪ CI: the mean alone
    xs = [{"x": -2.1}, {"x": -2.7}, {"x": -2.4}]
    assert r"\pm" in _mc_cell(xs, 0.02)  # spread ≫ CI: mean ± std


def test_ci_of_a_deterministic_quantity_is_zero():
    assert _ci(4e-19) == "$0$"
    assert _ci(0.02) == r"$\pm0.02$"
