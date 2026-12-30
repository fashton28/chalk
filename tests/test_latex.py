import pytest

from chalk.latex import distance, symbols


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (r"\frac12", r"\dfrac{1}{2}"),
        (r"x^{2}_{i}", r"x_i^2"),
        (r"f^{\prime}(x)", r"f'(x)"),
        (r"\mathrm{sin}\left(x\right)", r"\sin (x)"),
        (r"a \leq b.", r"a\le b"),
        (r"\sqrt x", r"\sqrt{{x}}"),
        (r"{a}{b}", "ab"),
        (r"\iint_R", r"\int\int_{R}"),
    ],
)
def test_same_look(a, b):
    assert symbols(a) == symbols(b)


@pytest.mark.parametrize(("a", "b"), [("x^2", "x_2"), ("x^2", "x2"), (r"\frac{1}{2}", "12"), ("a+b", "a-b"), ("x", "")])
def test_different_look(a, b):
    assert distance(a, b) > 0


@pytest.mark.parametrize("broken", ["", "{", "}", "x^", r"\frac{1", r"\sqrt[", "_", r"\frac"])
def test_broken_latex_does_not_crash(broken):
    symbols(broken)


def test_distance_counts_symbols():
    assert distance("abcd", "abxd") == 0.25
