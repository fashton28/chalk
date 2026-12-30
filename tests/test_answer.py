import pytest

from chalk.answer import tidy


@pytest.mark.parametrize(
    ("answer", "tidied"),
    [
        (r"He runs $540\text{ meters}$ a week.", "He runs $540$ meters a week."),
        (r"So $$x = 4$$ is **it**.", "So \n$x = 4$\n is it."),
        (r"\[ \dfrac{1}{2} \]", r"$\frac{1}{2}$"),
        (r"Take \( \left(3, 4\right) \).", "Take $(3, 4)$."),
        (r"It costs \$5, or \$1,250.50 a year.", "It costs 5 dollars, or 1,250.50 dollars a year."),
        ("# Steps\n- First\n\n\n\n* Then", "Steps\nFirst\n\nThen"),
        (r"$\leftarrow$", r"$\leftarrow$"),
    ],
)
def test_tidy(answer, tidied):
    assert tidy(answer) == tidied
