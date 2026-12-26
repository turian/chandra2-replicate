from equations import mismatches

SOURCE = r"""
\begin{equation}\label{a}
  m(\mathbf{S}) = \sum_j \| |\mathbf{S}_j| - \mathbf{V}_j \|^2.
\end{equation}
% \begin{equation} commented = out \end{equation}
\begin{align} y &= x^{\star} \leq 1 \end{align}
"""


def test_same_equation_written_differently_matches():
    ocr = r"$$m(S) = \sum_{j} \left\lVert \lvert S_j \rvert - V_j \right\rVert^2 \quad (9)$$"
    ocr += r" and $y = x^* \le 1$"
    assert mismatches(SOURCE, ocr) == []


def test_lost_magnitude_bars_and_flipped_signs_are_caught():
    assert mismatches(SOURCE, r"$$m(S) = \sum_j \|S_j - V_j\|^2$$ $y = x^* \le 1$") == [0]
    assert mismatches(SOURCE, r"$$m(S) = \sum_j \||S_j| + V_j\|^2$$ $y = x^* \le 1$") == [0]
    assert mismatches(SOURCE, r"$$m(S) = \sum_j \||S_j| - V_j\|^2$$ $y = x \le 1$") == [1]
