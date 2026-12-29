from analysis.second_table import cells


def test_each_reader_has_its_own_mean_and_the_gain_is_paired_by_patient():
    base = {str(i): 0.6 for i in range(20)}
    better = [{str(i): 0.9 for i in range(20)}, {str(i): 0.8 for i in range(20)}]
    assert cells([0.92, 0.9], better, base, False) == r"2 & $91.0$ & $85.0$ & $+25.0$\,$[+25.0,+25.0]$ \\"
    assert cells([0.65], [base], base, True) == r"1 & $65.0$ & $60.0$ &  \\"
