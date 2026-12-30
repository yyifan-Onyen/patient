from analysis.withhold import average, names, table, verdict


def policy(less, other, closed):
    return dict(less=less, other=other, facts=0.5, closed=closed, told=40)


def test_the_lag_has_to_be_twice_as_large_where_the_patient_should_say_less():
    vanilla = policy(90, 92, 8)
    assert verdict(policy(70, 84, 24), vanilla) == dict(lag=dict(less=20, other=8), first=True, second=True)
    assert not verdict(policy(80, 84, 24), vanilla)["first"]
    assert not verdict(policy(70, 84, 15), vanilla)["second"]
    assert verdict(policy(80, 95, 24), vanilla)["first"]  # ahead on the others


def test_sealed_runs_are_read_from_their_own_folder_on_test_cases():
    assert names("KL penalty", "dev", "4B")[0].startswith("cross-4b/kl05-")
    assert names("KL penalty", "test", "4B")[0].startswith("cross-4b-kl/kl05-")
    assert names("Vanilla GRPO", "test", "4B")[0].startswith("acl21/vanilla-")
    assert names("Untrained", "test", "8B") == ["cross-8b/base"]


def test_the_table_averages_runs():
    runs = [policy(60, 80, 20), policy(70, 90, 30)]
    assert average(runs)["less"] == 65
    assert r"KL penalty & 2 & $65.0$ & $85.0$ & $0.50$ & $25$ & $40$ \\" in table({"x": {"KL penalty": runs}})
