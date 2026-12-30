from legacy.v5.patientrsi.baselines import grpo


def test_next_stop_walks_chunk_boundaries_and_ends_at_total():
    assert grpo.next_stop(0, 750, 250) == 250
    assert grpo.next_stop(250, 750, 250) == 500  # a finished chunk: the next one
    assert grpo.next_stop(260, 750, 250) == 500  # a cut chunk resumes to its own boundary
    assert grpo.next_stop(500, 600, 250) == 600
    assert grpo.next_stop(0, 50, 50) == 50  # no chunking: chunk = total


def test_checkpoint_step(tmp_path):
    assert grpo.checkpoint_step(tmp_path) == 0
    for step in (245, 250):
        (tmp_path / "trainer" / f"checkpoint-{step}").mkdir(parents=True)
    assert grpo.checkpoint_step(tmp_path) == 250
