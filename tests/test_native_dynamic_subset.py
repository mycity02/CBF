import pytest

from scripts.summarize_native_dynamic_subset import summarize


def episode(**changes):
    data = dict(reward=5., route_completion=.5, collision=False, crash=False,
                out_of_road=False, arrive_dest=False, episode_length=1,
                avg_speed_mps=1., termination_reason='timeout_or_other')
    data.update(changes)
    return data


def test_speed_preserves_control_step_weighting():
    result = summarize([episode(avg_speed_mps=2., episode_length=1),
                        episode(avg_speed_mps=6., episode_length=3)])
    assert result['average_speed_mps'] == pytest.approx(5.)
    assert result['average_episode_steps'] == 2.


def test_any_collision_is_not_replaced_by_final_frame_collision():
    result = summarize([episode(collision=True, crash=False, arrive_dest=True), episode()])
    assert result['collision_rate'] == .5
    assert result['final_frame_collision_rate'] == 0.
    assert result['arrival_rate'] == .5
    assert result['clean_arrivals'] == 0


def test_empty_subset_is_rejected():
    with pytest.raises(ValueError):
        summarize([])
