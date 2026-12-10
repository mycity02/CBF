from scripts.analyze_short_native_cases import termination_reasons


def state(**changes):
    result = dict(sidewalk_contact=False, yellow_line_contact=False, white_line_contact=False,
                  raw_route_completion=0., crash_vehicle=False, crash_human=False,
                  crash_object=False, crash_building=False, terminated=True, truncated=False)
    result.update(changes)
    return result


def test_negative_progress_is_not_called_physical_road_contact():
    assert termination_reasons(state(raw_route_completion=-5.)) == ['negative_reference_progress']


def test_collision_and_physical_boundary_flags_are_both_kept():
    assert termination_reasons(state(crash_vehicle=True, white_line_contact=True)) == [
        'physical_road_boundary_contact', 'crash_vehicle']


def test_viewing_limit_is_not_a_native_termination():
    assert termination_reasons(state(terminated=False)) == ['observation_clip_limit']
