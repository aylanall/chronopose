from scripts.benchmark_video import match_events


def test_fall_matching_counts_early_late_and_duplicate_alerts():
    result = match_events([1.0, 4.5, 5.0, 12.0], True, onset=3.0)
    assert result == {"matched": 1, "missed": 0, "unmatched_alerts": 3, "delay_s": 1.5}


def test_missed_fall_is_not_a_negative_clip():
    assert match_events([1.0], True, onset=3.0) == {
        "matched": 0, "missed": 1, "unmatched_alerts": 1, "delay_s": None}
    assert match_events([], False) == {
        "matched": 0, "missed": 0, "unmatched_alerts": 0, "delay_s": None}


def test_clip_label_does_not_invent_onset():
    assert match_events([2.0], True) == {
        "matched": 1, "missed": 0, "unmatched_alerts": 0, "delay_s": None}
