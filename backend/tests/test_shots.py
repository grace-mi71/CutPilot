"""Tracks split at hard cuts, and one reframe subject followed across shots."""

from __future__ import annotations

from cutpilot.editing.reframe import merge_tracks
from cutpilot.schemas.track import Segment, TimedBox, Track, TrackBoxes
from cutpilot.vision.detect import TrackingResult
from cutpilot.vision.shots import split_at_cuts


def track(track_id: str, start: float, end: float, x: float = 0.2) -> tuple[Track, TrackBoxes]:
    t = Track(id=track_id, kind="person", segments=[Segment(start=start, end=end)])
    n = int(round((end - start) * 10))
    b = TrackBoxes(
        track_id=track_id,
        boxes=[TimedBox(t=round(start + i / 10, 2), x=x, y=0.1, w=0.2, h=0.6) for i in range(n)],
    )
    return t, b


def test_a_track_crossing_a_cut_becomes_two():
    a, ab = track("person_01", 0.0, 6.0)
    b, bb = track("person_02", 1.0, 3.0, x=0.6)
    result = split_at_cuts(
        TrackingResult(tracks=[a, b], boxes={"person_01": ab, "person_02": bb}), [4.0]
    )
    spans = {t.id: (t.segments[0].start, t.segments[-1].end) for t in result.tracks}
    # numbered by first appearance: person_01 (0-4), person_02 (1-3), person_03 (4-6)
    assert spans == {"person_01": (0.0, 4.0), "person_02": (1.0, 3.0), "person_03": (4.0, 6.0)}
    assert all(b.t >= 4.0 for b in result.boxes["person_03"].boxes)


def test_slivers_at_a_cut_are_dropped():
    a, ab = track("person_01", 0.0, 4.1)
    result = split_at_cuts(TrackingResult(tracks=[a], boxes={"person_01": ab}), [4.0])
    assert [t.id for t in result.tracks] == ["person_01"]


def test_no_cuts_changes_nothing():
    a, ab = track("person_01", 0.0, 2.0)
    original = TrackingResult(tracks=[a], boxes={"person_01": ab})
    assert split_at_cuts(original, []) is original


def test_merged_subject_is_one_path_in_time_order():
    _, first = track("person_01", 0.0, 2.0)
    _, second = track("person_05", 3.0, 4.0, x=0.7)
    merged = merge_tracks([second, first])
    times = [b.t for b in merged.boxes]
    assert times == sorted(times) and merged.at(3.5).x == 0.7


def test_crop_jumps_at_a_switch_instead_of_sliding():
    from cutpilot.editing.reframe import crop_trajectory, track_switches

    _, left = track("person_01", 0.0, 2.0, x=0.05)
    _, right = track("person_05", 2.0, 4.0, x=0.75)
    merged = merge_tracks([left, right])
    kwargs = dict(source_w=1920, source_h=1080, target_ratio=9 / 16, duration=4.0, fps=10.0)
    sliding = crop_trajectory(merged, **kwargs)
    jumping = crop_trajectory(merged, breaks=track_switches([left, right]), **kwargs)
    first_after = 20  # frame at 2.0s, the first of the new shot
    assert jumping[first_after].x > sliding[first_after].x
    assert jumping[first_after - 1].x == jumping[0].x  # the old shot is untouched by the new one
