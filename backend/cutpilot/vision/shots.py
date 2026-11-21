"""Shot boundaries, and tracks that do not cross them.

A tracker matches boxes frame to frame by position. At a hard cut the picture
changes completely, but a box in the new shot that happens to sit where an old
one was still gets the old id: in an edited film, the man in glasses in the
wide shot became the man in the suit in the next close-up. Every edit made to
that id would then land on the wrong person.

So cuts are found from the picture itself (FFmpeg's scene-change score) and
every track is split at them. The same person in two shots becomes two tracks;
linking those is the user's call (a click on the preview), never the tracker's.
"""

from __future__ import annotations

import bisect
import re
import subprocess
from pathlib import Path

from cutpilot.schemas.track import Segment, Track, TrackBoxes
from cutpilot.vision.detect import TrackingResult

SCENE_THRESHOLD = 0.3
"""FFmpeg scene score above which a frame starts a new shot. 0.3 caught every
hard cut in the test film without firing on camera moves."""

MIN_PIECE_SECONDS = 0.3
"""A track's sliver on one side of a cut, shorter than this, is the tracker
holding on for a frame or two -- dropped rather than kept as a new person."""


def detect_cuts(video: Path, threshold: float = SCENE_THRESHOLD) -> list[float]:
    """Times (seconds) where a new shot starts."""
    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(video),
            "-vf", f"select='gt(scene,{threshold})',showinfo", "-f", "null", "-",
        ],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    return sorted(float(t) for t in re.findall(r"pts_time:([0-9.]+)", result.stderr))


def _piece_segments(track: Track, lo: float, hi: float) -> list[Segment]:
    return [seg for s in track.segments if (seg := s.overlap(lo, hi))]


def split_at_cuts(result: TrackingResult, cuts: list[float]) -> TrackingResult:
    """Split every track at every cut and renumber in order of appearance.

    Only tracks without a parent are split; children (faces) are expected to be
    derived afterwards from the split people.
    """
    if not cuts:
        return result
    bounds = [0.0, *cuts, float("inf")]
    pieces: list[tuple] = []
    for track in result.tracks:
        source = result.boxes.get(track.id)
        if source is None or track.parent_id:
            continue
        by_shot: dict[int, list] = {}
        for box in source.boxes:
            by_shot.setdefault(bisect.bisect_right(bounds, box.t) - 1, []).append(box)
        for shot, shot_boxes in by_shot.items():
            lo, hi = bounds[shot], bounds[shot + 1]
            segments = _piece_segments(track, lo, hi)
            if sum(s.duration for s in segments) < MIN_PIECE_SECONDS:
                continue
            pieces.append((segments[0].start, track.kind, track, shot_boxes, segments))

    pieces.sort(key=lambda p: (p[0], p[2].id))
    counters: dict[str, int] = {}
    tracks: list[Track] = []
    boxes: dict[str, TrackBoxes] = {}
    for _, kind, original, shot_boxes, segments in pieces:
        counters[kind] = counters.get(kind, 0) + 1
        prefix = original.id.rsplit("_", 1)[0]
        new_id = f"{prefix}_{counters[kind]:02d}"
        tracks.append(original.model_copy(update={"id": new_id, "segments": segments}))
        boxes[new_id] = TrackBoxes(track_id=new_id, boxes=shot_boxes)

    return TrackingResult(
        tracks=tracks,
        boxes=boxes,
        frames_processed=result.frames_processed,
        detections_total=result.detections_total,
        dropped_tracks=result.dropped_tracks,
    )
