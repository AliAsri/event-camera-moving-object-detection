"""Read a shared time window from two independently rectified event cameras."""

from .io import load_rectify_map, read_dsec_window
from .rectification import rectify_events
from .representations import event_frame


def stereo_event_frames(
    left_events_path,
    right_events_path,
    left_map_path,
    right_map_path,
    start_us,
    end_us,
    *,
    c_max=5.0,
    tau_us=10000.0,
    image_size=(480, 640),
    require_blosc=True,
):
    """Return events, frames and rejection counts for one global [start,end) window.

    Sharing query bounds is a temporal convention, not proof that the physical
    recordings or their calibration have been synchronized correctly.
    """
    result = {"start_us": int(start_us), "end_us": int(end_us)}
    for side, events_path, map_path in (
        ("left", left_events_path, left_map_path),
        ("right", right_events_path, right_map_path),
    ):
        raw = read_dsec_window(
            events_path, start_us, end_us, require_blosc=require_blosc
        )
        mapping = load_rectify_map(map_path)
        events, stats = rectify_events(raw, mapping, image_size=image_size)
        result[side] = {
            "events": events,
            "frame": event_frame(
                events, end_us, c_max=c_max, tau_us=tau_us, image_size=image_size
            ),
            "rectification": stats,
        }
    return result
