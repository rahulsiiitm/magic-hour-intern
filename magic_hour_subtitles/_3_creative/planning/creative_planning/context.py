"""Bounded timestamped frame sampling; no model is loaded in the video decoder."""
import base64


def sample_frames(path, video, analyses=(), limit=8, *, include_intro=False):
    import cv2
    if limit <= 0 or video.duration <= 0:
        return []
    cuts = sorted({0.0, video.duration, *(f.timestamp for f in analyses
                   if f.scene_cut and 0 < f.timestamp < video.duration)})
    scenes = list(zip(cuts, cuts[1:]))
    timestamps = {video.duration * (i + .5) / limit for i in range(limit)}
    if include_intro:
        timestamps.add(min(.5, video.duration / 2))
    # Add bounded shot representatives without sacrificing global coverage.
    scene_limit = 16
    chosen = scenes if len(scenes) <= scene_limit else [scenes[int(i*len(scenes)/scene_limit)] for i in range(scene_limit)]
    timestamps.update((start+end)/2 for start,end in chosen)
    from magic_hour_subtitles._0_media.frames import open_video_capture
    cap = open_video_capture(path)
    samples = []
    try:
        if not cap.isOpened():
            raise ValueError("Cannot decode frames for creative context")
        for timestamp in sorted(timestamps):
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            scale = min(1, 640 / max(frame.shape[:2]))
            frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                start, end = next((a,b) for a,b in scenes if a <= timestamp < b)
                samples.append(dict(frame_id=len(samples), timestamp=round(timestamp, 3),
                                    scene_start=start, scene_end=end,
                                    image="data:image/jpeg;base64," + base64.b64encode(encoded).decode()))
    finally:
        cap.release()
    return samples


def observations_for_caption(observations, start, end):
    """Use only overlapping scenes; timestamp-only legacy evidence stays local."""
    return [o for o in observations if
            (o["scene_start"] < end and o["scene_end"] > start
             if "scene_start" in o and "scene_end" in o else
             start - .5 <= o["timestamp"] <= end + .5)]
