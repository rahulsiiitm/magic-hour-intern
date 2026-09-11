"""Bounded timestamped frame sampling; no model is loaded in the video decoder."""
import base64


def sample_frames(path, video, analyses=(), limit=8):
    import cv2
    timestamps = {video.duration * (i + .5) / limit for i in range(limit)}
    cuts = [f.timestamp for f in analyses if f.scene_cut]
    # Keep temporal coverage; replace nearest uniform samples with observed cuts.
    for timestamp in cuts[:limit // 2]:
        if 0 <= timestamp < video.duration:
            nearest = min(timestamps, key=lambda t: abs(t - timestamp))
            timestamps.remove(nearest)
            timestamps.add(timestamp)
    cap = cv2.VideoCapture(str(path))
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
                samples.append(dict(frame_id=len(samples), timestamp=round(timestamp, 3),
                                    image="data:image/jpeg;base64," + base64.b64encode(encoded).decode()))
    finally:
        cap.release()
    return samples
