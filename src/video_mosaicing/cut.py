"""Locate one hard cut before attempting to stitch a continuous scan."""
import argparse
import numpy as np


def hist_eq_gray(frame, bins=256):
    """Histogram equalization for a single grayscale frame in [0,1]."""
    # 1. get histogram
    hist, bin_edges = np.histogram(frame, bins=bins, range=(0, 1))

    # 2. cdf
    cdf = hist.cumsum().astype(np.float64)
    cdf /= cdf[-1]

    # 3. map original pixels through cdf
    # digitize: for each pixel, find its bin
    # (clip to bins-1 to avoid index error)
    idx = np.searchsorted(bin_edges[:-1], frame, side="right") - 1
    idx = np.clip(idx, 0, bins-1)
    out = cdf[idx]

    return out.astype(np.float32)


def difference_curve(frames):
    """One score per neighboring pair, using RGB floats in [0, 1]."""
    previous = None
    scores = []
    for frame in frames:
        # Same luminance weights as skimage.color.rgb2gray in the exercise.
        gray = (frame @ np.array([0.2125, 0.7154, 0.0721])).astype(np.float32)
        current = hist_eq_gray(gray)
        if previous is not None:
            scores.append(np.mean(np.abs(current - previous)))
        previous = current
    return np.asarray(scores)


def strongest_pair(scores):
    if not len(scores):
        raise ValueError("At least two decoded frames are required.")
    peak = int(np.argmax(scores))
    return peak, peak + 1


def get_diffs(video_path):
    import cv2
    video = cv2.VideoCapture(str(video_path))
    try:
        if not video.isOpened():
            raise OSError(f"Cannot open video: {video_path}")
        def frames():
            while True:
                ok, frame = video.read()
                if not ok:
                    return
                yield frame[:, :, ::-1] / 255.0

        return difference_curve(frames())
    finally:
        video.release()


def detect_cuts(video_path):
    return strongest_pair(get_diffs(video_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--csv", help="Save the full difference curve")
    args = parser.parse_args()
    diffs = get_diffs(args.video)
    left, right = strongest_pair(diffs)
    print(f"Strongest transition between frames {left} and {right} (zero-based)")
    if args.csv:
        np.savetxt(args.csv, np.column_stack((np.arange(len(diffs)), diffs)),
                   fmt=["%d", "%.9g"], header="frame,mean_absolute_difference",
                   delimiter=",", comments="")
