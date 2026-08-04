"""
evaluate.py
-----------
CLI for scoring an enhanced video/image against its original, and
optionally against a ground-truth reference.

Usage
-----
    python src/evaluate.py --input input_videos/clip1.mp4 --output output_videos/clip1_clahe_cl1.6_dh15_auto.mp4
    python src/evaluate.py --input input_videos/clip1.mp4 --output output_videos/clip1_clahe_cl1.6_dh15_auto.mp4 --ground-truth input_videos/clip1_daylight.mp4
    python src/evaluate.py --input input_videos/clip1.mp4 --output output_videos/clip1_clahe_cl1.6_dh15_auto.mp4 --num-samples 30

For both --input and --output (and --ground-truth), either a video file
or a single image file may be passed. For videos, ~20 frames evenly
spaced across the timeline are sampled (not just one) and metrics are
averaged (mean + std reported) across them - a single frame can be
unrepresentative (fade-in, a light flicker, motion blur, etc), so
sampling multiple frames gives a much more reliable before/after
comparison. Image inputs naturally reduce to a sample of 1 (std = 0).
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import cv2
import numpy as np

from metrics import compute_full_no_reference_metrics, compute_reference_metrics

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_NUM_SAMPLES = 20


def sample_frames(path, num_samples=DEFAULT_NUM_SAMPLES):
    """
    Return a list of frames sampled evenly across `path`'s timeline.

    Image files return a single-element list (there's only one frame).
    Video files are read-only (cv2.VideoCapture) - nothing is ever
    written back to `path` here.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGE_EXTENSIONS:
        frame = cv2.imread(path)
        if frame is None:
            raise IOError(f"Could not read image: {path}")
        return [frame]

    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise IOError(f"Could not open video: {path}")

    try:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            sample_indices = [0]
        else:
            n = min(num_samples, total_frames)
            sample_indices = [int(i * total_frames / n) for i in range(n)]

        frames = []
        for index in sample_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            success, frame = capture.read()
            if success and frame is not None:
                frames.append(frame)

        if not frames:
            raise IOError(f"Could not read any frames from video: {path}")

        return frames
    finally:
        capture.release()


def aggregate_metric_samples(metric_dicts):
    """
    Given a list of per-frame metric dicts (all sharing the same keys),
    return {key: {"mean": ..., "std": ...}} across the sample. A
    single-frame sample (e.g. an image input) yields std = 0.0.
    """
    keys = metric_dicts[0].keys()
    aggregated = {}
    for key in keys:
        values = [d[key] for d in metric_dicts]
        aggregated[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return aggregated


METRIC_LABELS = {
    "brightness": "brightness",
    "contrast": "contrast (global)",
    "local_contrast": "contrast (local 16x16)",
    "entropy": "entropy",
    "visible_detail_pct": "visible detail %",
    # Flagged as approximate wherever it's displayed - see
    # metrics.compute_niqe() docstring for why this isn't the
    # standard, corpus-calibrated NIQE score.
    "niqe_approx": "niqe (approx.)",
}


def print_no_reference_table(input_agg, output_agg, num_samples):
    """Print a before/after comparison table (mean +/- std) for the no-reference metrics."""
    print(f"No-Reference Quality Metrics (before -> after, averaged over {num_samples} sampled frames)")
    print(f"{'Metric':<24}{'Input (mean+-std)':>22}{'Output (mean+-std)':>22}{'Delta (mean)':>14}")
    print("-" * 82)
    for key, label in METRIC_LABELS.items():
        before_mean, before_std = input_agg[key]["mean"], input_agg[key]["std"]
        after_mean, after_std = output_agg[key]["mean"], output_agg[key]["std"]
        delta = after_mean - before_mean
        before_str = f"{before_mean:.3f}+-{before_std:.3f}"
        after_str = f"{after_mean:.3f}+-{after_std:.3f}"
        print(f"{label:<24}{before_str:>22}{after_str:>22}{delta:>+14.3f}")
    print(
        "\nNote: 'niqe (approx.)' is NOT the standard published NIQE metric - "
        "it is a self-contained approximation with no pretrained pristine-image "
        "model behind it. See metrics.compute_niqe() for details."
    )
    print(
        "Note: 'contrast (global)' is whole-frame std dev; CLAHE trades global "
        "contrast for LOCAL contrast, so 'contrast (local 16x16)' is the more "
        "relevant measure of whether CLAHE actually helped."
    )


def print_reference_table(reference_agg, num_pairs):
    """Print the PSNR/SSIM table (mean +/- std) for the output-vs-ground-truth comparison."""
    print()
    print(f"Reference Quality Metrics (output vs. ground truth, averaged over {num_pairs} frame pairs)")
    print(f"{'Metric':<12}{'Mean':>12}{'Std':>12}")
    print("-" * 36)
    print(f"{'PSNR (dB)':<12}{reference_agg['psnr']['mean']:>12.4f}{reference_agg['psnr']['std']:>12.4f}")
    print(f"{'SSIM':<12}{reference_agg['ssim']['mean']:>12.4f}{reference_agg['ssim']['std']:>12.4f}")


def evaluate(input_path, output_path, ground_truth_path=None, num_samples=DEFAULT_NUM_SAMPLES):
    """Run the full evaluation and return the results dict that gets saved as JSON."""
    input_frames = sample_frames(input_path, num_samples)
    output_frames = sample_frames(output_path, num_samples)

    input_metric_samples = [compute_full_no_reference_metrics(frame) for frame in input_frames]
    output_metric_samples = [compute_full_no_reference_metrics(frame) for frame in output_frames]

    input_agg = aggregate_metric_samples(input_metric_samples)
    output_agg = aggregate_metric_samples(output_metric_samples)

    print_no_reference_table(input_agg, output_agg, len(output_frames))

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": os.path.abspath(input_path),
        "output_file": os.path.abspath(output_path),
        "num_samples_requested": num_samples,
        "num_samples_input": len(input_frames),
        "num_samples_output": len(output_frames),
        "no_reference_metrics": {
            "input": input_agg,
            "output": output_agg,
        },
    }

    if ground_truth_path:
        ground_truth_frames = sample_frames(ground_truth_path, num_samples)

        # Pair output frames with ground-truth frames at matching
        # fractional timeline positions (index i of each list), since
        # both were sampled the same way. If one has fewer samples than
        # the other (e.g. a shorter clip), pair up only as many as both have.
        num_pairs = min(len(output_frames), len(ground_truth_frames))
        reference_samples = []
        for i in range(num_pairs):
            output_frame = output_frames[i]
            ground_truth_frame = ground_truth_frames[i]

            # PSNR/SSIM require matching dimensions - resize the ground
            # truth to the output's resolution if they differ.
            if ground_truth_frame.shape[:2] != output_frame.shape[:2]:
                ground_truth_frame = cv2.resize(
                    ground_truth_frame, (output_frame.shape[1], output_frame.shape[0])
                )

            reference_samples.append(compute_reference_metrics(output_frame, ground_truth_frame))

        reference_agg = aggregate_metric_samples(reference_samples)
        print_reference_table(reference_agg, num_pairs)

        results["ground_truth_file"] = os.path.abspath(ground_truth_path)
        results["num_reference_pairs"] = num_pairs
        results["reference_metrics"] = reference_agg

    return results


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate enhanced CCTV footage with no-reference and reference image-quality metrics."
    )
    parser.add_argument("--input", required=True, help="Original (pre-enhancement) video or image.")
    parser.add_argument("--output", required=True, help="Enhanced video or image to evaluate.")
    parser.add_argument(
        "--ground-truth",
        default=None,
        help="Optional ground-truth reference video or image, for PSNR/SSIM.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=DEFAULT_NUM_SAMPLES,
        help=f"Number of evenly-spaced frames to sample from each video (default: {DEFAULT_NUM_SAMPLES}).",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()

    try:
        results = evaluate(args.input, args.output, args.ground_truth, args.num_samples)
    except (FileNotFoundError, IOError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # Saved next to the output file, alongside enhance.py's metadata
    # log (output_path + ".json"), under its own ".metrics.json" suffix
    # so the two don't collide.
    metrics_path = args.output + ".metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nMetrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
