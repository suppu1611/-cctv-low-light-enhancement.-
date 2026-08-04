"""
enhance.py
----------
Tier 1 low-light video enhancement pipeline for CCTV night-visibility
footage.

Three enhancement methods are supported (selected via --method):

  clahe   : Contrast Limited Adaptive Histogram Equalization applied to
            the L (lightness) channel in LAB color space, followed by
            denoising to suppress the noise that CLAHE tends to
            amplify in dark, low-SNR regions.

  retinex : Single-Scale Retinex (see retinex.py) as an alternative,
            purely brightness/illumination based approach, for
            comparison against CLAHE.

  zerodce : A trained Zero-DCE deep-curve-estimation model (see
            zerodce_model.py / zerodce_infer.py) - a neural-network
            alternative to CLAHE/Retinex. Zero-DCE handles exposure
            correction itself (learned during training), so the CLAHE
            gamma pre-boost stage is skipped for this method; denoising
            afterward is still applied (--denoise-mode), since Zero-DCE
            tends to amplify sensor noise the same way CLAHE does.
            Requires a trained weights file (--weights, default
            models/zerodce_weights.pth) - this repo does not ship one.

The script never modifies the input file — it only reads from it and
writes a brand new file into output_videos/. Output resolution matches
the input (after correcting for rotation - see below); the output fps
matches the input unless frame-rate downsampling kicks in (--max-fps).
The output is always encoded as H.264 ("avc1") regardless of the
input's codec, since copying codecs like HEVC from iPhone footage can
produce files that don't play back in QuickTime. A JSON metadata log
(timestamp, method, all resolved parameters, file hashes, library
versions) is written next to the output video via
utils.write_metadata_log.

Adaptive (auto) mode
---------------------
When --method clahe is used with --auto (the default), the script
samples the input video's average brightness across ~20 evenly-spaced
frames BEFORE processing starts and uses it to pick a brightness tier,
which selects the CLAHE clip limit, the denoising strength, and (for
very dark footage) a gamma pre-boost applied before CLAHE. Tier
selection and clip_limit/denoise_h are fixed for the whole video (not
recomputed per frame) to avoid flicker. Pass --no-auto to fall back to
fixed parameters taken from --clip-limit/--denoise-h instead. See
select_adaptive_params() for the exact tiers and values.

Temporal smoothing
-------------------
On top of the once-per-video tier selection above, the gamma pre-boost
(when a tier uses one) is further stabilized frame-to-frame: instead of
applying a single fixed gamma for the whole video, each frame's gamma
is derived from an exponential moving average (EMA) of recent frames'
measured brightness rather than that frame's own instantaneous
brightness. This means a brief, localized brightness spike (e.g. a
light turning on in one corner of frame) barely moves the EMA and so
doesn't cause a visible brightness "pulse" in the output, while a
sustained, genuine change in scene brightness still gradually shifts
the correction over subsequent frames. Pass --no-temporal-smoothing to
disable this and use a single fixed gamma for the whole video instead
(useful for A/B comparison).

Temporal denoising (FastDVDnet)
---------------------------------
--temporal-denoise {off,pre,post} (default: off) adds an optional
FastDVDnet video-denoising stage (see fastdvdnet_model.py /
fastdvdnet_infer.py) on top of --method clahe or --method zerodce
(not retinex). FastDVDnet needs a 5-frame temporal window (2 frames
before, 2 after) to denoise a frame, which the main loop buffers via
fastdvdnet_infer.FrameBuffer - this means output lags the frame reader
by 2 frames, and the first/last 2 frames of the video are denoised
using repeated copies of the first/last real frame as their missing
context (never skipped).

  pre  : denoise the raw frame BEFORE --method's enhancement runs.
  post : denoise the enhanced frame AFTER --method's enhancement runs.

FastDVDnet needs a noise-sigma estimate (--noise-sigma, 0-255 scale,
default 25 - the model was trained for 5-55). This is a fixed, global
estimate for the whole video (there's no ground truth to measure real
noise from), not something auto-detected per frame.

Usage
-----
    python src/enhance.py --input input_videos/clip1.mp4 --method clahe
    python src/enhance.py --input input_videos/clip1.mp4 --method retinex
    python src/enhance.py --input input_videos/clip1.mp4 --method clahe --no-auto --clip-limit 2.0 --denoise-h 10
    python src/enhance.py --input input_videos/clip1.mp4 --method clahe --preview
    python src/enhance.py --input input_videos/clip1.mp4 --method clahe --denoise-mode bilateral --max-fps 30
    python src/enhance.py --input input_videos/clip1.mp4 --method zerodce --weights models/zerodce_weights.pth
    python src/enhance.py --input input_videos/clip1.mp4 --method clahe --temporal-denoise pre --noise-sigma 25
    python src/enhance.py --input input_videos/clip1.mp4 --method zerodce --temporal-denoise post --preview
"""

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

from fastdvdnet_infer import FrameBuffer
from fastdvdnet_infer import denoise_frame as fastdvdnet_denoise_frame
from fastdvdnet_infer import load_model as load_fastdvdnet_model
from retinex import single_scale_retinex
from utils import sha256_of_file, write_metadata_log
from zerodce_infer import enhance_frame as zerodce_enhance_frame
from zerodce_infer import load_model as load_zerodce_model
from zerodce_infer import select_device as zerodce_select_device

# Target mean brightness (0-255) that the gamma pre-boost aims for on
# very dark footage, before CLAHE is applied.
TARGET_BRIGHTNESS = 80.0

# Weight given to each new frame's measured brightness when updating
# the temporal-smoothing EMA. Smaller = slower/more damped response to
# sudden brightness changes; larger = more reactive (closer to using
# the raw instantaneous brightness, i.e. no smoothing).
TEMPORAL_SMOOTHING_ALPHA = 0.15

# Above this many pixels (~720p), fastNlMeansDenoisingColored gets slow
# enough that bilateral filtering is used as the default instead.
BILATERAL_DEFAULT_THRESHOLD_PIXELS = 1280 * 720

ROTATE_MAP = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def apply_clahe_lab(frame, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Apply CLAHE to the L channel of a frame in LAB color space.

    Why LAB and not straight grayscale/RGB histogram equalization?
    LAB separates lightness (L) from color (A, B). Equalizing only L
    boosts contrast in brightness without distorting the original
    colors, which plain RGB-channel equalization would do.

    CLAHE (vs. global histogram equalization) operates on small tiles
    of the image and clips the histogram at `clip_limit` before
    redistributing it. This prevents over-amplifying noise in flat,
    near-black regions, which is a common CCTV low-light artifact.

    Numerical safety: cv2.cvtColor/cv2.createCLAHE operate internally
    on uint8 and clip/saturate correctly - no manual arithmetic or
    casting happens here, so there's no overflow risk to guard against.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_channel_eq = clahe.apply(l_channel)

    lab_eq = cv2.merge((l_channel_eq, a_channel, b_channel))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def apply_denoise_nlm(frame, h=10, h_color=10, template_window=7, search_window=21):
    """
    Apply Non-Local Means (NLM) denoising to a color frame. Highest
    quality of the available denoise modes, but noticeably slow at
    1080p+ resolutions since it searches the whole image for similar
    patches around every pixel.

    CLAHE increases local contrast, which also amplifies sensor noise
    that is already prominent in low-light CCTV footage. Non-Local
    Means denoising is applied afterwards to clean this up: instead of
    just averaging nearby pixels (like a Gaussian blur, which would
    also blur edges), it averages pixels from anywhere in the image
    that have a *similar* local neighborhood, which preserves edges
    and detail while smoothing out noise.
    """
    return cv2.fastNlMeansDenoisingColored(
        frame,
        None,
        h,
        h_color,
        template_window,
        search_window,
    )


def apply_denoise_bilateral(frame, diameter=9, sigma_color=75, sigma_space=75):
    """
    Apply a bilateral filter as a much faster alternative to NLM
    denoising. Like NLM, it smooths flat regions while preserving edges
    (by only blending nearby pixels with similar intensity), but it
    only looks at a small local neighborhood instead of searching the
    whole image for similar patches - which is what makes it
    dramatically faster, at some cost to denoising strength on heavy
    noise compared to NLM.
    """
    return cv2.bilateralFilter(frame, diameter, sigma_color, sigma_space)


def apply_denoise(frame, mode, h=10):
    """Dispatch to the selected denoise mode: 'nlm', 'bilateral', or 'none'."""
    if mode == "nlm":
        return apply_denoise_nlm(frame, h=h)
    if mode == "bilateral":
        return apply_denoise_bilateral(frame)
    if mode == "none":
        return frame
    raise ValueError(f"Unknown denoise mode: {mode}")


def measure_brightness(frame):
    """Return the mean pixel intensity (0-255) of a frame, in grayscale."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return float(np.mean(gray))


def compute_gamma_for_target(current_brightness, target_brightness=TARGET_BRIGHTNESS):
    """
    Solve for the gamma exponent that moves a frame's mean brightness
    from `current_brightness` toward `target_brightness`.

    Gamma correction maps output = 255 * (input / 255) ** gamma. As an
    approximation, we assume the mean brightness itself follows the
    same power-law relationship:

        target / 255 = (current / 255) ** gamma

    which solves to:

        gamma = log(target / 255) / log(current / 255)

    This is a standard, simple heuristic for automatic gamma
    correction - not exact (real images aren't uniform, so the mean
    doesn't transform in perfect lock-step with the formula), but it
    reliably lands the corrected mean close to the target in practice.
    gamma < 1 brightens; gamma > 1 darkens.
    """
    current = max(current_brightness, 1.0) / 255.0  # avoid log(0) on near-black frames
    target = target_brightness / 255.0
    return math.log(target) / math.log(current)


def apply_gamma_correction(frame, gamma):
    """
    Apply gamma correction via a 256-entry lookup table (much faster
    than computing the power function per-pixel): output = 255 *
    (input / 255) ** gamma.

    Numerical safety: the LUT is built in float64, and explicitly
    clipped to [0, 255] before casting down to uint8 - without the
    clip, floating-point rounding at the extremes (e.g. 255.00000001)
    would wrap around under a raw uint8 cast instead of saturating,
    producing stray black/white pixels.
    """
    normalized = np.arange(256, dtype=np.float64) / 255.0
    lookup_table = np.clip((normalized ** gamma) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(frame, lookup_table)


def sample_video_brightness(capture, num_samples=20):
    """
    Sample `num_samples` frames evenly spaced through an already-open
    video capture and return their average brightness.

    This runs once, before the main processing loop, so the brightness
    tier and its parameters (clip limit, denoise strength) are fixed
    for the entire video rather than recomputed per frame - recomputing
    them per frame would cause visible flicker as CLAHE/gamma settings
    jumped around with local brightness fluctuations.

    The capture is left positioned back at frame 0 afterward, so the
    caller's main processing loop can read the video from the start
    regardless of this sampling pass.
    """
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        # Some containers/codecs don't report frame count reliably;
        # fall back to just sampling the first frame.
        sample_indices = [0]
    else:
        num_samples = min(num_samples, total_frames)
        sample_indices = [int(i * total_frames / num_samples) for i in range(num_samples)]

    brightness_values = []
    for index in sample_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        success, frame = capture.read()
        if success:
            brightness_values.append(measure_brightness(frame))

    # Reset for the real processing pass, which always reads from the start.
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    if not brightness_values:
        raise IOError("Could not sample any frames to measure input brightness.")

    return sum(brightness_values) / len(brightness_values)


def select_adaptive_params(brightness, tile_grid_size):
    """
    Choose CLAHE clip limit, denoise strength, and an optional gamma
    pre-boost based on measured input brightness. Brighter inputs need
    less correction (so a *higher* clip limit is safe without
    amplifying noise); very dark inputs are pre-brightened with gamma
    correction first, which needs a *lower* clip limit afterward (the
    gamma step already added most of the contrast) plus heavier
    denoising to clean up the noise the boost exposes.

    Tiers:
        < 15   near-black       -> gamma boost to ~TARGET_BRIGHTNESS, clip_limit=1.6, denoise_h=15
        15-40  very dark        -> moderate gamma boost,               clip_limit=1.4, denoise_h=15
        40-80  moderately dark  -> no gamma boost,                     clip_limit=1.8, denoise_h=10
        >= 80  reasonably lit   -> no gamma boost, mild CLAHE only,    clip_limit=2.0, denoise_h=5
    """
    if brightness < 15:
        tier = "near-black (<15)"
        gamma = compute_gamma_for_target(brightness)
        clip_limit = 1.6
        denoise_h = 15
    elif brightness < 40:
        tier = "very dark (15-40)"
        gamma = compute_gamma_for_target(brightness)
        clip_limit = 1.4
        denoise_h = 15
    elif brightness < 80:
        tier = "moderately dark (40-80)"
        gamma = None
        clip_limit = 1.8
        denoise_h = 10
    else:
        tier = "reasonably lit (>=80)"
        gamma = None
        clip_limit = 2.0
        denoise_h = 5

    return {
        "tier": tier,
        "measured_brightness": brightness,
        "gamma": gamma,
        "clip_limit": clip_limit,
        "tile_grid_size": tile_grid_size,
        "denoise_h": denoise_h,
    }


def process_frame(frame, method, params):
    """Dispatch a single frame through the selected enhancement method."""
    if method == "clahe":
        working_frame = frame
        if params.get("gamma") is not None:
            working_frame = apply_gamma_correction(working_frame, params["gamma"])

        enhanced = apply_clahe_lab(
            working_frame,
            clip_limit=params["clip_limit"],
            tile_grid_size=(params["tile_grid_size"], params["tile_grid_size"]),
        )
        enhanced = apply_denoise(enhanced, mode=params["denoise_mode"], h=params["denoise_h"])
        return enhanced

    if method == "retinex":
        return single_scale_retinex(frame, sigma=params["sigma"])

    if method == "zerodce":
        # No gamma pre-boost / white balance: Zero-DCE learns exposure
        # correction as part of the model itself, so those CLAHE-only
        # pre-processing stages don't apply here.
        enhanced = zerodce_enhance_frame(params["zerodce_model"], frame, params["zerodce_device"])
        enhanced = apply_denoise(enhanced, mode=params["denoise_mode"], h=params["denoise_h"])
        return enhanced

    raise ValueError(f"Unknown method: {method}")


def _format_param(value):
    """Compact string form for a parameter value used in output filenames."""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)


def build_output_path(input_path, method, params, auto):
    """
    Build the output video path from the input filename, method, and
    the actual resolved parameters used, so re-running with different
    settings for comparison produces distinct files instead of
    silently overwriting a previous run, e.g.:
        input_videos/clip1.mp4 -> output_videos/clip1_clahe_cl1.6_dh15_nlm_auto_smooth.mp4
        input_videos/clip1.mp4 -> output_videos/clip1_retinex_sigma80.mp4
        input_videos/clip1.mp4 -> output_videos/clip1_zerodce_bilateral_mps.mp4
        input_videos/clip1.mp4 -> output_videos/clip1_clahe_cl1.6_dh15_nlm_auto_smooth_tdpre_ns25.mp4

    denoise_mode is always included (bilateral/nlm/none change the
    output visibly and were previously silently overwriting each
    other's file). The temporal-smoothing state is only appended for
    --auto CLAHE runs where it's actually a meaningful axis of
    comparison (see params["temporal_smoothing_enabled"]) - two runs
    that only differ by --no-temporal-smoothing on a tier with no
    gamma boost produce identical output anyway, so they're expected
    to (and should) share a filename in that case.
    """
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output_videos")
    os.makedirs(output_dir, exist_ok=True)

    if method == "clahe":
        mode_tag = "auto" if auto else "manual"
        suffix = (
            f"cl{_format_param(params['clip_limit'])}_dh{_format_param(params['denoise_h'])}"
            f"_{params['denoise_mode']}_{mode_tag}"
        )
        if auto:
            suffix += "_smooth" if params.get("temporal_smoothing_enabled") else "_nosmooth"
    elif method == "zerodce":
        suffix = f"{params['denoise_mode']}_{params['inference_device']}"
    else:  # retinex
        suffix = f"sigma{_format_param(params['sigma'])}"

    # Applies to clahe/zerodce only - retinex + --temporal-denoise is
    # rejected earlier in enhance_video, so params["temporal_denoise"]
    # is never anything but "off" by the time retinex reaches here.
    if params.get("temporal_denoise", "off") != "off":
        suffix += f"_td{params['temporal_denoise']}_ns{_format_param(params['noise_sigma'])}"

    return os.path.join(output_dir, f"{base_name}_{method}_{suffix}.mp4")


def resolve_rotation(capture):
    """
    Configure `capture` to auto-rotate frames per the video's rotation/
    display-matrix metadata (CAP_PROP_ORIENTATION_META - e.g. iPhone
    portrait clips typically report 90 or 270), so portrait footage
    isn't written out sideways.

    Modern OpenCV (FFmpeg backend) rotates frames itself once
    CAP_PROP_ORIENTATION_AUTO is enabled, and also reports
    CAP_PROP_FRAME_WIDTH/HEIGHT already swapped for portrait clips - we
    turn that on explicitly here rather than relying on it defaulting
    on, since that's version/backend dependent (verified default-on for
    OpenCV 5.0.0 + FFmpeg on this project's dev machine, across 3 real
    portrait iPhone test clips: 90-degree rotation reported and applied
    correctly in all 3).

    As a defensive fallback for other OpenCV builds where that property
    is silently ignored, we peek at the actual first frame: if its
    shape doesn't match the reported dimensions, every subsequent frame
    is rotated manually with cv2.rotate() instead. Known limitation:
    this dimension-mismatch check can't detect a missed 180-degree
    rotation, since width and height are unchanged either way - that
    case isn't covered by test footage and isn't handled specially.

    Returns (width, height, manual_rotation_or_None, rotation_angle).
    """
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    rotation_angle = int(capture.get(cv2.CAP_PROP_ORIENTATION_META)) % 360

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    success, first_frame = capture.read()
    if not success or first_frame is None:
        raise IOError("Could not read the first frame to determine orientation.")
    frame_height, frame_width = first_frame.shape[:2]

    manual_rotation = None
    if (frame_width, frame_height) != (width, height):
        manual_rotation = ROTATE_MAP.get(rotation_angle)
        if manual_rotation is not None:
            rotated = cv2.rotate(first_frame, manual_rotation)
            height, width = rotated.shape[:2]
        else:
            width, height = frame_width, frame_height

    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return width, height, manual_rotation, rotation_angle


def resolve_fps(capture, max_fps):
    """
    Validate the source fps and work out frame-rate downsampling.

    Returns (source_fps, output_fps, keep_every_n):
      - source_fps: the input's fps, sanity-checked to be in (1, 240);
        falls back to 30.0 with a printed warning if not (some
        containers/codecs report garbage, e.g. 0 or thousands of fps).
      - keep_every_n: 1 if source_fps <= max_fps (no dropping needed),
        otherwise the stride at which source frames are kept so the
        effective rate doesn't exceed max_fps (e.g. a 120fps source
        with max_fps=30 keeps every 4th frame).
      - output_fps: source_fps / keep_every_n - the writer is opened at
        this rate (not source_fps and not max_fps) so that
        (frames_written / output_fps) still equals the original video's
        real-world duration, instead of playing back sped up or slowed
        down.
    """
    raw_fps = capture.get(cv2.CAP_PROP_FPS)
    if not (1 < raw_fps < 240):
        print(
            f"Warning: source reported fps={raw_fps!r}, outside the sane range (1, 240); "
            f"falling back to 30.0 fps.",
            file=sys.stderr,
        )
        source_fps = 30.0
    else:
        source_fps = raw_fps

    if source_fps > max_fps:
        keep_every_n = max(1, round(source_fps / max_fps))
    else:
        keep_every_n = 1

    output_fps = source_fps / keep_every_n
    return source_fps, output_fps, keep_every_n


def enhance_video(input_path, method, auto, temporal_smoothing, cli_params):
    """
    Read `input_path` frame by frame, apply the selected enhancement
    method, and write the result to output_videos/. The input file is
    only ever opened for reading (cv2.VideoCapture) — it is never
    written to.

    `cli_params` holds the manual/override values from the CLI
    (clip_limit, tile_grid_size, denoise_h, sigma, denoise_mode,
    max_fps, preview, weights). When method == "clahe" and `auto` is
    True, clip_limit/denoise_h/gamma are instead chosen automatically
    from the input's measured brightness (see select_adaptive_params)
    and the manual clip-limit/denoise-h values are ignored;
    tile_grid_size is always taken from cli_params either way. Retinex
    is unaffected by `auto`/`temporal_smoothing` and always uses
    cli_params. Zero-DCE is also unaffected by `auto`/gamma (it has no
    tier system - the trained model handles the full brightness range)
    but does still use cli_params["denoise_h"] and respects
    --denoise-mode/--weights.
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input video not found: {input_path}")

    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        raise IOError(f"Could not open input video: {input_path}")

    width, height, manual_rotation, rotation_angle = resolve_rotation(capture)
    source_fps, output_fps, keep_every_n = resolve_fps(capture, cli_params["max_fps"])
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    # Always write H.264 ("avc1") rather than copying the input's fourcc.
    # Some inputs (e.g. HEVC-encoded iPhone footage) report a codec tag
    # that QuickTime cannot play back when written into a new container,
    # so we standardize on H.264 for output compatibility instead.
    fourcc = cv2.VideoWriter_fourcc(*"avc1")

    resolution_pixels = width * height
    default_denoise_mode = "bilateral" if resolution_pixels > BILATERAL_DEFAULT_THRESHOLD_PIXELS else "nlm"
    denoise_mode = cli_params["denoise_mode"] or default_denoise_mode

    if method == "clahe" and auto:
        brightness = sample_video_brightness(capture, num_samples=20)
        params = select_adaptive_params(brightness, tile_grid_size=cli_params["tile_grid_size"])
        params["denoise_mode"] = denoise_mode
        gamma_str = "none" if params["gamma"] is None else f"{params['gamma']:.3f}"
        print(
            f"Auto brightness: {brightness:.2f} -> tier '{params['tier']}' "
            f"(clip_limit={params['clip_limit']}, denoise_h={params['denoise_h']}, "
            f"denoise_mode={denoise_mode}, gamma={gamma_str})"
        )
    elif method == "clahe":
        params = {
            "tier": "manual (--no-auto)",
            "measured_brightness": None,
            "gamma": None,
            "clip_limit": cli_params["clip_limit"],
            "tile_grid_size": cli_params["tile_grid_size"],
            "denoise_h": cli_params["denoise_h"],
            "denoise_mode": denoise_mode,
        }
        print(
            f"Auto brightness detection disabled - using manual parameters "
            f"(clip_limit={params['clip_limit']}, denoise_h={params['denoise_h']}, denoise_mode={denoise_mode})"
        )
    elif method == "retinex":
        params = {"sigma": cli_params["sigma"]}
    else:  # zerodce
        weights_path = cli_params["weights"]
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(
                f"Zero-DCE weights not found: {weights_path}. Train a DCE-Net checkpoint "
                f"and place its state_dict there, or pass --weights <path> to point elsewhere."
            )
        zerodce_device = zerodce_select_device()
        zerodce_model_instance = load_zerodce_model(weights_path, device=zerodce_device)
        weights_hash = sha256_of_file(weights_path)
        params = {
            "denoise_mode": denoise_mode,
            "denoise_h": cli_params["denoise_h"],
            # Kept only for process_frame's use; stripped before the
            # metadata JSON is written (a torch.nn.Module / torch.device
            # aren't JSON-serializable) - see the log_params filter below.
            "zerodce_model": zerodce_model_instance,
            "zerodce_device": zerodce_device,
            "weights_file": os.path.abspath(weights_path),
            "weights_sha256": weights_hash,
            "inference_device": str(zerodce_device),
        }
        print(
            f"Zero-DCE: loaded weights from {weights_path} (sha256={weights_hash[:12]}...) "
            f"on device={zerodce_device}, denoise_mode={denoise_mode}"
        )

    # --- Optional FastDVDnet temporal-denoise stage (independent of
    # --method - an additional stage, not a replacement for clahe/
    # zerodce's own logic above, which this block does not touch). ---
    temporal_denoise = cli_params["temporal_denoise"]
    if temporal_denoise != "off" and method == "retinex":
        raise ValueError("--temporal-denoise is only supported with --method clahe or zerodce, not retinex.")

    fastdvdnet_model = None
    fastdvdnet_device = None
    noise_sigma = cli_params["noise_sigma"]
    if temporal_denoise != "off":
        fastdvdnet_weights_path = cli_params["fastdvdnet_weights"]
        if not os.path.isfile(fastdvdnet_weights_path):
            raise FileNotFoundError(f"FastDVDnet weights not found: {fastdvdnet_weights_path}")
        # Same generic MPS/CPU heuristic used for Zero-DCE - FastDVDnet
        # has no special device requirements of its own.
        fastdvdnet_device = zerodce_select_device()
        fastdvdnet_model = load_fastdvdnet_model(fastdvdnet_weights_path, device=fastdvdnet_device)
        fastdvdnet_weights_hash = sha256_of_file(fastdvdnet_weights_path)
        print(
            f"FastDVDnet temporal denoise ({temporal_denoise}): loaded weights from "
            f"{fastdvdnet_weights_path} (sha256={fastdvdnet_weights_hash[:12]}...) "
            f"on device={fastdvdnet_device}, noise_sigma={noise_sigma}"
        )
        params["fastdvdnet_weights_file"] = os.path.abspath(fastdvdnet_weights_path)
        params["fastdvdnet_weights_sha256"] = fastdvdnet_weights_hash
        params["fastdvdnet_device"] = str(fastdvdnet_device)
        params["noise_sigma"] = noise_sigma
    params["temporal_denoise"] = temporal_denoise

    temporal_gamma_enabled = method == "clahe" and auto and temporal_smoothing and params.get("gamma") is not None
    ema_brightness = params.get("measured_brightness")

    preview_limit = cli_params.get("preview")

    # Diagnostics recorded for the report/metadata log, not used by
    # process_frame itself.
    params["rotation_angle"] = rotation_angle
    params["manual_rotation_applied"] = manual_rotation is not None
    params["source_fps"] = source_fps
    params["output_fps"] = output_fps
    params["max_fps"] = cli_params["max_fps"]
    params["frame_drop_keep_every_n"] = keep_every_n
    params["preview_limit"] = preview_limit
    params["temporal_smoothing_enabled"] = temporal_gamma_enabled

    output_path = build_output_path(input_path, method, params, auto)
    writer = cv2.VideoWriter(output_path, fourcc, output_fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise IOError(f"Could not open video writer for: {output_path}")

    # Temporal-denoise buffers. FastDVDnet needs a 5-frame window
    # centered on the frame it denoises, so its output necessarily lags
    # the raw frame reader by 2 frames - see FrameBuffer/denoise_frame
    # in fastdvdnet_infer.py. Only allocated when actually needed.
    pixel_buffer = FrameBuffer() if temporal_denoise != "off" else None
    # "pre" mode denoises before --method's enhancement runs, so each
    # buffered raw frame's own frame_params (which may carry a
    # per-frame EMA gamma - see temporal_gamma_enabled above) has to
    # travel alongside it and get applied once that frame re-emerges
    # from the buffer, 2 frames later - not the frame_params in effect
    # when it emerges. A second FrameBuffer, pushed/popped in lockstep
    # with pixel_buffer, carries exactly that.
    params_buffer = FrameBuffer() if temporal_denoise == "pre" else None
    last_frame_for_padding = None
    last_frame_params_for_padding = None

    frame_index = 0
    written_index = 0
    start_time = time.time()

    def emit(output_frame):
        nonlocal written_index
        writer.write(output_frame)
        written_index += 1
        # Progress feedback: current source frame / total frames.
        if total_frames > 0:
            print(f"\rProcessing frame {frame_index}/{total_frames} (written {written_index})", end="", flush=True)
        else:
            # Some containers don't report frame count reliably.
            print(f"\rProcessing frame {frame_index} (written {written_index})", end="", flush=True)

    try:
        while True:
            if preview_limit is not None and written_index >= preview_limit:
                break

            success, frame = capture.read()
            if not success:
                break
            frame_index += 1

            # Frame-rate downsampling: only keep every Nth source frame
            # so effective output fps doesn't exceed --max-fps.
            if (frame_index - 1) % keep_every_n != 0:
                continue

            if manual_rotation is not None:
                frame = cv2.rotate(frame, manual_rotation)

            if temporal_gamma_enabled:
                # Use an EMA of recent frames' brightness (not this
                # frame's raw brightness) so a brief, localized spike
                # doesn't cause a visible brightness pulse - only a
                # sustained change gradually shifts the correction.
                raw_brightness = measure_brightness(frame)
                ema_brightness = (
                    TEMPORAL_SMOOTHING_ALPHA * raw_brightness + (1 - TEMPORAL_SMOOTHING_ALPHA) * ema_brightness
                )
                frame_params = dict(params)
                frame_params["gamma"] = compute_gamma_for_target(ema_brightness, TARGET_BRIGHTNESS)
            else:
                frame_params = params

            if temporal_denoise == "off":
                emit(process_frame(frame, method, frame_params))

            elif temporal_denoise == "pre":
                last_frame_for_padding = frame
                last_frame_params_for_padding = frame_params
                pixel_buffer.push(frame)
                params_buffer.push(frame_params)
                if pixel_buffer.ready():
                    denoised_frame = fastdvdnet_denoise_frame(fastdvdnet_model, pixel_buffer, fastdvdnet_device, noise_sigma)
                    center_params = params_buffer.center_frame()
                    pixel_buffer.pop()
                    params_buffer.pop()
                    emit(process_frame(denoised_frame, method, center_params))

            else:  # "post"
                enhanced_frame = process_frame(frame, method, frame_params)
                last_frame_for_padding = enhanced_frame
                pixel_buffer.push(enhanced_frame)
                if pixel_buffer.ready():
                    denoised_frame = fastdvdnet_denoise_frame(fastdvdnet_model, pixel_buffer, fastdvdnet_device, noise_sigma)
                    pixel_buffer.pop()
                    emit(denoised_frame)

        # End of the raw-frame stream (natural EOF, or an early stop
        # from --preview). The last CENTER_OFFSET frames pushed into a
        # temporal-denoise buffer still have pending output - flush by
        # repeat-pushing the last frame (and, in "pre" mode, its
        # frame_params) exactly CENTER_OFFSET more times, using the
        # same push/ready/pop sequence as every other frame so the same
        # windowing logic produces their repeat-padded outputs too.
        if temporal_denoise != "off" and last_frame_for_padding is not None:
            for _ in range(FrameBuffer.CENTER_OFFSET):
                if preview_limit is not None and written_index >= preview_limit:
                    break
                pixel_buffer.push(last_frame_for_padding)
                if temporal_denoise == "pre":
                    params_buffer.push(last_frame_params_for_padding)
                if pixel_buffer.ready():
                    denoised_frame = fastdvdnet_denoise_frame(fastdvdnet_model, pixel_buffer, fastdvdnet_device, noise_sigma)
                    pixel_buffer.pop()
                    if temporal_denoise == "pre":
                        center_params = params_buffer.center_frame()
                        params_buffer.pop()
                        emit(process_frame(denoised_frame, method, center_params))
                    else:
                        emit(denoised_frame)

        print()  # move to a new line after the progress bar finishes
    finally:
        capture.release()
        writer.release()

    elapsed_seconds = time.time() - start_time
    avg_fps_processed = written_index / elapsed_seconds if elapsed_seconds > 0 else 0.0
    device_parts = []
    if method == "zerodce":
        device_parts.append(f"ZeroDCE={params['inference_device']}")
    if temporal_denoise != "off":
        device_parts.append(f"FastDVDnet={params['fastdvdnet_device']}")
    device_note = f" | Device: {', '.join(device_parts)}" if device_parts else ""
    print(
        f"Elapsed: {elapsed_seconds:.2f}s | Frames written: {written_index} | "
        f"Avg processing speed: {avg_fps_processed:.2f} fps{device_note}"
    )
    params["elapsed_seconds"] = elapsed_seconds
    params["frames_written"] = written_index

    # torch.nn.Module / torch.device objects (only present for
    # method == "zerodce") aren't JSON-serializable - exclude them from
    # the logged copy. No-op for clahe/retinex, which never set these
    # keys. (FastDVDnet's model/device are plain local variables here,
    # never stored in params, so there's nothing to strip for them.)
    log_params = {k: v for k, v in params.items() if k not in ("zerodce_model", "zerodce_device")}
    log_path = write_metadata_log(output_path, input_path, method, log_params)
    return output_path, log_path


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Tier 1 low-light CCTV video enhancement (CLAHE or Retinex)."
    )
    parser.add_argument(
        "--input", required=True, help="Path to the input video, e.g. input_videos/clip1.mp4"
    )
    parser.add_argument(
        "--method",
        default="clahe",
        choices=["clahe", "retinex", "zerodce"],
        help="Enhancement method to apply (default: clahe).",
    )

    parser.add_argument(
        "--auto",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Automatically choose CLAHE clip-limit, denoise strength, and gamma "
            "pre-boost based on the input's measured brightness (default: enabled). "
            "Pass --no-auto to use the manual --clip-limit/--denoise-h values instead."
        ),
    )
    parser.add_argument(
        "--no-temporal-smoothing",
        action="store_true",
        help=(
            "Disable EMA-based temporal smoothing of the per-frame gamma boost "
            "(only relevant in --auto mode on near-black/very-dark tiers). Use "
            "this to A/B-compare against smoothing enabled (the default)."
        ),
    )

    # CLAHE parameters (manual overrides - only used when --no-auto is passed)
    parser.add_argument(
        "--clip-limit",
        type=float,
        default=1.2,
        help="CLAHE clip limit, used only with --no-auto (default: 1.2, tuned and validated on real low-light footage).",
    )
    parser.add_argument(
        "--tile-grid-size",
        type=int,
        default=16,
        help="CLAHE tile grid size, e.g. 16 for 16x16. Used in both auto and manual mode (default: 16, tuned and validated on real low-light footage).",
    )
    parser.add_argument(
        "--denoise-h",
        type=float,
        default=18,
        help="Non-Local Means filter strength for luminance, used only with --no-auto (default: 18, tuned and validated on real low-light footage).",
    )
    parser.add_argument(
        "--denoise-mode",
        default=None,
        choices=["nlm", "bilateral", "none"],
        help=(
            "Denoising algorithm: 'nlm' (best quality, slow), 'bilateral' (much "
            "faster), or 'none'. Default: chosen automatically from resolution - "
            "'bilateral' above 720p, 'nlm' at or below 720p."
        ),
    )

    # Retinex parameters
    parser.add_argument(
        "--sigma", type=float, default=80, help="Gaussian blur sigma for Single-Scale Retinex (default: 80)."
    )

    # Zero-DCE parameters
    parser.add_argument(
        "--weights",
        default="models/zerodce_weights.pth",
        help="Path to trained Zero-DCE weights (.pth state_dict), used only with --method zerodce.",
    )

    # FastDVDnet temporal-denoise parameters (an additional stage, on
    # top of --method clahe or zerodce - not a replacement for either)
    parser.add_argument(
        "--temporal-denoise",
        default="off",
        choices=["off", "pre", "post"],
        help=(
            "Add a FastDVDnet video-denoising stage: 'pre' (before --method's "
            "enhancement) or 'post' (after). Default: off. Only supported with "
            "--method clahe/zerodce, not retinex."
        ),
    )
    parser.add_argument(
        "--fastdvdnet-weights",
        default="models/fastdvdnet_clipped_noise.pth",
        help=(
            "Path to trained FastDVDnet weights (.pth state_dict), used only "
            "with --temporal-denoise pre/post. Default is the clipped-AWGN "
            "checkpoint (models/fastdvdnet_clipped_noise.pth), a closer match "
            "to real sensor noise than the standard-AWGN one "
            "(models/fastdvdnet_standard.pth) since it can't go negative."
        ),
    )
    parser.add_argument(
        "--noise-sigma",
        type=float,
        default=25.0,
        help=(
            "Noise standard deviation estimate for FastDVDnet, 0-255 scale "
            "(default: 25; the model was trained for 5-55). Used only with "
            "--temporal-denoise pre/post."
        ),
    )

    # Input handling / performance
    parser.add_argument(
        "--max-fps",
        type=float,
        default=30.0,
        help="Drop source frames so effective fps doesn't exceed this (default: 30). Playback timing is preserved.",
    )
    parser.add_argument(
        "--preview",
        nargs="?",
        type=int,
        const=60,
        default=None,
        help="Process only the first N frames (default 60 if flag given with no value), for quick parameter testing.",
    )

    return parser


def main():
    args = build_arg_parser().parse_args()

    cli_params = {
        "clip_limit": args.clip_limit,
        "tile_grid_size": args.tile_grid_size,
        "denoise_h": args.denoise_h,
        "denoise_mode": args.denoise_mode,
        "sigma": args.sigma,
        "max_fps": args.max_fps,
        "preview": args.preview,
        "weights": args.weights,
        "temporal_denoise": args.temporal_denoise,
        "fastdvdnet_weights": args.fastdvdnet_weights,
        "noise_sigma": args.noise_sigma,
    }
    temporal_smoothing = not args.no_temporal_smoothing

    try:
        output_path, log_path = enhance_video(args.input, args.method, args.auto, temporal_smoothing, cli_params)
    except (FileNotFoundError, IOError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Enhanced video written to: {output_path}")
    print(f"Metadata log written to:   {log_path}")


if __name__ == "__main__":
    main()
