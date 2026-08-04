"""
utils.py
--------
Helper functions shared by the enhancement pipeline:
  - SHA-256 hashing of video files (used to prove the input was not
    tampered with, and to fingerprint outputs for the report/chain of
    custody section).
  - JSON metadata logging (timestamp, method, parameters, library
    versions) written next to each processed output video.
"""

import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import cv2
import numpy as np
import torch


def sha256_of_file(file_path, chunk_size=8192):
    """
    Compute the SHA-256 hash of a file without loading it fully into memory.

    Reading in fixed-size chunks keeps memory usage constant even for
    large video files, since we feed each chunk into the hasher
    incrementally instead of reading the whole file at once.
    """
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_metadata_log(output_video_path, input_video_path, method, parameters):
    """
    Write a JSON metadata log next to the output video.

    The log records:
      - the SHA-256 hash of the ORIGINAL input file (proves which source
        video was used, without needing to keep re-reading it)
      - the SHA-256 hash of the generated output file
      - the timestamp the processing finished
      - the enhancement method and its parameters (including, for
        --auto CLAHE runs, the detected brightness tier)
      - the versions of the key libraries used, so results can be
        reproduced/explained later even if the environment changes

    The log file is saved as "<output_video_name>.json" alongside the
    output video, e.g. output_videos/clip1_clahe.mp4.json
    """
    input_hash = sha256_of_file(input_video_path)
    output_hash = sha256_of_file(output_video_path)

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": method,
        "parameters": parameters,
        "input_file": os.path.abspath(input_video_path),
        "input_sha256": input_hash,
        "output_file": os.path.abspath(output_video_path),
        "output_sha256": output_hash,
        "library_versions": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
    }

    log_path = output_video_path + ".json"
    with open(log_path, "w") as f:
        json.dump(metadata, f, indent=4)

    return log_path
