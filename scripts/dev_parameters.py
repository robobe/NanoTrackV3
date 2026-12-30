"""Configuration for model preparation, dataset setup, and benchmarks."""

# Dataset and model preparation
PURDUE_VIDEO_URL = "https://www.datadepot.rcac.purdue.edu/bouman/data/uav/Videos.zip"  # Video archive.
PURDUE_ANNOTATION_URL = "https://charlesbouman.org/UAV_Dataset/Video_Annotation-v2.zip"  # Refined labels archive.
PURDUE_VIDEO_NAME = "Clip_{}.mov"  # Video filename pattern, indexed by clip number.
PURDUE_ANNOTATION_NAME = "Clip_{}_refined.txt"  # Annotation filename pattern, indexed by clip number.
PURDUE_CLIP_COUNT = 50  # Number of videos and annotation files in each archive.
PURDUE_DOWNLOAD_TIMEOUT = 60  # Timeout in seconds for an archive download.
UPSTREAM_MODEL_COMMIT = "248663fde6bf7c40190cf10ee396d5662919ecd3"  # Pinned weight revision.
UPSTREAM_MODEL_URL = (  # Base URL for the original ONNX weights.
    f"https://raw.githubusercontent.com/HonglinChu/SiamTrackers/{UPSTREAM_MODEL_COMMIT}/NanoTrack/models/nanotrackv3"
)
MODEL_PREPARATION_SEED = 42  # Seed for deterministic model comparison inputs.
MODEL_VALIDATION_RTOL = 1e-4  # Relative tolerance when comparing prepared model outputs.
MODEL_VALIDATION_ATOL = 1e-4  # Absolute tolerance when comparing prepared model outputs.

# Car1 benchmark
CAR1_VIDEO = "data/car1_10hz.mp4"  # Repository-relative path to the benchmark clip.
CAR1_ANNOTATIONS = "data/car1_10hz_annotations.csv"  # Repository-relative path to reference boxes.
