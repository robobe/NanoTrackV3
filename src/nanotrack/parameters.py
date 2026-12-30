"""Runtime configuration for the tracker and its command-line tools."""

from pathlib import Path

# Bundled models and tensor geometry
MODELS = Path(__file__).resolve().parent / "models"  # Directory of packaged ONNX assets.
BACKBONE_PATH = MODELS / "nanotrack_backbone_sim.onnx"  # Feature extractor weights.
HEAD_PATH = MODELS / "nanotrack_head_sim.onnx"  # Matching and box regression weights.
TEMPLATE_SIZE = 127  # Square template input side in pixels.
SEARCH_SIZE = 255  # Square search input side in pixels.
TEMPLATE_FEATURE_SIZE = 8  # Template feature map side.
SEARCH_FEATURE_SIZE = 16  # Search feature map side.
FEATURE_CHANNELS = 96  # Number of channels in a backbone feature map.
IMAGE_CHANNELS = 3  # Number of BGR input channels.
TEMPLATE_INPUT_SHAPE = (1, IMAGE_CHANNELS, TEMPLATE_SIZE, TEMPLATE_SIZE)  # NCHW template input.
SEARCH_INPUT_SHAPE = (1, IMAGE_CHANNELS, SEARCH_SIZE, SEARCH_SIZE)  # NCHW search input.
TEMPLATE_FEATURE_SHAPE = (1, FEATURE_CHANNELS, TEMPLATE_FEATURE_SIZE, TEMPLATE_FEATURE_SIZE)  # Template feature tensor.
SEARCH_FEATURE_SHAPE = (1, FEATURE_CHANNELS, SEARCH_FEATURE_SIZE, SEARCH_FEATURE_SIZE)  # Search feature tensor.
SCORE_SIZE = 15  # Side of the head's candidate grid.
STRIDE = 16  # Spacing between candidates in search-input pixels.
CLASSIFICATION_SHAPE = (1, 2, SCORE_SIZE, SCORE_SIZE)  # Batch, class logits, height, width.
REGRESSION_SHAPE = (1, 4, SCORE_SIZE, SCORE_SIZE)  # Batch, box distances, height, width.

# Tracking and template updates
CONTEXT = 0.5  # Context margin relative to the sum of box width and height.
PENALTY_CONTEXT = 0.5  # Padding used to compare box scales when ranking candidates.
PENALTY_K = 0.138  # Strength of the size and aspect-ratio change penalty.
WINDOW_INFLUENCE = 0.455  # Weight of the Hann window in candidate ranking.
LR = 0.348  # Base weight of the predicted size in box smoothing.
MIN_FRAME_SIDE = 10  # Smallest supported frame dimension in pixels.
MIN_TARGET_SIDE = 10  # Minimum predicted box side in pixels.
CONFIDENCE_THRESHOLD = 0.0  # Minimum score required for a successful update.
AUTO_UPDATE_TEMPLATE = False  # Refresh the template after each update when enabled.
TEMPLATE_FC_HZ = 0.0  # Default library template cutoff in Hz, with zero bypassing filtering.
CLI_TEMPLATE_FC_HZ = 2.0  # Template cutoff used by both command-line apps.
TEMPLATE_FC_STEP_HZ = 0.5  # Cutoff increment for the interactive controls.
DEBUG = False  # Retain template and search images for inspection when enabled.

# ONNX Runtime
CPU_PROVIDER = "CPUExecutionProvider"  # CPU inference provider and default provider.
CUDA_PROVIDER = "CUDAExecutionProvider"  # NVIDIA CUDA inference provider.
TENSORRT_PROVIDER = "TensorrtExecutionProvider"  # NVIDIA TensorRT inference provider.
ORT_THREADS = 1  # Default intra-op thread count, with zero deferring to ONNX Runtime.
CUDA_GRAPHS = False  # Capture and replay a CUDA graph when enabled.

# Camera-motion compensation
STABILIZE = True  # Estimate background motion and shift the search center by default.
MOTION_MAX_SIDE = 640  # Longest side of the image used for motion estimation, in pixels.
MOTION_MAX_CORNERS = 250  # Maximum background features tracked per frame pair.
MOTION_CORNER_REFRESH_INTERVAL = 3  # Detect new corners at least this often, in frame pairs.
MOTION_MIN_CACHED_CORNERS = 80  # Refresh early if fewer background corners remain.
MOTION_CORNER_QUALITY = 0.01  # Minimum corner quality relative to the strongest corner.
MOTION_CORNER_SPACING = 7  # Minimum separation between corners in working pixels.
MOTION_FLOW_WINDOW = (15, 15)  # Optical flow neighborhood in working pixels.
MOTION_FLOW_MAX_LEVEL = 2  # Highest pyramid level used for optical flow.
MOTION_FLOW_ITERATIONS = 12  # Maximum iterations in each optical flow solve.
MOTION_FLOW_EPSILON = 0.03  # Optical flow convergence tolerance in working pixels.
MOTION_RANSAC_THRESHOLD = 2  # Maximum reprojection error for an inlier, in working pixels.
MOTION_RANSAC_ITERATIONS = 300  # Maximum homography fitting iterations.
MOTION_MIN_INLIERS = 12  # Minimum valid tracks and minimum accepted model inliers.
MOTION_MIN_INLIER_FRACTION = 0.5  # Minimum fraction of valid tracks supporting the fit.
MOTION_DETERMINANT_EPSILON = 1e-9  # Reject fitted homographies with smaller determinants.
MOTION_DEPTH_EPSILON = 1e-9  # Reject projected centers with near-zero homogeneous depth.

# Video input and recording
DEFAULT_SOURCE = "0"  # Camera index used when the app has no source argument.
PREFETCH_FRAMES = 2  # Maximum decoded video frames waiting in the queue.
PREFETCH_PUT_TIMEOUT = 0.1  # Queue wait in seconds before checking for shutdown.
HEADLESS = False  # Disable preview windows when enabled.
RECORD_ENABLED = False  # Record from the start when enabled.
MAX_FRAMES = 0  # Frame limit, with zero playing the full video.
RECORD_DIR = "recordings"  # Default parent directory for recorded sessions.
RECORD_FALLBACK_FPS = 30.0  # Recording rate when the source does not report a usable FPS.
VIDEO_CODEC = "MJPG"  # FourCC for annotated AVI outputs.
RECORD_LOG_FLUSH_FRAMES = 30  # Number of recorded frames between log flushes.
RECORD_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"  # Timestamp format for recording folders.
RECORD_SUFFIX_LENGTH = 8  # Random hexadecimal characters used to distinguish recording folders.

# Evaluation
EVALUATION_VIDEOS_DIR = "Videos"  # Default directory containing input clips.
EVALUATION_ANNOTATIONS_DIR = "Video_Annotation-v2"  # Default directory containing annotations.
EVALUATION_OUTPUT_DIR = "evaluation_output"  # Parent of timestamped evaluation runs.
EVALUATION_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S_%f"  # Timestamp format for evaluation runs.
EVALUATION_CLIPS = "all"  # Default clip selection.
EVALUATION_FAST = False  # Disable FPS pacing in the evaluation window when enabled.
EVALUATION_ZOOM = True  # Show the ground-truth-centered evaluation inset.
EVALUATION_GT_RESET = False  # Enable ground-truth-assisted reseeding when tracking fails.
EVALUATION_RESET_ERROR_PX = None  # Optional center-error threshold for reseeding.
EVALUATION_ANNOTATED_ONLY = False  # Skip updates on frames without target annotations when enabled.
EVALUATION_SAVE_VIDEO = False  # Save annotated evaluation video when enabled.
EVALUATION_SAVE_TRACKS = False  # Save frame-by-frame evaluation tracks when enabled.
EVALUATION_RESET_IOU = 0.1  # IoU below which a ground-truth-assisted update is considered bad.
EVALUATION_RESET_PATIENCE = 3  # Consecutive bad annotated frames required before reset.
EVALUATION_SUCCESS_IOU = 0.5  # IoU threshold for the reported success fraction.

# Display and playback
LIVE_FAST = False  # Skip source FPS pacing in the tracking preview when enabled.
TRAIL_LENGTH = 60  # Number of recent target centers retained for drawing.
DISPLAY_WIDTH = 1280  # Maximum width of the evaluation window in pixels.
LIVE_COLORS = ((0, 255, 0), (255, 180, 0), (0, 140, 255),
               (255, 0, 255), (0, 255, 255), (255, 160, 160))  # Live target palette in BGR order.
EVALUATION_COLORS = ((0, 255, 0), (255, 100, 255),
                     (0, 170, 255), (255, 160, 80))  # Evaluation target palette in BGR order.
EVALUATION_ZOOM_SOURCE = 120  # Source side of the evaluation inset in pixels.
EVALUATION_ZOOM_SIZE = 360  # Displayed side of the evaluation inset in pixels.
STATUS_COLOR = (0, 255, 0)  # Live status and label text in BGR order.
FAILURE_COLOR = (0, 0, 255)  # Failed tracks and recording indicator in BGR order.
EVALUATION_TRUTH_COLOR = (255, 255, 0)  # Ground-truth boxes and inset label in BGR order.
TEMPLATE_ENABLED_COLOR = (0, 165, 255)  # Highlight for enabled template refresh or assisted reset.
INACTIVE_STATUS_COLOR = (220, 220, 220)  # Neutral overlay text in BGR order.
EVALUATION_PAUSE_POLL_MS = 30  # Wait interval for keys while evaluation is paused.
FPS_UPDATE_WEIGHT = 0.1  # Weight of the newest FPS reading in the live overlay.
