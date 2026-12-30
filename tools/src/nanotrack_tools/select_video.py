"""Pick a video and draw its initial bounding box before tracking."""

import argparse
from pathlib import Path

import cv2
import yaml

from nanotrack import parameters as params

from .main import run_tracking, tracking_parser, validate_tracking_options


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ValueError("config keys must be strings")
            if key in keys:
                raise ValueError(f"duplicate config key: {key}")
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def _load_options(path):
    config = yaml.load(path.read_text(encoding="utf-8"), Loader=_ConfigLoader)
    if not isinstance(config, dict):
        raise ValueError("expected a YAML mapping")
    options = tracking_parser().parse_args([])
    options.headless = False
    defaults = vars(options)
    reserved = {"source", "bbox", "headless", "no_stabilize"}
    for key, value in config.items():
        if key == "stabilize":
            if type(value) is not bool:
                raise ValueError("stabilize must be a boolean")
            options.no_stabilize = not value
            continue
        if key in reserved or key not in defaults:
            raise ValueError(f"unknown config key: {key}")
        if key == "providers":
            if not isinstance(value, list) or not value or not all(
                    isinstance(name, str) and name.strip() for name in value):
                raise ValueError("providers must be a nonempty list of provider names")
        elif key in {"template_fc", "record_fps"}:
            if not (key == "record_fps" and value is None) and type(value) not in (int, float):
                raise ValueError(f"{key} must be a number")
        elif type(value) is not type(defaults[key]) or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"{key} must be a {type(defaults[key]).__name__}")
        setattr(options, key, value)
    if options.threads < 0 or options.max_frames < 0:
        raise ValueError("threads and max_frames must be nonnegative")
    if options.cuda_graphs and options.providers[0] != params.CUDA_PROVIDER:
        raise ValueError("cuda_graphs requires CUDAExecutionProvider first")
    return options


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="path to the YAML config")
    config = parser.parse_args(argv).config
    try:
        options = _load_options(config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(f"{config}: {exc}")
    validate_tracking_options(options, parser)
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        path = filedialog.askopenfilename(parent=root, title="Select a video")
    finally:
        root.destroy()
    if not path:
        return

    capture = cv2.VideoCapture(path)
    try:
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise SystemExit(f"Cannot read the first frame of {path}")

    window = "Draw initial box | Enter confirms | Esc cancels"
    try:
        bbox = cv2.selectROI(window, frame, showCrosshair=True, fromCenter=False)
    finally:
        cv2.destroyAllWindows()
    if bbox[2] > 0 and bbox[3] > 0:
        options.source = path
        options.bbox = [bbox]
        run_tracking(options)


if __name__ == "__main__":
    main()
