"""Pick a video and draw its initial bounding box before tracking."""

import cv2

from .main import main as track


def main():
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
        track(["--source", path, "--bbox", *map(str, bbox)])


if __name__ == "__main__":
    main()
