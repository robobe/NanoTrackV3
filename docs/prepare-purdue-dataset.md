# Prepare the Purdue dataset

`nanotrack-evaluate` uses the Purdue **Multi-Target Detection and Tracking from a Single Camera in Unmanned Aerial Vehicles** dataset. The two archives are **Videos** (`Videos.zip`, about 2 GB) and **Updated Annotations** (`Video_Annotation-v2.zip`). [Authors’ dataset page](https://charlesbouman.org/UAV_Dataset/)

## Download and prepare

Run this command from the NanoTrackV3 repository root:

```sh
uv run --locked python scripts/prepare_purdue.py
```

The script keeps existing clips and annotations, uses either archive already in `~/Downloads`, and downloads any archive needed to fill in missing files. You can rerun it after an interrupted setup. It extracts the 50 videos and matching refined annotation files.

## Manual extraction

If you downloaded both archives to `~/Downloads`, run these commands from the repository root:

```sh
unzip -n ~/Downloads/Videos.zip 'Videos/Clip_*.mov'
unzip -n ~/Downloads/Video_Annotation-v2.zip 'Video_Annotation-v2/refined_gt/Clip_*_refined.txt'
```

The evaluator searches recursively in both directories and matches files by clip number. A minimal setup for clip 1 looks like this:

```text
NanoTrackV3/
├── Videos/
│   └── Clip_1.mov
└── Video_Annotation-v2/
    └── refined_gt/
        └── Clip_1_refined.txt
```

Each video in the video directory needs a matching `_refined.txt` file, even when you select a single clip. Keep one video and one annotation file per clip number. The evaluator uses the object IDs in the refined annotations to initialize and score tracks.

## Check the setup

Run a short headless evaluation from the repository root:

```sh
uv sync --locked
uv run --group dev nanotrack-evaluate --clips 1 --headless --max-frames 100
```

Check `summary.json` in the timestamped directory printed after `Results:`. To watch playback, run `uv run --group dev nanotrack-evaluate --clips 1` or choose **Run nanotrack-evaluate** in VS Code’s **Tasks: Run Task** menu.

If you keep the files outside the repository, pass both directories explicitly:

```sh
uv run --group dev nanotrack-evaluate --videos /path/to/Videos --annotations /path/to/Video_Annotation-v2 --clips 1
```


## Reference
- [dataset](https://charlesbouman.org/UAV_Dataset/)q