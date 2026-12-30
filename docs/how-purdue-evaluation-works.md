# How Purdue evaluation works

`nanotrack-evaluate` pairs each video with its refined ground-truth annotations by clip number. It decodes frames in order and looks up annotations by their one-based frame number. Each annotated object ID gets its own tracker state. All targets share the ONNX inference engine, and each clip starts with fresh target state.

**Evaluation compensates for camera motion by default.** The stabilizer estimates a current-to-previous homography once per frame pair. NanoTrack uses the inverse homography to move the search center into the current frame, then takes an axis-aligned crop there. Display and scoring use original frame coordinates. Use `--no-stabilize` for an uncompensated baseline. Clip summaries report whether compensation was enabled and the mean estimation time per frame.

## Evaluation pipeline

```mermaid
flowchart LR
    V["Video clip"] --> D["Decode frames in order"]
    A["Refined annotations"] --> G["Ground truth by frame and target ID"]
    D --> T["Seed new IDs and update active trackers"]
    G -->|"Seed new IDs"| T
    T -->|"Predicted boxes and IDs"| M["Score matched boxes"]
    G -->|"Reference boxes"| M
    M --> O["Per-clip and combined JSON summaries"]
    T --> P["Optional overlays and video"]
    G --> P
    D -->|"Frame copy for drawing"| P
```

The first usable annotation for each target seeds its template and bounding box. On subsequent frames, the tracker predicts from the image and its saved state. Targets continue updating through annotation gaps by default. When an annotation reappears, scoring resumes against the same target ID. For details on how the search crop moves, see [How NanoTrack V3 tracks an object](how-nanotrack-works.md).

## Per-frame sequence

```mermaid
sequenceDiagram
    participant E as Evaluator
    participant V as Video reader
    participant G as Refined annotations
    participant T as Target tracker

    loop Each decoded frame
        E->>V: Read next original frame
        V-->>E: Frame
        E->>G: Look up annotations for this frame
        G-->>E: Reference boxes keyed by target ID
        loop Each target to process
            alt New ID with a usable reference box
                E->>T: Initialize from frame and reference box
            else Existing ID
                E->>T: Update from original frame and prior state
                T-->>E: Predicted box and confidence
                opt Matching annotation exists
                    E->>E: Measure IoU and center error
                    opt Ground-truth recovery enabled and failure threshold reached
                        E->>T: Reinitialize from reference box for the next frame
                    end
                end
            end
        end
        opt Show or save annotated video
            E->>E: Draw overlays and zoom on a copy of the frame
        end
    end
    E->>E: Write clip and run summaries
```

## Metrics and evaluation options

- **IoU** is the overlap area divided by the union area of the predicted and reference boxes. The summary reports its mean and the fraction of scored predictions with IoU of at least 0.5.
- **Center error** is the distance between box centers in original frame pixels. A frame contributes to both accuracy metrics when it has a prediction and a matching annotation for the same ID after initialization.
- **Tracking FPS** measures time spent running the tracking step. **Loop FPS** also includes decode, scoring, and any enabled display or file output.
- **`--gt-reset`** enables ground-truth-assisted recovery. When consecutive annotated failures reach the configured patience, the evaluator restores the reference box and template for the next frame. The failed prediction still counts in that frame's metrics.
- **`--annotated-only`** uses annotation availability to schedule updates. It skips updates for known IDs while their annotations are absent, then resumes from saved state when they return.

Run a short baseline from the repository root after [preparing the dataset](prepare-purdue-dataset.md):

```sh
uv run --group dev nanotrack-evaluate --clips 1 --headless --max-frames 100 --save-tracks
```

Under the timestamped `evaluation_output/` folder, `Clip_1_summary.json` contains metrics for clip 1 and its targets, `summary.json` collects the clip summaries, and `Clip_1_tracking.jsonl` contains per-frame records when `--save-tracks` is enabled.

See the [evaluation implementation](../tools/src/nanotrack_tools/evaluate_purdue.py).
