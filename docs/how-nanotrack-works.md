# How NanoTrack V3 tracks an object

NanoTrack V3 tracks the object inside a supplied bounding box. The first frame provides an appearance template. On each later frame, the network compares that template with a larger search crop centered at the previous prediction. The newly predicted center and size determine where to search on the following frame.

## Network data flow

Both crops use the same MobileNetV3 backbone weights. The ONNX head compares their feature maps using pixelwise and depthwise cross-correlation. Its classification branch predicts foreground and background logits, and its box branch predicts four distances for each location on a 15 × 15 grid.

```mermaid
flowchart LR
    A["Seed frame + bounding box"] --> T["Template crop<br/>127 × 127"]
    B["Current frame + previous box"] --> S["Search crop<br/>255 × 255"]
    T --> TB["Backbone<br/>96 × 8 × 8 features"]
    S --> SB["Backbone<br/>96 × 16 × 16 features"]
    TB --> Z["Cached template features"]
    Z --> H["Correlation head"]
    SB --> H
    H --> D["Decode and rank<br/>225 candidate boxes"]
    D --> P["Updated box for the next frame"]
```

## Making the first template

1. The app supplies a frame and a bounding box `(x, y, width, height)`. In Purdue evaluation, the seed comes from the first usable annotation for that target ID.
2. The tracker saves the box center and size. For width `w` and height `h`, it sets the context padding term to `c = 0.5 × (w + h)` and computes the square crop side `s = sqrt((w + c) × (h + c))`. It rounds the side to frame pixels and pads any out-of-frame area with the frame's mean BGR color.
3. The tracker resizes the crop to **127 × 127** and runs the backbone. It caches the resulting **1 × 96 × 8 × 8** feature tensor for later comparisons.

## Moving the search area

For each new frame, the tracker uses the **previous prediction's** center and size. It recomputes `s` from that width and height, crops a square of side `round(s × 255 / 127)` in frame pixels, and resizes it to **255 × 255** for inference. A growing target therefore gets a larger search area in the original frame, while the network input stays fixed.

The backbone produces a **1 × 96 × 16 × 16** search tensor. The head combines it with the template and returns foreground/background logits and left, top, right, and bottom distances. The tracker decodes a box at each grid location, penalizes abrupt size and aspect-ratio changes, and uses a Hann window to favor candidates near the search center.

The tracker maps the winning box from crop coordinates back to frame coordinates using the scale `127 / s`. It adds the predicted offset to the previous center and blends the predicted width and height with the previous size. After clipping the center and size to the frame bounds, it saves them for the next search.

For example, a previous **40 × 20** box gives `s ≈ 59` and a search crop about **119 pixels** wide in the frame. If tracking moves the center from **(100, 80)** to **(112, 77)**, the next crop is centered at **(112, 77)** and its side is recomputed from the updated size.

## Frame-by-frame sequence

```mermaid
sequenceDiagram
    participant App
    participant Tracker
    participant Backbone
    participant Head

    App->>Tracker: init(seed frame, bounding box)
    Tracker->>Backbone: Encode 127 × 127 template crop
    Backbone-->>Tracker: Template features
    Tracker->>Tracker: Cache template features and seed geometry

    loop Each subsequent frame
        App->>Tracker: update(current frame)
        Tracker->>Tracker: Crop around saved center and size
        Tracker->>Backbone: Encode 255 × 255 search crop
        Backbone-->>Tracker: Search features
        Tracker->>Head: Compare cached template and search features
        Head-->>Tracker: Class logits and box distances
        Tracker->>Tracker: Decode and save updated center and size
        opt Automatic template refresh enabled
            Tracker->>Backbone: Encode template from current frame at updated box
            Backbone-->>Tracker: Template features for the next frame
        end
        Tracker-->>App: Success, bounding box, confidence
    end
```

The **search area moves on each valid prediction**. The **appearance template stays fixed by default**. Enable `--auto-template` to recrop the current frame around the newly predicted box after each valid update. If `--template-fc` is positive, the tracker blends the resized template pixels over time before running the backbone. The refreshed features are used on the next frame. Because refresh uses the prediction, an incorrect box can introduce background into the template.

See the [tracker implementation](../src/nanotrack/tracker.py) and the [reference head](../reference/nanotrack_models_head_ban_v3.py).

## Camera-motion compensation

Before inference, the stabilizer estimates a 3 × 3 homography from current-frame
background points to their previous-frame positions. The tracker uses the inverse
to project the previous target center into the current frame. It takes a standard
axis-aligned search crop at that point. The network's predicted offset is relative
to the projected center, and the tracker updates width and height from the
network's output in the usual way.

The apps share one motion estimate across targets. The stabilizer reuses tracked
background corners and refreshes them every three frame pairs, earlier if fewer
than 80 usable points remain, or after a failed estimate. If the estimate is unreliable
or the projected center falls outside the frame, the tracker searches around the
previous center. Use `--no-stabilize` in the CLI
or `NanoTrackORT(stabilize=False)` in Python to disable compensation.
