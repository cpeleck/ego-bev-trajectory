# Ego-Trajectory & Bird’s-Eye View (BEV)

Method
- Inputs:
  - Traffic light bounding boxes: dataset/bboxes_light.csv → columns frame_id, x_min, y_min, x_max, y_max.
  - Per-frame depth point clouds: dataset/xyz/*.npz or .npy containing (H,W,3+) with first 3 channels = (X,Y,Z) in meters (camera coordinates).
  - Optional RGB: dataset/rgb/*.png for object detection (barrels, golf cart).
- Traffic light 3D from depth:
  - For each frame, compute bbox center (u,v).
  - Sample a small patch around (u,v) in the point cloud; coerce pixel values to 1D, take first three as (X,Y,Z), discard invalid (NaN or 0,0,0), average valid samples.
- Ego position in ground plane:
  - Camera coords: +X forward (car), +Y right, +Z up.
  - Car position relative to traffic light on ground: (x,y) = (-X, +Y) from the sampled 3D point; drop Z.
- World/BEV frame:
  - Origin at ground point under the traffic light (0,0).
  - Rotate all (x,y) so the initial car→light direction aligns with +X (right-handed; X forward, Y left).
- Optional Part B (overlay objects):
  - Barrels: HSV threshold for orange → blob centroids in RGB → depth sampling at each centroid → project and rotate to BEV → simple spatial clustering to stabilize static positions.
  - Golf cart: frame differencing on RGB for motion → centroid → depth sampling → project/rotate to BEV → exponential moving average (EMA) smoothing with outlier gating. Plotted as a separate green trajectory with a green square for current position.
- Outputs:
  - trajectory.png: static BEV with
    - Traffic light at origin (red “x” with label)
    - Ego path (blue dashed line with blue points)
    - Barrels (orange circles)
    - Golf cart trajectory (solid green line) and current position (green square)
    - Legend positioned above the title
  - trajectory.mp4 (or trajectory.gif if MP4 backend unavailable): animated BEV

Assumptions
- Point clouds already encode absolute (X,Y,Z) in camera coordinates; no additional calibration needed.
- CSV may have varied headers; the reader is tolerant to common variants.
- Depth can contain invalid pixels (NaN or zeros); patch averaging mitigates noise.
- File names can vary; the loader tries basename and numeric index patterns (off-by-one tolerated).
- The traffic light is stationary and used as the world reference.

Results
- The traffic light is always visible at the BEV origin, labeled and marked with a red “x.”
- Ego trajectory is stable in BEV after rotation alignment; the origin (0,0) is guaranteed within axes.
- Barrels appear at consistent, static BEV locations (orange), after simple clustering.
- Golf cart trajectory is separate from the ego path, rendered as a green line with a green square marker for its current position. EMA smoothing and outlier gating provide a more predictable path.
- Animation renders as MP4 if ffmpeg is available; otherwise, the script falls back to GIF. The static PNG and animation use consistent styling and axis limits.

How to run
- Install deps:
  - pip install -r requirements.txt
  - For MP4: pip install "imageio[ffmpeg]"
- Run static plot:
  - python trajectory.py
- Run animation:
  - python trajectory.py --animate --fps 8 --out trajectory
- Tuning (optional):
  - Depth sampling patch: --patch 2
  - Golf cart smoothing: --golf-smooth-alpha 0.3 (lower = smoother)
  - Outlier gating: --golf-max-jump 3.0 (meters)

Notes
- If MP4 writer is unavailable, a GIF is produced automatically.
- If your dataset uses different file naming, adjust patterns or place files under dataset/{xyz,rgb} with numeric indices the script can match.
