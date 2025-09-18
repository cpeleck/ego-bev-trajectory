# Ego-BEV Trajectory — README

## Method
**Inputs**
- `dataset/bboxes_light.csv` — per-frame traffic-light bounding boxes (`frame_id, x_min, y_min, x_max, y_max`)  
- `dataset/xyz/depth######.npz` — per-frame point clouds (per-pixel **(X,Y,Z,[...])** in camera coords)  
- (optional) `dataset/rgb/left######.png` — left-camera RGB frames for simple object detection.

**Processing pipeline**
1. Read the traffic-light bbox center `(u,v)` for each frame (robust CSV reader that accepts common header/format variants).  
2. For each frame, load the corresponding `.npz` point cloud and sample a small patch around `(u,v)` (configurable `PATCH`) to average valid `(X,Y,Z)` samples — this gives a robust camera-space 3D point for the traffic light.  
3. Convert to ego (car) ground position: car position relative to traffic light = `-p_cam`; drop Z to get ground-plane `(x,y)`; map signs so +X is forward and +Y is left.  
4. Rotate all positions so the initial car→traffic-light vector aligns with +X (traffic light becomes the world origin `(0,0)`).  
5. Post-process:
   - Save raw BEV points (`trajectory_points.csv`).  
   - Linearly interpolate missing frames → `trajectory_points_interpolated.csv`.  
   - (Optional) detect barrels (color thresholding) and golf cart (frame differencing); map their centroids via the same depth sampling and smooth dynamic tracks with a small EMA.  
6. Output static BEV plot `trajectory.png` and animated BEV `trajectory.mp4` (animation requires ffmpeg for best MP4 support; GIF is used as fallback).

## Assumptions
- Depth files are `.npz`/`.npy` containing a numeric `(H,W,3+)` array where first three channels are `X,Y,Z` in meters (camera coordinates). The code tolerates extra channels (e.g., confidence).  
- `bboxes_light.csv` rows are frame-identified and give valid pixel bbox coordinates in the RGB image frame. The reader is tolerant of common column-name variants.  
- Filenames follow indexable patterns (e.g., `depth000123.npz`, `left000123.png`) — the loader handles common off-by-one and padded formats.  
- Some pixels are invalid (`0`/`NaN`); sampling a small patch and averaging recovers robust points. Increase `PATCH` in `trajectory.py` if many invalid centers occur.  
- No camera intrinsics are required because provided point clouds already encode 3D coordinates in camera frame.

## Results (example from run)
- **CSV frames**: 299  
- **Depth files found**: 299  
- **Valid frames used**: 295 → produced `trajectory.png` (static BEV).  
- **Animation**: `trajectory.mp4` produced (imageio/ffmpeg may resize frames to satisfy codec macro-block requirements — harmless).  
- **Files produced**:  
  - `trajectory.png` — static BEV plot  
  - `trajectory.mp4` — animated BEV (if `--animate` used and ffmpeg available)  
  - `trajectory_points.csv` — raw (frame → x,y) for valid frames  
  - `trajectory_points_interpolated.csv` — linear interpolation across missing frames

**Notes / caveats**
- BEV accuracy depends on point-cloud coverage and bbox accuracy. If trajectory looks noisy, increase `PATCH`, inspect `debug_bbox_center.png`, or filter/interpolate points.  
- Object detection uses simple color and motion heuristics (fast, not robust); replace with a learned detector/tracker for production-quality results.
