# Ego-Trajectory & BEV Mapping (Short README)

This project estimates the ego-vehicle trajectory in a bird’s-eye view (BEV) using a fixed traffic light as the world reference. It also overlays simple object detections (barrels and a moving golf cart) onto the BEV in both a static image and an animation.

## Data
- dataset/bboxes_light.csv: Traffic light bounding boxes per frame.
- dataset/xyz/*.npz: Per-frame 3D camera coordinates, shape (H, W, C), meters (we use the first three channels as X, Y, Z).
- dataset/rgb/*.png: Left camera RGB frames.

Camera coordinates (per dataset spec):
- +X forward (car heading), +Y right, +Z up.

## Method (Part A)
1. Traffic-light pixel: use the bbox center (u, v) from CSV per frame.
2. 3D sampling: read (X, Y, Z) near (u, v) in the corresponding xyz frame using a small patch average to reduce noise.
3. Car-ground coordinates: map camera (X, Y, Z) to car-ground (x, y) (we use x = -X, y = Y).
4. Ground frame: rotate the sequence so the initial car→light vector aligns with +X. The traffic-light ground location is set as the origin (0,0) and plotted as a large red "x".
5. Save BEV: static plot trajectory.png and optional animation trajectory.mp4 or trajectory.gif.

## Method (Part B, optional overlay)
- Barrels: detect orange-ish blobs in RGB (HSV threshold); sample their 3D centers from the xyz frame and plot in BEV (clustered to reduce duplicates).
- Golf cart: detect motion by frame differencing; sample 3D center and plot smoothed trajectory in BEV (EMA smoothing + outlier gating).

## Usage
Run from repo root:

- Static PNG only:

python trajectory.py


- Animation (MP4 if ffmpeg available, else GIF fallback):

python trajectory.py --animate --fps 8


- Useful options:

--out NAME                 # output basename (NAME.png / NAME.mp4)
--patch R                  # depth sampling patch radius (default 2)
--golf-smooth-alpha A      # EMA alpha for golf cart smoothing (default 0.3)
--golf-max-jump D          # reject per-frame jumps > D meters (default 3.0)


If you want MP4 and don't have ffmpeg:

pip install imageio[ffmpeg]


## Outputs
- trajectory.png: BEV scatter/line of ego trajectory, traffic light origin (red x), barrels (orange), golf cart path (green).
- trajectory.mp4 or trajectory.gif: animated BEV trajectory over time.

## Assumptions & Notes
- Some frames may have missing/invalid depth or unmatched filenames; these are skipped.
- xyz arrays may have more than 3 channels (e.g., 4); we use the first three as X, Y, Z.
- Simple detection methods (color thresholding and frame differencing) are used for clarity; they can be replaced with more robust models.
- The traffic light origin is always included in the plot bounds and labeled.