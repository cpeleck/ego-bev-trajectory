# trajectory.py (updated: robust matching + tolerant depth sampler + single debug print)
# Save this file and run: python trajectory.py

import os
import re
import csv
import math
import io
import argparse
import numpy as np
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import cv2

# === CONFIG ===
DATA_DIR = "dataset"
XYZ_DIR = os.path.join(DATA_DIR, "xyz")
RGB_DIR = os.path.join(DATA_DIR, "rgb")
BBOX_CSV = os.path.join(DATA_DIR, "bboxes_light.csv")

PATCH = 2              # increase to 2 or 3 if many invalid center pixels


# ---------------- robust CSV reader ----------------
def read_bboxes(csv_path):
    bboxes = {}
    def is_floatable(s):
        try:
            float(s); return True
        except: return False
    with open(csv_path, newline='') as f:
        reader = csv.reader(f)
        try:
            first = next(reader)
        except StopIteration:
            return bboxes

        # If first row looks like data (no header)
        if len(first) >= 5 and is_floatable(first[1]):
            rows = [first] + list(reader)
            for row in rows:
                if len(row) < 5: continue
                fid = row[0].strip()
                try:
                    x_min, y_min, x_max, y_max = map(float, row[1:5])
                except:
                    continue
                bboxes[fid] = (x_min, y_min, x_max, y_max)
            return bboxes

        # Otherwise use DictReader and try to find columns
        f.seek(0)
        dreader = csv.DictReader(f)
        keys = dreader.fieldnames or []
        def find_key(poss):
            for k in keys:
                lk = k.lower()
                for s in poss:
                    if s in lk: return k
            return None
        frame_k = find_key(['frame','frame_id','id','filename']) or (keys[0] if keys else None)
        x_min_k = find_key(['x_min','xmin','x1','left','x0','x'])
        y_min_k = find_key(['y_min','ymin','y1','top','y'])
        x_max_k = find_key(['x_max','xmax','x2','right'])
        y_max_k = find_key(['y_max','ymax','y2','bottom'])

        for row in dreader:
            try:
                def getf(k, idx):
                    if k and row.get(k) not in (None,''): return float(row[k])
                    vals = list(row.values())
                    if len(vals) > idx: return float(vals[idx])
                    raise ValueError
                x_min = getf(x_min_k, 1); y_min = getf(y_min_k, 2)
                x_max = getf(x_max_k, 3); y_max = getf(y_max_k, 4)
                fid = (row[frame_k].strip() if frame_k and row.get(frame_k) is not None else str(row.get(list(row.keys())[0]))).strip()
            except:
                continue
            bboxes[fid] = (x_min, y_min, x_max, y_max)
    return bboxes

# ---------------- file indexing ----------------
def build_file_index(folder):
    basename_map = {}
    int_map = {}
    ext_set = set()
    if not os.path.isdir(folder):
        return basename_map, int_map, ext_set
    for fname in sorted(os.listdir(folder)):
        full = os.path.join(folder, fname)
        if not os.path.isfile(full):
            continue
        base, ext = os.path.splitext(fname)
        basename_map[base.lower()] = full
        ext_set.add(ext.lower())
        m = re.search(r'(\d+)', base)
        if m:
            idx = int(m.group(1))
            if idx not in int_map:
                int_map[idx] = full
    return basename_map, int_map, ext_set

# ---------------- loader for xyz points ----------------
def load_points_from_file(path):
    _, ext = os.path.splitext(path.lower())
    if ext == '.npz':
        data = np.load(path, allow_pickle=True)
        # prefer 'points' key if present
        if 'points' in data:
            return data['points']
        # otherwise return the first 3D array found
        for k in data.files:
            arr = data[k]
            if isinstance(arr, np.ndarray) and arr.ndim == 3:
                return arr
        raise ValueError("NPZ doesn't contain 'points' key or a single 3D array")
    elif ext == '.npy':
        arr = np.load(path, allow_pickle=True)
        if arr.ndim == 3:
            return arr
        raise ValueError("NPY not 3D")
    else:
        raise ValueError(f"Unsupported depth file type: {ext} — expected .npz or .npy")

# ---------------- simple vision helpers ----------------
def find_rgb_for_fid(fid, rgb_basename_map, rgb_int_map):
    # try basename, numeric, and common patterns
    if fid.lower() in rgb_basename_map:
        return rgb_basename_map[fid.lower()]
    if fid.isdigit():
        fid_int = int(fid)
        for cand in (fid_int, fid_int+1, fid_int-1):
            if cand in rgb_int_map:
                return rgb_int_map[cand]
        candname = f"frame_{fid_int:04d}"
        if candname in rgb_basename_map:
            return rgb_basename_map[candname]
        candname2 = f"left{fid_int:06d}"
        if candname2 in rgb_basename_map:
            return rgb_basename_map[candname2]
    return None

def detect_barrel_centroids(img_bgr, min_area=200):
    """Return list of (u,v) centroids of orange-ish blobs (barrels) in image."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # orange color range - adjust if needed
    lower = np.array([5, 80, 80], dtype=np.uint8)
    upper = np.array([25, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    # morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centers = []
    H, W = img_bgr.shape[:2]
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        M = cv2.moments(cnt)
        if M.get('m00',0) == 0:
            continue
        cx = int(M['m10']/M['m00']); cy = int(M['m01']/M['m00'])
        if 0 <= cx < W and 0 <= cy < H:
            centers.append((cx, cy))
    return centers

def detect_moving_centroid(prev_bgr, img_bgr, min_area=500):
    """Return centroid of the largest moving blob between prev and current image (or None)."""
    if prev_bgr is None:
        return None
    prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    cur_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(prev_gray, cur_gray)
    _, th = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # choose the largest contour in area
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < min_area:
        return None
    M = cv2.moments(best)
    if M.get('m00',0) == 0:
        return None
    cx = int(M['m10']/M['m00']); cy = int(M['m01']/M['m00'])
    return (cx, cy)

# ---------------- updated robust sampler with debug print ----------------
def sample_xyz_at_center(xyz_points, u, v, patch=PATCH):
    """
    Robust sampler: coerce whatever is stored at a pixel into a 1D array,
    take first three entries as X,Y,Z, skip invalids (NaN or 0,0,0).
    """
    H, W = xyz_points.shape[0], xyz_points.shape[1]
    samples = []
    for dy in range(-patch, patch+1):
        for dx in range(-patch, patch+1):
            uu = int(round(u + dx)); vv = int(round(v + dy))
            if 0 <= uu < W and 0 <= vv < H:
                val = xyz_points[vv, uu]
                arr = np.array(val).ravel()
                if arr.size < 3:
                    continue
                # take first 3 values
                try:
                    X = float(arr[0]); Y = float(arr[1]); Z = float(arr[2])
                except Exception:
                    continue
                if np.isnan(X) or np.isnan(Y) or np.isnan(Z):
                    continue
                if X == 0 and Y == 0 and Z == 0:
                    continue
                samples.append([X, Y, Z])
    if len(samples) == 0:
        return None
    return np.mean(np.array(samples), axis=0)

# ---------------- coordinate helpers ----------------
def cam_to_car_ground(p_cam):
    Xc, Yc, Zc = p_cam
    x_car = -Xc
    y_car = Yc
    return np.array([x_car, y_car])

def rotate_points(points, angle_rad):
    c = math.cos(angle_rad); s = math.sin(angle_rad)
    R = np.array([[c, -s], [s, c]])
    return (R @ points.T).T

# ---------------- main pipeline ----------------
def main():
    parser = argparse.ArgumentParser(description='Compute and plot ego-trajectory (BEV)')
    parser.add_argument('--animate', action='store_true', help='create trajectory.mp4 animation')
    parser.add_argument('--fps', type=int, default=8, help='frames per second for animation')
    parser.add_argument('--out', type=str, default='trajectory', help='output basename (png/mp4)')
    parser.add_argument('--patch', type=int, default=PATCH, help='patch radius for depth sampling')
    parser.add_argument('--golf-smooth-alpha', type=float, default=0.3, help='EMA alpha for golf-cart path smoothing (0-1)')
    parser.add_argument('--golf-max-jump', type=float, default=3.0, help='max allowed frame-to-frame jump (meters) before rejecting as outlier')
    args = parser.parse_args()

    out_basename = args.out
    save_animation = args.animate
    fps = args.fps
    patch = int(args.patch)
    golf_alpha = float(args['golf_smooth_alpha'] if isinstance(args, dict) else args.golf_smooth_alpha)
    golf_max_jump = float(args['golf_max_jump'] if isinstance(args, dict) else args.golf_max_jump)

    if not os.path.exists(BBOX_CSV):
        print("ERROR: cannot find bbox CSV at", BBOX_CSV); return
    if not os.path.isdir(XYZ_DIR):
        print("ERROR: cannot find xyz folder at", XYZ_DIR); return

    bboxes = read_bboxes(BBOX_CSV)
    print(f"Read {len(bboxes)} bounding boxes. Example keys: {list(bboxes.keys())[:6]}")

    basename_map, int_map, ext_set = build_file_index(XYZ_DIR)
    print(f"Found {len(basename_map)} files in {XYZ_DIR}. Extensions: {sorted(list(ext_set))[:6]}")
    print("Example basenames:", list(basename_map.keys())[:8])

    # Build RGB index for object detection
    rgb_basename_map, rgb_int_map, rgb_exts = build_file_index(RGB_DIR)
    print(f"Found {len(rgb_basename_map)} files in {RGB_DIR}. Extensions: {sorted(list(rgb_exts))[:6]}")

    frames = sorted(bboxes.keys(), key=lambda x: int(x) if x.isdigit() else x)
    locs = []
    used_frames = []
    # object tracking storage
    barrel_candidates = []  # list of (x,y) positions in car ground frame
    golf_positions_by_frame = []  # per-used-frame, (x,y) or None
    prev_rgb = None

    # global flag for one-time debug print
    global debug_print_done
    debug_print_done = False

    for fid in frames:
        npz_path = None
        # direct basename match
        if fid.lower() in basename_map:
            npz_path = basename_map[fid.lower()]

        # numeric matching, try exact, +1, -1
        if npz_path is None and fid.isdigit():
            fid_int = int(fid)
            for cand in (fid_int, fid_int+1, fid_int-1):
                if cand in int_map:
                    npz_path = int_map[cand]; break
            if npz_path is None:
                candname = f"depth{fid_int:06d}"
                if candname in basename_map:
                    npz_path = basename_map[candname]

        # fallback pattern
        if npz_path is None and fid.isdigit():
            cand = os.path.join(XYZ_DIR, f"frame_{int(fid):04d}.npz")
            if os.path.exists(cand): npz_path = cand

        if npz_path is None:
            print("Missing xyz for", fid, "skipping")
            continue

        # load .npz/.npy
        try:
            pts = load_points_from_file(npz_path)
        except Exception as e:
            print("Failed to load points from", npz_path, ":", e)
            continue

        # ONE-TIME DEBUG PRINT: show pts shape and example element structure
        if not debug_print_done:
            try:
                print("DEBUG: pts.shape =", getattr(pts, "shape", None), "dtype=", getattr(pts, "dtype", None))
                sample_elem = pts[0,0]
                print("DEBUG: sample element type:", type(sample_elem), "sample ravel shape:", np.array(sample_elem).ravel().shape)
            except Exception as e:
                print("DEBUG: could not inspect sample element:", e)
            debug_print_done = True

        x_min, y_min, x_max, y_max = bboxes[fid]
        u = (x_min + x_max) / 2.0
        v = (y_min + y_max) / 2.0
        sampled = sample_xyz_at_center(pts, u, v, patch=patch)
        if sampled is None:
            print("No valid depth at frame", fid)
            continue
        xy = cam_to_car_ground(sampled)
        locs.append(xy)
        used_frames.append(fid)
        # --- object detection on RGB if available ---
        rgb_path = find_rgb_for_fid(fid, rgb_basename_map, rgb_int_map)
        if rgb_path is not None and os.path.exists(rgb_path):
            try:
                img = cv2.imread(rgb_path)
                if img is None:
                    raise ValueError('cv2.imread returned None')
                # detect barrels (color) and add candidate positions
                centers = detect_barrel_centroids(img)
                for (cx, cy) in centers:
                    samp = sample_xyz_at_center(pts, cx, cy, patch=patch)
                    if samp is not None:
                        barrel_candidates.append(cam_to_car_ground(samp))
                # detect moving object (golf cart) via frame differencing
                move_cent = detect_moving_centroid(prev_rgb, img)
                if move_cent is not None:
                    samp = sample_xyz_at_center(pts, move_cent[0], move_cent[1], patch=patch)
                    if samp is not None:
                        golf_positions_by_frame.append(cam_to_car_ground(samp))
                    else:
                        golf_positions_by_frame.append(None)
                else:
                    golf_positions_by_frame.append(None)
                prev_rgb = img
            except Exception as e:
                print('RGB processing failed for', rgb_path, ':', e)
                golf_positions_by_frame.append(None)
        else:
            golf_positions_by_frame.append(None)

    if len(locs) == 0:
        print("No valid frames found. Check dataset, file types, and CSV.")
        return

    locs = np.vstack(locs)
    theta = math.atan2(locs[0,1], locs[0,0])
    locs_rot = rotate_points(locs, -theta)

    # Transform barrel candidates and golf positions into rotated BEV frame
    barrel_positions = []
    if len(barrel_candidates) > 0:
        cand_arr = np.vstack(barrel_candidates)
        # filter out invalid rows
        mask = np.isfinite(cand_arr).all(axis=1)
        cand_arr = cand_arr[mask]
        if cand_arr.shape[0] > 0:
            cand_rot = rotate_points(cand_arr, -theta)
            # simple spatial clustering (greedy) to merge repeated detections
            clusters = []  # each cluster is list of points
            thresh_m = 1.0
            for p in cand_rot:
                placed = False
                for cl in clusters:
                    cl_mean = np.mean(cl, axis=0)
                    if np.linalg.norm(cl_mean - p) < thresh_m:
                        cl.append(p); placed = True; break
                if not placed:
                    clusters.append([p])
            for cl in clusters:
                cl_arr = np.vstack(cl)
                barrel_positions.append(np.mean(cl_arr, axis=0))
        else:
            barrel_positions = []
    else:
        barrel_positions = []

    golf_positions_rot = []
    for gp in golf_positions_by_frame:
        if gp is None:
            golf_positions_rot.append(None)
        else:
            gp_arr = np.array([gp])
            if not np.isfinite(gp_arr).all():
                golf_positions_rot.append(None)
            else:
                gp_rot = rotate_points(gp_arr, -theta)[0]
                golf_positions_rot.append(gp_rot)

    # Smooth golf-cart path with EMA and outlier gating
    golf_positions_smooth = []
    last = None
    for gp in golf_positions_rot:
        if gp is None:
            # hold last position if available
            golf_positions_smooth.append(None if last is None else last.copy())
            continue
        if last is None:
            last = gp.copy()
        else:
            if np.linalg.norm(gp - last) <= golf_max_jump:
                last = golf_alpha * gp + (1.0 - golf_alpha) * last
            # else: reject outlier, keep last
        golf_positions_smooth.append(last.copy())

    # Save BEV plot
    # Stable axis limits for animation and static plot (always include origin (0,0))
    padding = 1.0
    x_all = np.concatenate([locs_rot[:,0], np.array([0.0])])
    y_all = np.concatenate([locs_rot[:,1], np.array([0.0])])
    xmin, xmax = x_all.min() - padding, x_all.max() + padding
    ymin, ymax = y_all.min() - padding, y_all.max() + padding

    # Save static BEV plot
    fig = plt.figure(figsize=(7,7))
    # Ego trajectory: blue dashed line + small blue points (label only the line)
    plt.plot(
        locs_rot[:,0], locs_rot[:,1],
        linestyle='--', color='tab:blue', linewidth=1.5, label='Ego trajectory'
    )
    plt.scatter(
        locs_rot[:,0], locs_rot[:,1],
        s=20, c='tab:blue', alpha=0.6
    )
    # Traffic light at origin
    plt.scatter([0],[0], color='red', marker='x', s=180, label='Traffic light')
    # label the origin slightly offset so the marker isn't covered
    plt.annotate('Traffic light', xy=(0,0), xytext=(10,10), textcoords='offset points', color='red')
    # plot static barrels
    if len(barrel_positions) > 0:
        bp = np.vstack(barrel_positions)
        plt.scatter(bp[:,0], bp[:,1], c='orange', marker='o', s=80, label='Barrels')
    # plot smoothed golf-cart trajectory (separate from ego)
    golf_traj = np.array([p for p in golf_positions_smooth if p is not None])
    if golf_traj.size > 0:
        plt.plot(golf_traj[:,0], golf_traj[:,1], color='tab:green', linewidth=2, alpha=0.9, label='Golf cart trajectory')
        plt.scatter([golf_traj[-1,0]], [golf_traj[-1,1]], facecolors='none', edgecolors='tab:green', marker='s', s=120)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.xlim(xmin, xmax); plt.ylim(ymin, ymax)
    plt.xlabel('X (m)'); plt.ylabel('Y (m)')
    plt.title('Ego-vehicle trajectory (BEV)', pad=12)
    # Build legend entries and place a figure-level legend even higher
    ax = plt.gca()
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.28), ncol=3, frameon=True)
    plt.grid(True)
    out_png = out_basename + ".png"
    fig.tight_layout(rect=[0, 0, 1, 0.76])
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {out_png} — frames used: {len(locs)} of {len(frames)}")

    # Optional: create a simple mp4 by stitching saved frames (if enabled)
    if save_animation:
        out_mp4 = out_basename + ".mp4"
        out_gif = out_basename + ".gif"
        print(f"Creating animation {out_mp4} at {fps} FPS ({len(locs_rot)} frames)...")
        # Try MP4 writer first (requires ffmpeg or pyav). If unavailable, fall back to GIF.
        writer = None
        using_gif = False
        try:
            writer = imageio.get_writer(out_mp4, fps=fps, codec='libx264', quality=8)
        except Exception as e:
            print(f"MP4 writer unavailable ({e}). Falling back to GIF animation {out_gif}.")
            try:
                writer = imageio.get_writer(out_gif, fps=fps)
                using_gif = True
            except Exception as e2:
                print("Failed to create GIF writer as well:", e2)
                writer = None

        if writer is None:
            print("Could not create any animation writer. Skipping animation generation.")
        else:
            try:
                for i in range(len(locs_rot)):
                    fig = plt.figure(figsize=(7, 7))
                    ax = plt.gca()

                    # Ego trajectory up to frame i (blue)
                    ax.plot(
                        locs_rot[:i+1, 0], locs_rot[:i+1, 1],
                        linestyle='--', color='tab:blue', linewidth=1.5
                    )
                    ax.scatter(
                        locs_rot[:i+1, 0], locs_rot[:i+1, 1],
                        s=16, c='tab:blue', alpha=0.6
                    )

                    # Traffic light (origin)
                    ax.scatter([0], [0], color='red', marker='x', s=160)
                    # label once on first frame for clarity
                    if i == 0:
                        ax.annotate('Traffic light', (0, 0), xytext=(10, 10), textcoords='offset points', color='red')

                    # Static barrels (orange)
                    if len(barrel_positions) > 0:
                        bp = np.vstack(barrel_positions)
                        ax.scatter(bp[:, 0], bp[:, 1], c='orange', marker='o', s=70)

                    # Golf cart trajectory up to frame i (separate green line) + current position (green square)
                    gseq = [p for p in golf_positions_smooth[:i+1] if p is not None]
                    if gseq:
                        garr = np.vstack(gseq)
                        ax.plot(garr[:, 0], garr[:, 1], color='tab:green', linewidth=2.0)
                        ax.scatter([garr[-1, 0]], [garr[-1, 1]], facecolors='none', edgecolors='tab:green', marker='s', s=110)

                    # Axes, labels, limits
                    ax.set_aspect('equal', 'box')
                    ax.set_xlim(xmin, xmax)
                    ax.set_ylim(ymin, ymax)
                    ax.set_xlabel('X (m)')
                    ax.set_ylabel('Y (m)')
                    ax.set_title(f'BEV Trajectory (frame {i+1}/{len(locs_rot)})')
                    ax.grid(True)

                    # Encode frame
                    buf = io.BytesIO()
                    fig.savefig(buf, format='png', dpi=160, bbox_inches='tight')
                    plt.close(fig)
                    buf.seek(0)
                    frame = imageio.imread(buf)
                    writer.append_data(frame)

                print(f"Saved {out_gif if using_gif else out_mp4}")
            finally:
                writer.close()

if __name__ == "__main__":
    main()
