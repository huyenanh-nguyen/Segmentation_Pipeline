#!/usr/bin/env python3
"""Temporal U-Net tracking with optical flow and improved marker-controlled watershed.

Run from the project root:
    python run_tracking_improved.py

Expected project layout:
    Data/                         ND2 recordings
    masks/                        original ROI/ZIP annotation folders
    unet_models/unet_instance_best.pth
    DataProcessing/background.py

The U-Net checkpoint must have the same two-output architecture used below:
    output channel 0: cell probability logits
    output channel 1: boundary probability logits
"""

from pathlib import Path
import csv
import re

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nd2
import numpy as np
import tifffile as tiff
import torch
from torch import nn
from torch.nn import functional as F
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage.feature import peak_local_max
from skimage.segmentation import watershed, find_boundaries

from DataProcessing.background import Background


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

CHECKPOINT_PATH = Path.cwd() / "unet_models" / "unet_instance_best.pth"
OUTPUT_DIR = Path.cwd() / "unet_predictions_tracked"
DATA_DIR = Path.cwd() / "Data"
ROI_DIR = Path.cwd() / "masks"
ANNOTATION_TIFF_DIR = Path.cwd() / "cellpose_training"

BASE_CHANNELS = 32
CELL_THRESHOLD = 0.50
BOUNDARY_WEIGHT = 2.0
BOUNDARY_SMOOTHING = 0.8

# Improved watershed parameters
MIN_DISTANCE = 12                   # minimum distance between candidate centers
MIN_NEW_CELL_PROBABILITY = 0.60     # candidate center must have this cell probability
NEW_CELL_BOUNDARY_THRESHOLD = 0.45  # boundary evidence required between nearby seeds
NEW_CELL_BOUNDARY_MEAN = 0.25       # average boundary evidence along center-to-center line
SEED_RADIUS = 2                     # radius of small seeds for propagated tracks
MAX_HOLE_SIZE = 20                  # fill only holes up to this many pixels
MIN_WARPED_SEED_PIXELS = 2

# Optional morphology. Keep conservative to avoid joining adjacent cells.
FOREGROUND_CLOSING_SIZE = 0         # 0 disables closing; try 3 only if tiny gaps are common

CHECKPOINT_EVERY = 50
PAUSE_AT_CHECKPOINTS = False

FLOW_PYR_SCALE = 0.5
FLOW_LEVELS = 3
FLOW_WINSIZE = 21
FLOW_ITERATIONS = 3
FLOW_POLY_N = 5
FLOW_POLY_SIGMA = 1.2

REIDENTIFICATION_ENABLED = True
REID_BORDER_MARGIN = 35
REID_MAX_COST = 0.45
REID_MAX_AREA_RATIO = 3.0
REID_MAX_INTENSITY_RATIO = 3.0

SAVE_PROBABILITY_MAPS = False
SAVE_BINARY_MASKS = True
SAVE_MARKER_MAPS = True


# ---------------------------------------------------------------------
# U-NET: SAME TWO-OUTPUT ARCHITECTURE AS THE CHECKPOINT
# ---------------------------------------------------------------------

class DoubleConv(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    def __init__(self, base=BASE_CHANNELS):
        super().__init__()
        self.e1 = DoubleConv(1, base)
        self.e2 = DoubleConv(base, base * 2)
        self.e3 = DoubleConv(base * 2, base * 4)
        self.e4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.b = DoubleConv(base * 8, base * 16)
        self.u4 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2)
        self.d4 = DoubleConv(base * 16, base * 8)
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.d3 = DoubleConv(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.d2 = DoubleConv(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.d1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, 2, 1)

    @staticmethod
    def resize(x, ref):
        if x.shape[-2:] != ref.shape[-2:]:
            x = F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        return x

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        b = self.b(self.pool(e4))
        d4 = self.d4(torch.cat([e4, self.resize(self.u4(b), e4)], 1))
        d3 = self.d3(torch.cat([e3, self.resize(self.u3(d4), e3)], 1))
        d2 = self.d2(torch.cat([e2, self.resize(self.u2(d3), e2)], 1))
        d1 = self.d1(torch.cat([e1, self.resize(self.u1(d2), e1)], 1))
        return self.out(d1)


def load_model():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA/ROCm:", torch.cuda.get_device_name(0))
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model = UNet(base=int(checkpoint.get("base_channels", BASE_CHANNELS))).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, device


# ---------------------------------------------------------------------
# INPUT AND PREPROCESSING
# ---------------------------------------------------------------------

def normalize(image):
    image = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(image, (1, 99))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image - lo) / (hi - lo), 0, 1).astype(np.float32)


def find_nd2_files():
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Data directory does not exist: {DATA_DIR}. Run from the project root."
        )

    files = sorted(
        p for p in DATA_DIR.iterdir()
        if p.is_file() and p.suffix.lower() == ".nd2"
    )
    if not files:
        raise FileNotFoundError(f"No .nd2 recordings found directly inside {DATA_DIR}")

    print(f"Found {len(files)} ND2 recording(s) in: {DATA_DIR}")
    for path in files:
        print(f"  - {path.name}")
    return files


def load_recording_data(nd2_files):
    data = {}
    background = Background()

    for file in nd2_files:
        print(f"Loading ND2 recording: {file.name}")
        # Keep the original data-loading step and darkfield correction.
        raw = nd2.imread(file).astype(np.float32)
        corrected = background.darkfield_assignment(file)[0]["raw_minus_dark"]
        frames = np.asarray(corrected, dtype=np.float32)
        del raw

        if frames.ndim == 2:
            frames = frames[None, :, :]
        elif frames.ndim == 4 and frames.shape[1] == 1:
            frames = frames[:, 0, :, :]

        if frames.ndim != 3:
            raise ValueError(
                f"{file.name}: corrected data has shape {frames.shape}; "
                "expected (T,H,W). Select the same channel used for U-Net training."
            )

        data[file.stem] = frames
        print(f"  {file.stem}: {frames.shape}, dtype={frames.dtype}")

    return data


def collect_roi_source_files():
    """Locate original ROI/ZIP folders; these files are not used as track IDs."""
    if not ROI_DIR.is_dir():
        raise FileNotFoundError(
            f"ROI directory does not exist: {ROI_DIR}. Expected a masks folder."
        )

    mask_files = {
        folder.name: sorted(folder.glob("*"))
        for folder in ROI_DIR.iterdir() if folder.is_dir()
    }
    print(f"Found {len(mask_files)} ROI annotation folder(s) in: {ROI_DIR}")
    for name, files in mask_files.items():
        print(f"  - {name}: {len(files)} file(s)")
    return ROI_DIR, mask_files


def load_optional_tiff_annotations(data):
    """Load exported TIFF masks only for shape/frame validation."""
    if not ANNOTATION_TIFF_DIR.is_dir():
        print(f"No exported TIFF annotation directory at {ANNOTATION_TIFF_DIR}; skipping.")
        return {}, {}

    annotation = {}
    frameindex = {}

    for folder in ANNOTATION_TIFF_DIR.iterdir():
        if not folder.is_dir():
            continue
        masks_for_recording = {}

        for mask_file in folder.glob("*.tif*"):
            match = re.search(r"(\d+)\.tif{1,2}$", mask_file.name, flags=re.IGNORECASE)
            if match is None:
                print(f"Skipping non-frame TIFF: {mask_file.name}")
                continue

            frame = int(match.group(1))
            mask = np.squeeze(tiff.imread(mask_file))
            if mask.ndim != 2:
                raise ValueError(f"{mask_file} has shape {mask.shape}; expected a 2D mask.")
            masks_for_recording[frame] = (mask > 0).astype(np.uint8)

        if masks_for_recording:
            annotation[folder.name] = masks_for_recording
            frameindex[folder.name] = sorted(masks_for_recording)

    for recording, indices in frameindex.items():
        if recording not in data:
            raise KeyError(
                f"TIFF annotation folder '{recording}' has no matching ND2 basename."
            )
        for frame_idx in indices:
            if frame_idx >= len(data[recording]):
                raise IndexError(
                    f"{recording}: annotation frame {frame_idx} exceeds ND2 frame range."
                )
            if data[recording][frame_idx].shape != annotation[recording][frame_idx].shape:
                raise ValueError(
                    f"{recording}, frame {frame_idx}: image and annotation shapes differ."
                )

    if annotation:
        print(f"Loaded optional TIFF annotations for {len(annotation)} recording(s).")
    else:
        print("No frame TIFF annotations found; continuing without validation.")
    return annotation, frameindex


# ---------------------------------------------------------------------
# OPTICAL FLOW: WARP PREVIOUS TRACK LABELS INTO CURRENT FRAME
# ---------------------------------------------------------------------

def to_uint8(image):
    lo, hi = np.percentile(image, (1, 99))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros(image.shape, dtype=np.uint8)
    return (np.clip((image - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def warp_previous_labels(previous_image, current_image, previous_labels):
    prev8 = np.ascontiguousarray(to_uint8(previous_image), dtype=np.uint8)
    curr8 = np.ascontiguousarray(to_uint8(current_image), dtype=np.uint8)

    # Backward flow: for each current-frame pixel, find its corresponding
    # location in the previous frame. This is the mapping needed by remap.
    flow = cv2.calcOpticalFlowFarneback(
        curr8, prev8, None,
        float(FLOW_PYR_SCALE), int(FLOW_LEVELS), int(FLOW_WINSIZE),
        int(FLOW_ITERATIONS), int(FLOW_POLY_N), float(FLOW_POLY_SIGMA), 0
    )

    h, w = current_image.shape
    xx, yy = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32)
    )
    map_x = xx + flow[..., 0]
    map_y = yy + flow[..., 1]

    warped = cv2.remap(
        previous_labels.astype(np.float32), map_x, map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )
    return np.rint(warped).astype(np.int32)


# ---------------------------------------------------------------------
# IMPROVED TEMPORAL MARKER-CONTROLLED WATERSHED
# ---------------------------------------------------------------------

def fill_small_holes(mask, max_hole_size=MAX_HOLE_SIZE):
    """Fill only small enclosed holes; do not fill large background regions."""
    filled = ndi.binary_fill_holes(mask)
    holes = filled & ~mask
    hole_labels, count = ndi.label(holes)
    if count == 0:
        return mask.astype(bool, copy=True)

    sizes = np.bincount(hole_labels.ravel())
    fill_ids = np.flatnonzero((sizes <= max_hole_size) & (np.arange(len(sizes)) > 0))
    if fill_ids.size == 0:
        return mask.astype(bool, copy=True)
    return mask | np.isin(hole_labels, fill_ids)


def create_small_seed(region, markers, marker_id, distance):
    """Place a compact seed at the deepest point of a propagated old region."""
    if not np.any(region):
        return None

    local_distance = np.where(region, distance, -1.0)
    y, x = np.unravel_index(np.argmax(local_distance), local_distance.shape)
    yy, xx = np.ogrid[:region.shape[0], :region.shape[1]]
    seed = (
        ((yy - y) ** 2 + (xx - x) ** 2 <= SEED_RADIUS ** 2)
        & region
        & (markers == 0)
    )
    if not np.any(seed):
        if markers[y, x] != 0:
            return None
        seed[y, x] = True

    markers[seed] = int(marker_id)
    return int(y), int(x)


def boundary_between_points(boundary_prob, point_a, point_b):
    """Sample boundary probability along the middle part of a line."""
    y1, x1 = point_a
    y2, x2 = point_b
    n = max(8, int(np.hypot(y2 - y1, x2 - x1)))
    positions = np.linspace(0.20, 0.80, n)
    ys = np.clip(np.rint(y1 + positions * (y2 - y1)).astype(int), 0, boundary_prob.shape[0] - 1)
    xs = np.clip(np.rint(x1 + positions * (x2 - x1)).astype(int), 0, boundary_prob.shape[1] - 1)
    values = boundary_prob[ys, xs]
    return float(values.max()), float(values.mean())


def has_boundary_between(boundary_prob, point_a, point_b):
    max_value, mean_value = boundary_between_points(boundary_prob, point_a, point_b)
    return (
        max_value >= NEW_CELL_BOUNDARY_THRESHOLD
        and mean_value >= NEW_CELL_BOUNDARY_MEAN
    )


def temporal_watershed(cell_prob, boundary_prob, warped_labels, next_id):
    """Create temporally consistent instance labels from the two U-Net maps.

    Existing IDs are propagated as compact seeds. New seeds are proposed from
    distance-transform maxima, but a second seed in an already represented
    connected foreground component is accepted only when there is boundary
    evidence between the candidate and an existing seed.

    Returns (instance_labels, newly_created_ids, next_available_id).
    """
    cell_prob = np.asarray(cell_prob, dtype=np.float32)
    boundary_prob = np.asarray(boundary_prob, dtype=np.float32)
    if cell_prob.ndim != 2 or boundary_prob.ndim != 2:
        raise ValueError("cell_prob and boundary_prob must both be 2D arrays.")
    if cell_prob.shape != boundary_prob.shape:
        raise ValueError("cell_prob and boundary_prob must have identical shapes.")

    foreground = cell_prob >= CELL_THRESHOLD
    if not np.any(foreground):
        return np.zeros(cell_prob.shape, dtype=np.int32), [], int(next_id)

    # Optional conservative closing. Disabled by default because closing can
    # join adjacent cells and erase a narrow inter-cell gap.
    if FOREGROUND_CLOSING_SIZE and FOREGROUND_CLOSING_SIZE >= 3:
        structure = np.ones((FOREGROUND_CLOSING_SIZE, FOREGROUND_CLOSING_SIZE), dtype=bool)
        foreground = ndi.binary_closing(foreground, structure=structure)

    foreground = fill_small_holes(foreground)
    if not np.any(foreground):
        return np.zeros(cell_prob.shape, dtype=np.int32), [], int(next_id)

    smooth_boundary = ndi.gaussian_filter(boundary_prob, sigma=BOUNDARY_SMOOTHING)
    distance = ndi.distance_transform_edt(foreground)
    markers = np.zeros(foreground.shape, dtype=np.int32)
    marker_centers = []

    # A warped ID may have become disconnected due to imperfect flow. Keep
    # only its largest overlap component for this frame; this avoids assigning
    # one ID to several separated objects in the same frame.
    if warped_labels is not None:
        warped_labels = np.asarray(warped_labels, dtype=np.int32)
        if warped_labels.shape != foreground.shape:
            raise ValueError("warped_labels must have the same shape as cell_prob.")

        for old_id in np.unique(warped_labels):
            if old_id <= 0:
                continue
            overlap = (warped_labels == old_id) & foreground
            if int(overlap.sum()) < MIN_WARPED_SEED_PIXELS:
                continue

            components, component_count = ndi.label(overlap)
            if component_count == 0:
                continue
            component_sizes = np.bincount(components.ravel())
            component_sizes[0] = 0
            largest_component = int(np.argmax(component_sizes))
            region = components == largest_component

            center = create_small_seed(region, markers, int(old_id), distance)
            if center is not None:
                marker_centers.append((int(old_id), center))

    # Find candidate centers. The distance transform is used for marker
    # proposals only; the watershed elevation below uses the U-Net maps.
    coords = peak_local_max(
        distance,
        labels=foreground.astype(np.uint8),
        min_distance=max(1, int(MIN_DISTANCE)),
        exclude_border=False,
    )

    if len(coords):
        peak_values = distance[coords[:, 0], coords[:, 1]]
        coords = coords[np.argsort(peak_values)[::-1]]

    foreground_components, _ = ndi.label(foreground)
    new_ids = []

    for row, col in coords:
        row, col = int(row), int(col)
        if cell_prob[row, col] < MIN_NEW_CELL_PROBABILITY:
            continue

        component_id = int(foreground_components[row, col])
        if component_id == 0:
            continue

        # Do not place a new seed on top of an existing seed.
        r0, r1 = max(0, row - 2), min(foreground.shape[0], row + 3)
        c0, c1 = max(0, col - 2), min(foreground.shape[1], col + 3)
        if np.any(markers[r0:r1, c0:c1] > 0):
            continue

        component_mask = foreground_components == component_id
        existing_ids = np.unique(markers[component_mask])
        existing_ids = [int(value) for value in existing_ids if value > 0]

        # No marker in this connected foreground component: it needs one.
        if not existing_ids:
            marker_id = int(next_id)
            next_id += 1
            markers[row, col] = marker_id
            marker_centers.append((marker_id, (row, col)))
            new_ids.append(marker_id)
            continue

        # A component can contain several touching cells. Add a new marker
        # only if the U-Net boundary map supports separation from an existing
        # marker. A candidate is rejected if it has no such boundary evidence.
        supported_by_boundary = False
        for old_id, old_center in marker_centers:
            if old_id not in existing_ids:
                continue
            center_distance = float(np.hypot(row - old_center[0], col - old_center[1]))
            if center_distance < MIN_DISTANCE:
                continue
            if has_boundary_between(smooth_boundary, old_center, (row, col)):
                supported_by_boundary = True
                break

        if not supported_by_boundary:
            continue

        marker_id = int(next_id)
        next_id += 1
        markers[row, col] = marker_id
        marker_centers.append((marker_id, (row, col)))
        new_ids.append(marker_id)

    # Fallback: any foreground component without a marker gets exactly one
    # marker at its deepest point. This does not split it into many instances.
    for component_id in range(1, int(foreground_components.max()) + 1):
        component_mask = foreground_components == component_id
        if np.any(markers[component_mask] > 0):
            continue
        local_distance = np.where(component_mask, distance, -1.0)
        row, col = np.unravel_index(np.argmax(local_distance), local_distance.shape)
        marker_id = int(next_id)
        next_id += 1
        markers[row, col] = marker_id
        marker_centers.append((marker_id, (int(row), int(col))))
        new_ids.append(marker_id)

    if not np.any(markers):
        return np.zeros(foreground.shape, dtype=np.int32), [], int(next_id)

    # Low elevation in cell interiors; high elevation at predicted boundaries.
    elevation = -cell_prob + BOUNDARY_WEIGHT * smooth_boundary

    labels = watershed(
        elevation,
        markers=markers,
        mask=foreground,
        watershed_line=False,
    ).astype(np.int32)

    # Remove IDs that did not receive any pixels.
    new_ids = [track_id for track_id in new_ids if np.any(labels == track_id)]
    return labels, new_ids, int(next_id)


# ---------------------------------------------------------------------
# TRACK MANAGER AND RE-IDENTIFICATION
# ---------------------------------------------------------------------

def get_measurements(image, mask):
    yy, xx = np.nonzero(mask)
    if len(xx) == 0:
        return None
    return {
        "x": float(xx.mean()),
        "y": float(yy.mean()),
        "area": int(len(xx)),
        "mean_intensity": float(image[mask].mean()),
    }


def near_border(x, y, shape):
    h, w = shape
    return (
        x < REID_BORDER_MARGIN or x >= w - REID_BORDER_MARGIN
        or y < REID_BORDER_MARGIN or y >= h - REID_BORDER_MARGIN
    )


class TrackManager:
    def __init__(self):
        self.next_id = 1
        self.tracks = {}
        self.observations = []

    def reidentify(self, labels, image, frame_index, new_ids):
        if not REIDENTIFICATION_ENABLED or not new_ids:
            return labels

        dormant = [
            tid for tid, track in self.tracks.items()
            if track["state"] == "lost"
            and track["last_seen"] < frame_index - 1
            and near_border(track["x"], track["y"], labels.shape)
        ]
        candidates = []
        for new_id in new_ids:
            measurement = get_measurements(image, labels == new_id)
            if measurement and near_border(measurement["x"], measurement["y"], labels.shape):
                candidates.append((new_id, measurement))

        if not dormant or not candidates:
            return labels

        costs = np.full((len(dormant), len(candidates)), 1e6, dtype=np.float32)
        for i, old_id in enumerate(dormant):
            old = self.tracks[old_id]
            for j, (_, new) in enumerate(candidates):
                area_ratio = max(
                    new["area"] / max(1, old["area"]),
                    old["area"] / max(1, new["area"]),
                )
                intensity_ratio = max(
                    (abs(new["mean_intensity"]) + 1e-5) / (abs(old["mean_intensity"]) + 1e-5),
                    (abs(old["mean_intensity"]) + 1e-5) / (abs(new["mean_intensity"]) + 1e-5),
                )
                if area_ratio > REID_MAX_AREA_RATIO or intensity_ratio > REID_MAX_INTENSITY_RATIO:
                    continue
                costs[i, j] = (
                    0.65 * min(1.0, abs(np.log(area_ratio)))
                    + 0.35 * min(1.0, abs(np.log(intensity_ratio)))
                )

        rows, cols = linear_sum_assignment(costs)
        remap = {}
        for row, col in zip(rows, cols):
            if costs[row, col] <= REID_MAX_COST:
                remap[candidates[col][0]] = dormant[row]

        if not remap:
            return labels

        result = labels.copy()
        original = labels.copy()
        for new_id, old_id in remap.items():
            result[original == new_id] = old_id
        return result

    def update(self, labels, image, frame_index, new_ids):
        labels = self.reidentify(labels, image, frame_index, new_ids)
        present = [int(value) for value in np.unique(labels) if value > 0]

        for track_id, info in self.tracks.items():
            if track_id not in present:
                info["state"] = "lost"

        for track_id in present:
            measurement = get_measurements(image, labels == track_id)
            if measurement is None:
                continue
            if track_id not in self.tracks:
                self.tracks[track_id] = {"first_seen": frame_index, "observations": 0}
            self.tracks[track_id].update(measurement)
            self.tracks[track_id]["last_seen"] = frame_index
            self.tracks[track_id]["state"] = "active"
            self.tracks[track_id]["observations"] += 1
            self.observations.append({
                "frame": frame_index,
                "track_id": track_id,
                "centroid_x": measurement["x"],
                "centroid_y": measurement["y"],
                "area_pixels": measurement["area"],
                "mean_intensity": measurement["mean_intensity"],
                "status": "active",
            })
        return labels

    def write_csvs(self, folder):
        observations_path = folder / "track_observations.csv"
        with observations_path.open("w", newline="", encoding="utf-8") as file:
            fields = [
                "frame", "track_id", "centroid_x", "centroid_y",
                "area_pixels", "mean_intensity", "status",
            ]
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.observations)

        summary_path = folder / "track_summary.csv"
        rows = []
        for track_id, track in sorted(self.tracks.items()):
            rows.append({
                "track_id": track_id,
                "first_seen": track.get("first_seen"),
                "last_seen": track.get("last_seen"),
                "observations": track.get("observations", 0),
                "final_state": track.get("state"),
                "last_area_pixels": track.get("area"),
                "last_mean_intensity": track.get("mean_intensity"),
            })
        with summary_path.open("w", newline="", encoding="utf-8") as file:
            fields = [
                "track_id", "first_seen", "last_seen", "observations",
                "final_state", "last_area_pixels", "last_mean_intensity",
            ]
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


# ---------------------------------------------------------------------
# REVIEW FIGURES AND RUNNER
# ---------------------------------------------------------------------

def save_checkpoint_figure(image, cell_prob, boundary_prob, labels,
                           output_path, recording, frame_index):
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Input")
    axes[1].imshow(cell_prob, cmap="inferno", vmin=0, vmax=1)
    axes[1].set_title("Cell probability")
    axes[2].imshow(boundary_prob, cmap="viridis", vmin=0, vmax=1)
    axes[2].set_title("Boundary probability")
    axes[3].imshow(image, cmap="gray")
    edge = find_boundaries(labels, mode="outer")
    axes[3].imshow(np.ma.masked_where(~edge, edge), cmap="autumn", alpha=0.95)
    axes[3].set_title(f"Tracked instances: {len(np.unique(labels[labels > 0]))}")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{recording} | frame {frame_index}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_marker_figure(cell_prob, boundary_prob, center_map,
                       output_path, recording, frame_index):
    """Save instance-center diagnostics (centers reconstructed from final labels)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(cell_prob, cmap="inferno", vmin=0, vmax=1)
    axes[0].set_title("Cell probability")
    axes[1].imshow(boundary_prob, cmap="viridis", vmin=0, vmax=1)
    axes[1].set_title("Boundary probability")
    axes[2].imshow(cell_prob, cmap="gray", vmin=0, vmax=1)
    center_y, center_x = np.nonzero(center_map)
    axes[2].scatter(center_x, center_y, s=12, c="red")
    axes[2].set_title(f"Instance centers: {len(center_y)}")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{recording} | marker diagnostics | frame {frame_index}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_recording(nd2_path, frames, model, device):
    recording = nd2_path.stem
    print(f"\nProcessing {recording}", flush=True)

    out = OUTPUT_DIR / recording
    mask_dir = out / "instance_masks"
    review_dir = out / "review_checkpoints"
    marker_dir = out / "marker_diagnostics"
    mask_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)
    if SAVE_MARKER_MAPS:
        marker_dir.mkdir(parents=True, exist_ok=True)

    tracker = TrackManager()
    previous_image = None
    previous_labels = None

    with torch.inference_mode():
        for frame_index, raw in enumerate(frames):
            image = normalize(raw)
            tensor = torch.from_numpy(image[None, None]).to(device)
            logits = model(tensor)
            if logits.shape[1] != 2:
                raise ValueError(f"Expected two U-Net outputs, got {tuple(logits.shape)}")
            probabilities = torch.sigmoid(logits)[0].cpu().numpy()
            cell_prob, boundary_prob = probabilities[0], probabilities[1]

            warped = None
            if previous_image is not None:
                warped = warp_previous_labels(previous_image, image, previous_labels)

            labels, new_ids, tracker.next_id = temporal_watershed(
                cell_prob, boundary_prob, warped, tracker.next_id
            )
            labels = tracker.update(labels, image, frame_index, new_ids)
            tracker.next_id = max(
                tracker.next_id,
                int(labels.max()) + 1 if labels.size else 1,
            )

            tiff.imwrite(
                mask_dir / f"frame_{frame_index:04d}_instances.tif",
                labels.astype(np.uint32),
            )
            if SAVE_BINARY_MASKS:
                tiff.imwrite(
                    out / f"frame_{frame_index:04d}_binary.tif",
                    (cell_prob >= CELL_THRESHOLD).astype(np.uint8),
                )
            if SAVE_PROBABILITY_MAPS:
                tiff.imwrite(
                    out / f"frame_{frame_index:04d}_cell_probability.tif",
                    cell_prob.astype(np.float32),
                )
                tiff.imwrite(
                    out / f"frame_{frame_index:04d}_boundary_probability.tif",
                    boundary_prob.astype(np.float32),
                )

            if SAVE_MARKER_MAPS and (
                (frame_index + 1) % CHECKPOINT_EVERY == 0
                or frame_index == len(frames) - 1
            ):
                # Reconstruct instance centers from final labels for visual QC.
                center_map = np.zeros(labels.shape, dtype=np.int32)
                for track_id in np.unique(labels):
                    if track_id <= 0:
                        continue
                    region = labels == track_id
                    distance = ndi.distance_transform_edt(region)
                    y, x = np.unravel_index(np.argmax(distance), distance.shape)
                    center_map[y, x] = int(track_id)
                save_marker_figure(
                    cell_prob, boundary_prob, center_map,
                    marker_dir / f"markers_frame_{frame_index:04d}.png",
                    recording, frame_index,
                )

            previous_image = image.copy()
            previous_labels = labels.copy()

            is_checkpoint = (
                (frame_index + 1) % CHECKPOINT_EVERY == 0
                or frame_index == len(frames) - 1
            )
            if is_checkpoint:
                review_path = review_dir / f"checkpoint_frame_{frame_index:04d}.png"
                save_checkpoint_figure(
                    image, cell_prob, boundary_prob, labels,
                    review_path, recording, frame_index,
                )
                print(f"Review checkpoint saved: {review_path}", flush=True)
                if PAUSE_AT_CHECKPOINTS:
                    answer = input("Inspect checkpoint. Enter = continue, q = stop: ").strip().lower()
                    if answer == "q":
                        print("Stopped by user.")
                        break

            if (frame_index + 1) % 25 == 0 or frame_index == len(frames) - 1:
                print(
                    f"  {frame_index + 1}/{len(frames)} frames | "
                    f"{len(tracker.tracks)} tracks seen",
                    flush=True,
                )

    tracker.write_csvs(out)
    print(f"Saved recording results to: {out}", flush=True)


def main():
    nd2_files = find_nd2_files()
    roi_directory, mask_files = collect_roi_source_files()
    data = load_recording_data(nd2_files)
    annotation, frameindex = load_optional_tiff_annotations(data)

    print(f"Original ROI/ZIP source directory: {roi_directory}")
    print("Original ROI/ZIP files are located but are not used as temporal track IDs.")
    if annotation:
        print("Exported TIFF annotations were loaded and checked against the recordings.")

    model, device = load_model()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for nd2_path in nd2_files:
        run_recording(nd2_path, data[nd2_path.stem], model, device)

    print(f"\nFinished. Results are in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
