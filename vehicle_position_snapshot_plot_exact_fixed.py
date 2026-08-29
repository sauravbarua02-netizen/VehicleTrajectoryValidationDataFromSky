"""
DataFromSky Trajectory Physical Validity Analysis
==================================================

This script started as a vehicle-position snapshot plotter and has been
EXTENDED (not rewritten) into a seven-criteria physical-validity / internal
consistency framework for DataFromSky trajectory exports.

ORIGINAL FUNCTIONALITY (preserved):
- load_data(), compute_global_time()
- interpolate_vehicle_position(), get_snapshot_positions()
- create_type_style(), format_snapshot_time()
- plot_snapshot() (extended, see "MODIFICATIONS" below)
- Excel export of per-snapshot vehicle positions

WHAT WAS ADDED:
1. Random selection of 10 snapshot timestamps (RANDOM_SEED = 42) instead of
   the previous hard-coded SNAPSHOT_SECONDS list.
2. A vehicle-dimension lookup table (assumed / representative dimensions).
3. A lightweight heading estimate per vehicle (from consecutive x,y
   observations) used ONLY to project vehicle-pair separation into an
   approximate longitudinal/lateral decomposition. This is NOT a true
   road-relative (s, l) transformation -- no road geometry is invented.
   This is clearly documented as an assumption everywhere it is used.
4. Criterion 1 - vehicle overlap check (oriented rectangle approximation).
5. Criterion 2 - minimum lateral gap.
6. Criterion 3 - minimum longitudinal gap.
7. Criterion 4 - speed plausibility (full trajectory).
8. Criterion 5 - acceleration plausibility (full trajectory).
9. Criterion 6 - position-derived speed consistency (full trajectory).
10. Criterion 7 - position-derived acceleration consistency (full trajectory).
11. Additional plots (distributions, vs-time, consistency scatter/error).
12. A 13-sheet Excel workbook with detailed results, data-quality report and
    methodology/assumptions documentation.
13. A restructured output directory: output/figures and output/excel.

A full "MODIFICATIONS SUMMARY" is printed to the console at the end of the
run, and is also written to the Methodology sheet of the Excel workbook.

Input data assumptions (original, preserved):
- Sheets: Sheet_1 and Sheet_2
- Required columns:
    Track ID, Type, Entry Time [s], Time [s], x [m], y [m]
- Additional columns used where available (new):
    Speed [km/h], Tan. Acc. [m/s2], Lat. Acc. [m/s2],
    Entry Gate, Exit Gate, Traveled Dist. [m], Avg. Speed [km/h]

If "Time [s]" is relative to each vehicle's entry:
    Global Time [s] = Entry Time [s] + Time [s]
If "Time [s]" is already global time:
    set TIME_IS_GLOBAL = True
"""

# ============================================================
# IMPORTS
# ============================================================

import os
import math
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------
# INPUT EXCEL FILE
# ------------------------------------------------------------

FILE_PATH = os.path.join(
    SCRIPT_DIR,
    "2.cross_test2_pivoted.xlsx"
)

SHEETS = [
    "Sheet_1",
    "Sheet_2"
]

# ------------------------------------------------------------
# TIME SETTING (original)
# ------------------------------------------------------------

TIME_IS_GLOBAL = False

# ------------------------------------------------------------
# RANDOM SNAPSHOT SELECTION (NEW)
# ------------------------------------------------------------
#
# MODIFICATION: the previous hard-coded SNAPSHOT_SECONDS list has been
# replaced with a reproducible random selection of N_SNAPSHOTS unique
# timestamps, as requested. RANDOM_SEED guarantees the same 10 snapshots
# are produced on every run.

RANDOM_SEED = 42
N_SNAPSHOTS = 10

# Selection is performed on unique "Global Time [s]" values (the time base
# the rest of this script already uses to align vehicles across the whole
# scene). This is documented explicitly because the analysis brief refers
# to "Time [s]" values, which in this dataset are per-vehicle relative
# times; Global Time is the correct common time base for a multi-vehicle
# snapshot.

# ------------------------------------------------------------
# EXACT-MATCH TOLERANCE (original)
# ------------------------------------------------------------

EXACT_TIME_TOLERANCE_S = 1e-6

# ------------------------------------------------------------
# OUTPUT DIRECTORIES (MODIFIED)
# ------------------------------------------------------------
# MODIFICATION: output now goes to output/figures and output/excel instead
# of a single flat folder, per the requested deliverable structure.

OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
EXCEL_DIR = os.path.join(OUTPUT_DIR, "excel")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(EXCEL_DIR, exist_ok=True)

EXCEL_PATH = os.path.join(
    EXCEL_DIR,
    "DataFromSky_10_Snapshot_Physical_Validity.xlsx"
)

# ------------------------------------------------------------
# FIGURE SETTINGS (original, reused)
# ------------------------------------------------------------

FIG_DPI = 300
FIGSIZE = (9, 7)

# ------------------------------------------------------------
# VEHICLE DIMENSIONS (NEW)
# ------------------------------------------------------------
# These are ASSUMED / representative vehicle-class dimensions.
# They are NOT dimensions measured by DataFromSky.

VEHICLE_DIMENSIONS = {
    "Motorcycle":     {"length": 2.2,  "width": 0.8},
    "Car":            {"length": 4.5,  "width": 1.8},
    "Medium Vehicle": {"length": 7.0,  "width": 2.4},
    "Heavy Vehicle":  {"length": 12.0, "width": 2.5},
    "Bus":            {"length": 12.0, "width": 2.5},
}
DEFAULT_DIMENSIONS = {"length": 4.5, "width": 1.8}  # fallback = Car-like

# ------------------------------------------------------------
# COORDINATE SYSTEM LIMITATION (NEW / documented)
# ------------------------------------------------------------
# This dataset does not contain a road-relative (s, l) transformation and
# no road geometry is available or assumed. Therefore:
#   - x [m], y [m] are used as the working plane for all spatial analysis.
#   - A per-vehicle HEADING is estimated from consecutive (x, y)
#     observations and used ONLY to rotate the separation vector between
#     a vehicle pair into an approximate "along-heading" (longitudinal-like)
#     and "across-heading" (lateral-like) component.
#   - This is an approximation based on the vehicles' own observed motion,
#     NOT a true road-relative s/l coordinate and NOT an assumed lane
#     geometry. It is clearly labelled "approx." throughout outputs.
HAS_SL_COORDINATES = False

# ------------------------------------------------------------
# THRESHOLDS (NEW / documented in Methodology sheet)
# ------------------------------------------------------------

MAX_PAIR_DISTANCE_M = 60.0          # ignore pairs farther apart than this
HEADING_PARALLEL_DEG = 45.0         # "roughly same direction" for overlap/lateral
HEADING_SAMELANE_DEG = 20.0         # "same direction" for longitudinal gap
LATERAL_PROXIMITY_MARGIN_M = 5.0    # longitudinal window to call pair "side by side"
LONGITUDINAL_LANE_MARGIN_M = 1.0    # lateral window to call pair "same lane"

SPEED_JUMP_THRESHOLD_KMH = 30.0     # |dv| between consecutive obs -> investigate
SPEED_MAX_PLAUSIBLE_KMH = 150.0     # above this -> investigate
TAN_ACC_ABRUPT_THRESHOLD = 4.0      # |m/s^2| -> investigate
LAT_ACC_ABRUPT_THRESHOLD = 4.0      # |m/s^2| -> investigate
ACC_EXTREME_THRESHOLD = 8.0         # |m/s^2| -> potential data/tracking issue

SPEED_CONSISTENCY_FLAG_KMH = 10.0   # |v_xy - v_DfS| above this -> flagged
ACC_CONSISTENCY_FLAG = 3.0          # |a_xy - a_DfS| above this -> flagged
LARGE_DT_THRESHOLD_S = 1.0          # dt above this -> large gap, derivative flagged


# ============================================================
# DATA LOADING  (ORIGINAL, EXTENDED)
# ============================================================
# MODIFICATION: numeric_columns / required_columns extended to include
# Speed [km/h], Tan. Acc. [m/s2], Lat. Acc. [m/s2] where present. These
# are OPTIONAL (a warning is issued and dependent criteria are skipped if
# absent) so the original file-loading behaviour is not broken for inputs
# that lack them.

def load_data(file_path, sheets, data_quality_log):
    """
    Read the selected Excel sheets and combine them.
    """

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            "\nExcel file was not found.\n\n"
            f"Expected location:\n{file_path}\n\n"
            "Please make sure the input Excel file is in the same folder "
            "as this Python script."
        )

    print(f"\nInput Excel file:\n{file_path}")

    dfs = []
    for sheet in sheets:
        print(f"Reading sheet: {sheet}")
        try:
            df = pd.read_excel(file_path, sheet_name=sheet)
        except ValueError as e:
            raise ValueError(
                f"\nCould not read sheet '{sheet}'.\n"
                f"Available sheets can be checked in the Excel file.\n\n"
                f"Original error:\n{e}"
            )
        df["Source Sheet"] = sheet
        dfs.append(df)

    if not dfs:
        raise ValueError("No Excel sheets were loaded.")

    data = pd.concat(dfs, ignore_index=True)
    data.columns = [str(c).strip() for c in data.columns]

    original_row_count = len(data)
    data_quality_log["original_row_count"] = original_row_count

    # --------------------------------------------------------
    # Required columns (original)
    # --------------------------------------------------------

    # BUGFIX: raw "Type" values in this dataset carry leading/trailing
    # whitespace (e.g. " Motorcycle" instead of "Motorcycle"). Left
    # unstripped, this silently broke every downstream exact-match on
    # Type: get_dimensions() always fell back to DEFAULT_DIMENSIONS
    # (Car-like 4.5m x 1.8m) for ALL vehicle types regardless of actual
    # class, the Vehicle_Type_Summary sheet's `data["Type"] == vt` filter
    # never matched anything, and groupby("Type") could fragment types
    # with inconsistent spacing into separate groups. Stripping once here,
    # right after load, fixes every one of these downstream sites at once.
    if "Type" in data.columns:
        data["Type"] = data["Type"].astype(str).str.strip()

    required_columns = ["Track ID", "Type", "Time [s]", "x [m]", "y [m]"]
    if not TIME_IS_GLOBAL:
        required_columns.append("Entry Time [s]")

    missing = [c for c in required_columns if c not in data.columns]
    if missing:
        raise ValueError(
            "\nThe following required columns are missing:\n"
            + "\n".join(f"  - {c}" for c in missing)
            + "\n\nAvailable columns are:\n"
            + "\n".join(f"  - {c}" for c in data.columns)
        )

    # --------------------------------------------------------
    # NEW: optional columns used by Criteria 4-7
    # --------------------------------------------------------

    optional_columns = ["Speed [km/h]", "Tan. Acc. [m/s2]", "Lat. Acc. [m/s2]"]
    missing_optional = [c for c in optional_columns if c not in data.columns]
    for c in missing_optional:
        print(f"WARNING: optional column '{c}' not found. "
              f"Criteria that depend on it will be skipped.")
    data_quality_log["missing_optional_columns"] = missing_optional

    # --------------------------------------------------------
    # Convert numerical fields (original + NEW optional numeric cols)
    # --------------------------------------------------------

    numeric_columns = ["Track ID", "Time [s]", "x [m]", "y [m]"]
    if "Entry Time [s]" in data.columns:
        numeric_columns.append("Entry Time [s]")
    for c in optional_columns:
        if c in data.columns:
            numeric_columns.append(c)

    for col in numeric_columns:
        before_non_numeric = data[col].apply(
            lambda v: not (isinstance(v, (int, float, np.integer, np.floating)))
        ).sum() if data[col].dtype == object else 0
        data[col] = pd.to_numeric(data[col], errors="coerce")
        if before_non_numeric:
            data_quality_log.setdefault("non_numeric_coerced", {})[col] = int(before_non_numeric)

    # --------------------------------------------------------
    # NEW: duplicate Track ID + Time records
    # --------------------------------------------------------

    dup_subset = ["Track ID", "Time [s]"]
    duplicate_mask = data.duplicated(subset=dup_subset, keep="first")
    data_quality_log["duplicate_records"] = int(duplicate_mask.sum())
    if duplicate_mask.sum() > 0:
        print(f"WARNING: {int(duplicate_mask.sum()):,} duplicate "
              f"(Track ID, Time [s]) records found and removed (kept first).")
        data = data.loc[~duplicate_mask].copy()

    # --------------------------------------------------------
    # Remove rows with missing essential data (original)
    # --------------------------------------------------------

    before_count = len(data)
    missing_track = data["Track ID"].isna().sum()
    missing_type = data["Type"].isna().sum()
    missing_time = data["Time [s]"].isna().sum()
    missing_xy = (data["x [m]"].isna() | data["y [m]"].isna()).sum()

    data_quality_log["missing_track_id"] = int(missing_track)
    data_quality_log["missing_type"] = int(missing_type)
    data_quality_log["missing_time"] = int(missing_time)
    data_quality_log["missing_xy"] = int(missing_xy)

    data = data.dropna(
        subset=["Track ID", "Type", "Time [s]", "x [m]", "y [m]"]
    ).copy()

    after_count = len(data)
    removed = before_count - after_count
    data_quality_log["rows_removed_missing_essential"] = int(removed)
    if removed > 0:
        print(f"Removed {removed:,} rows with missing essential values.")

    data_quality_log["cleaned_row_count"] = len(data)

    return data


# ============================================================
# GLOBAL TIME (original, unchanged)
# ============================================================

def compute_global_time(data):
    """
    Create a global time column.
    """
    data = data.copy()

    if TIME_IS_GLOBAL:
        data["Global Time [s]"] = data["Time [s]"]
    else:
        data["Global Time [s]"] = data["Entry Time [s]"] + data["Time [s]"]

    data = data.dropna(subset=["Global Time [s]"]).copy()

    return data


# ============================================================
# NEW: HEADING ESTIMATION
# ============================================================

def estimate_headings(data):
    """
    Estimate a per-observation heading angle [rad] for every vehicle from
    consecutive (x, y) observations of that vehicle, sorted by Global Time.

    This is used only as an approximate local direction of travel, to
    decompose vehicle-pair separation into an along-heading / across-heading
    pair (approx. longitudinal / lateral). It is NOT a road-relative
    coordinate system and no road geometry is assumed.

    For the first observation of a track, the heading of the following
    segment is used (forward fill). For consecutive duplicate positions
    (zero displacement), the heading is carried forward from the previous
    valid segment.
    """
    data = data.sort_values(["Track ID", "Global Time [s]"]).reset_index(drop=True)
    heading = np.full(len(data), np.nan)

    for track_id, idx in data.groupby("Track ID").groups.items():
        idx = np.array(idx)
        if len(idx) < 2:
            heading[idx] = 0.0
            continue
        xs = data.loc[idx, "x [m]"].to_numpy(dtype=float)
        ys = data.loc[idx, "y [m]"].to_numpy(dtype=float)
        dx = np.diff(xs)
        dy = np.diff(ys)
        seg_heading = np.arctan2(dy, dx)

        # Handle near-zero displacement segments: carry previous heading
        seg_len = np.hypot(dx, dy)
        for k in range(1, len(seg_heading)):
            if seg_len[k] < 1e-6:
                seg_heading[k] = seg_heading[k - 1]

        point_heading = np.empty(len(idx))
        point_heading[:-1] = seg_heading
        point_heading[-1] = seg_heading[-1] if len(seg_heading) > 0 else 0.0
        # first point uses first segment heading (already point_heading[0])
        heading[idx] = point_heading

    data["Heading [rad]"] = heading
    return data


# ============================================================
# NEW: RANDOM SNAPSHOT SELECTION
# ============================================================

def select_random_snapshots(data, random_seed=RANDOM_SEED, n_snapshots=N_SNAPSHOTS):
    """
    Randomly select n_snapshots unique Global Time [s] values.

    Steps (per spec):
      - remove invalid/missing time values (already done upstream)
      - identify unique timestamps
      - verify at least n_snapshots unique timestamps exist
      - use a fixed random seed for reproducibility
    """
    unique_times = np.sort(data["Global Time [s]"].dropna().unique())

    if len(unique_times) < n_snapshots:
        raise ValueError(
            f"Only {len(unique_times)} unique timestamps are available, "
            f"but {n_snapshots} snapshots were requested."
        )

    rng = np.random.default_rng(random_seed)
    selected = rng.choice(unique_times, size=n_snapshots, replace=False)
    selected = np.sort(selected)

    return selected.tolist()


# ============================================================
# SNAPSHOT INTERPOLATION (ORIGINAL, EXTENDED)
# ============================================================
# MODIFICATION: also interpolates Speed [km/h], Tan. Acc. [m/s2],
# Lat. Acc. [m/s2] and Heading [rad] where available, so the snapshot
# tables can report kinematic state, not just position.

EXTRA_INTERP_FIELDS = ["Speed [km/h]", "Tan. Acc. [m/s2]", "Lat. Acc. [m/s2]", "Heading [rad]"]


def interpolate_vehicle_position(vehicle_df, target_time, exact_tolerance=1e-6):
    """
    Calculate the vehicle position (and kinematic fields) at an exact
    target time.

    Method:
    1. If an observation exists at the target time, use that observation.
    2. Otherwise, find t_before <= target_time <= t_after and linearly
       interpolate x, y (and, where available, Speed / Tan. Acc. /
       Lat. Acc. / Heading).
    3. If the target time is outside the vehicle's observed time range,
       return None.

    No extrapolation is performed.
    """

    vehicle_df = vehicle_df.sort_values("Global Time [s]").reset_index(drop=True)
    if vehicle_df.empty:
        return None

    times = vehicle_df["Global Time [s]"].to_numpy(dtype=float)
    x_values = vehicle_df["x [m]"].to_numpy(dtype=float)
    y_values = vehicle_df["y [m]"].to_numpy(dtype=float)

    extra_arrays = {}
    for field in EXTRA_INTERP_FIELDS:
        if field in vehicle_df.columns:
            extra_arrays[field] = vehicle_df[field].to_numpy(dtype=float)

    min_time = np.min(times)
    max_time = np.max(times)

    if target_time < min_time - exact_tolerance:
        return None
    if target_time > max_time + exact_tolerance:
        return None

    # --- Exact observation ---
    exact_indices = np.where(np.isclose(times, target_time, atol=exact_tolerance, rtol=0))[0]
    if len(exact_indices) > 0:
        idx = exact_indices[0]
        row = vehicle_df.iloc[idx].copy()
        row["Snapshot Time [s]"] = target_time
        row["Position Method"] = "Observed"
        row["Interpolation Weight"] = 0.0
        row["Previous Time [s]"] = times[idx]
        row["Next Time [s]"] = times[idx]
        row["Previous x [m]"] = x_values[idx]
        row["Previous y [m]"] = y_values[idx]
        row["Next x [m]"] = x_values[idx]
        row["Next y [m]"] = y_values[idx]
        row["Time Difference [s]"] = times[idx] - target_time
        return row

    # --- Surrounding observations ---
    idx_after = np.searchsorted(times, target_time, side="right")
    idx_before = idx_after - 1
    if idx_before < 0 or idx_after >= len(times):
        return None

    t_before, t_after = times[idx_before], times[idx_after]
    x_before, x_after = x_values[idx_before], x_values[idx_after]
    y_before, y_after = y_values[idx_before], y_values[idx_after]

    dt = t_after - t_before
    if dt <= 0:
        return None

    weight = (target_time - t_before) / dt
    x_interp = x_before + weight * (x_after - x_before)
    y_interp = y_before + weight * (y_after - y_before)

    row = vehicle_df.iloc[idx_before].copy()
    row["x [m]"] = x_interp
    row["y [m]"] = y_interp
    row["Snapshot Time [s]"] = target_time
    row["Position Method"] = "Interpolated"
    row["Interpolation Weight"] = weight
    row["Previous Time [s]"] = t_before
    row["Next Time [s]"] = t_after
    row["Previous x [m]"] = x_before
    row["Previous y [m]"] = y_before
    row["Next x [m]"] = x_after
    row["Next y [m]"] = y_after
    row["Time Difference [s]"] = 0.0

    for field, arr in extra_arrays.items():
        v_before, v_after = arr[idx_before], arr[idx_after]
        if np.isnan(v_before) or np.isnan(v_after):
            row[field] = v_before if not np.isnan(v_before) else v_after
        else:
            if field == "Heading [rad]":
                # circular interpolation
                s = math.sin(v_before) + weight * (math.sin(v_after) - math.sin(v_before))
                c = math.cos(v_before) + weight * (math.cos(v_after) - math.cos(v_before))
                row[field] = math.atan2(s, c)
            else:
                row[field] = v_before + weight * (v_after - v_before)

    return row


def get_snapshot_positions(data, target_time):
    """
    Calculate exact vehicle positions (and kinematic state) at one
    snapshot time. Every Track ID is processed independently.
    """
    results = []
    for track_id, vehicle_df in data.groupby("Track ID", sort=False):
        result = interpolate_vehicle_position(
            vehicle_df=vehicle_df,
            target_time=target_time,
            exact_tolerance=EXACT_TIME_TOLERANCE_S
        )
        if result is not None:
            results.append(result)

    if not results:
        return pd.DataFrame()

    snapshot_df = pd.DataFrame(results)
    snapshot_df.insert(0, "Snapshot Time [s]", snapshot_df.pop("Snapshot Time [s]"))
    snapshot_df = snapshot_df.sort_values("Track ID").reset_index(drop=True)

    return snapshot_df


# ============================================================
# VEHICLE TYPE COLORS / MARKERS (original, unchanged)
# ============================================================

def create_type_style(type_values):
    type_values = sorted([str(v) for v in type_values], key=lambda x: x.lower())
    cmap = plt.get_cmap("tab10")
    marker_list = ["o", "s", "^", "D", "v", "<", ">", "P", "X", "*", "h", "p", "8"]

    styles = {}
    for i, vehicle_type in enumerate(type_values):
        styles[vehicle_type] = {
            "color": cmap(i % 10),
            "marker": marker_list[i % len(marker_list)],
        }
    return styles


def format_snapshot_time(snapshot_time):
    return f"{snapshot_time:.6f}".replace(".", "_")


def get_dimensions(vehicle_type):
    # Defense-in-depth: Type is stripped once centrally in load_data(), but
    # .strip() here too in case this is ever called with a raw, unstripped
    # value from elsewhere.
    return VEHICLE_DIMENSIONS.get(str(vehicle_type).strip(), DEFAULT_DIMENSIONS)


# ============================================================
# NEW: OVERLAP / LATERAL GAP / LONGITUDINAL GAP (CRITERIA 1-3)
# ============================================================

def _angle_diff_deg(a1, a2):
    """Smallest absolute difference between two angles [rad], in degrees,
    treating headings 180 deg apart as 'same line' (0-90 deg range)."""
    if np.isnan(a1) or np.isnan(a2):
        return np.nan
    diff = abs((a1 - a2 + math.pi) % (2 * math.pi) - math.pi)
    diff_deg = math.degrees(diff)
    if diff_deg > 90:
        diff_deg = 180 - diff_deg
    return diff_deg


def rectangle_corners(x, y, heading, length, width):
    """Corners of an oriented rectangle footprint centered at (x, y)."""
    hl, hw = length / 2.0, width / 2.0
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    c, s = math.cos(heading), math.sin(heading)
    rot = np.array([[c, -s], [s, c]])
    world = local @ rot.T + np.array([x, y])
    return world


def sat_overlap(corners1, corners2):
    """Separating Axis Theorem overlap test for two convex (rectangle) polygons.
    Returns (overlap: bool, min_gap: float) where min_gap < 0 means overlap depth,
    and min_gap >= 0 is the minimum separating-axis gap (approx. clearance)."""
    def edges_axes(corners):
        axes = []
        n = len(corners)
        for i in range(n):
            p1, p2 = corners[i], corners[(i + 1) % n]
            edge = p2 - p1
            normal = np.array([-edge[1], edge[0]])
            norm = np.linalg.norm(normal)
            if norm > 1e-9:
                axes.append(normal / norm)
        return axes

    axes = edges_axes(corners1) + edges_axes(corners2)
    min_gap = -np.inf
    for axis in axes:
        proj1 = corners1 @ axis
        proj2 = corners2 @ axis
        gap = max(proj2.min() - proj1.max(), proj1.min() - proj2.max())
        min_gap = max(min_gap, gap)

    overlap = min_gap < 0
    return overlap, min_gap


def analyze_snapshot_pairs(snapshot_df, snapshot_number, target_time):
    """
    Perform Criteria 1-3 pairwise analysis for ONE snapshot.

    Returns three lists of dict records: overlap_rows, lateral_rows,
    longitudinal_rows.
    """
    overlap_rows, lateral_rows, longitudinal_rows = [], [], []

    rows = snapshot_df.dropna(subset=["x [m]", "y [m]", "Track ID", "Type"]).reset_index(drop=True)
    n = len(rows)

    for i in range(n):
        for j in range(i + 1, n):
            vi, vj = rows.iloc[i], rows.iloc[j]

            xi, yi = float(vi["x [m]"]), float(vi["y [m]"])
            xj, yj = float(vj["x [m]"]), float(vj["y [m]"])

            center_dist = math.hypot(xj - xi, yj - yi)
            if center_dist > MAX_PAIR_DISTANCE_M:
                continue

            dims_i = get_dimensions(vi["Type"])
            dims_j = get_dimensions(vj["Type"])
            Li, Wi = dims_i["length"], dims_i["width"]
            Lj, Wj = dims_j["length"], dims_j["width"]

            hi = vi.get("Heading [rad]", np.nan)
            hj = vj.get("Heading [rad]", np.nan)
            heading_diff = _angle_diff_deg(hi, hj)
            heading_available = not (np.isnan(hi) or np.isnan(hj))

            # ---------------- CRITERION 1: OVERLAP ----------------
            if heading_available:
                corners_i = rectangle_corners(xi, yi, hi, Li, Wi)
                corners_j = rectangle_corners(xj, yj, hj, Lj, Wj)
                overlap_bool, separation = sat_overlap(corners_i, corners_j)
                if overlap_bool:
                    status = "Potential overlap"
                else:
                    status = "No overlap detected"
                reason = "Oriented-rectangle footprint (heading-based), representative dimensions."
            else:
                # fallback: axis-aligned bounding box on raw x,y
                half_extent_i = math.hypot(Li, Wi) / 2.0
                half_extent_j = math.hypot(Lj, Wj) / 2.0
                separation = center_dist - (half_extent_i + half_extent_j)
                overlap_bool = separation < 0
                status = "Cannot determine conclusively"
                reason = "Heading unavailable; circumscribed-circle approximation used."

            overlap_rows.append({
                "Snapshot": snapshot_number,
                "Time [s]": target_time,
                "Track ID 1": vi["Track ID"], "Track ID 2": vj["Track ID"],
                "Type 1": vi["Type"], "Type 2": vj["Type"],
                "x1": xi, "y1": yi, "x2": xj, "y2": yj,
                "Length 1 [m]": Li, "Width 1 [m]": Wi,
                "Length 2 [m]": Lj, "Width 2 [m]": Wj,
                "Heading diff [deg] (approx.)": heading_diff,
                "Separation [m]": separation,
                "Overlap status": status,
                "Reason / assumption": reason,
            })

            if not heading_available:
                # Cannot decompose into longitudinal/lateral without heading
                continue

            # Approximate longitudinal (along mean heading) / lateral
            # (across mean heading) decomposition of the separation vector.
            mean_heading = math.atan2(
                math.sin(hi) + math.sin(hj), math.cos(hi) + math.cos(hj)
            )
            c, s = math.cos(mean_heading), math.sin(mean_heading)
            dx, dy = xj - xi, yj - yi
            ds = dx * c + dy * s          # approx. longitudinal separation
            dl = -dx * s + dy * c          # approx. lateral separation

            # ---------------- CRITERION 2: LATERAL GAP ----------------
            if heading_diff <= HEADING_PARALLEL_DEG and abs(ds) <= (Li + Lj) / 2.0 + LATERAL_PROXIMITY_MARGIN_M:
                lateral_gap = abs(dl) - (Wi + Wj) / 2.0
                lateral_rows.append({
                    "Snapshot": snapshot_number,
                    "Time [s]": target_time,
                    "Track ID 1": vi["Track ID"], "Track ID 2": vj["Track ID"],
                    "Type 1": vi["Type"], "Type 2": vj["Type"],
                    "Lateral center distance [m] (approx.)": abs(dl),
                    "Width 1 [m]": Wi, "Width 2 [m]": Wj,
                    "Lateral gap [m]": lateral_gap,
                })

            # ---------------- CRITERION 3: LONGITUDINAL GAP ----------------
            if heading_diff <= HEADING_SAMELANE_DEG and abs(dl) <= (Wi + Wj) / 2.0 + LONGITUDINAL_LANE_MARGIN_M:
                longitudinal_gap = abs(ds) - (Li + Lj) / 2.0
                if ds >= 0:
                    leading_id, following_id = vj["Track ID"], vi["Track ID"]
                    leading_type, following_type = vj["Type"], vi["Type"]
                else:
                    leading_id, following_id = vi["Track ID"], vj["Track ID"]
                    leading_type, following_type = vi["Type"], vj["Type"]
                longitudinal_rows.append({
                    "Snapshot": snapshot_number,
                    "Time [s]": target_time,
                    "Leading Track ID": leading_id, "Following Track ID": following_id,
                    "Leading Type": leading_type, "Following Type": following_type,
                    "Longitudinal center distance [m] (approx.)": abs(ds),
                    "Length (leading) [m]": Li if leading_id == vi["Track ID"] else Lj,
                    "Length (following) [m]": Lj if leading_id == vi["Track ID"] else Li,
                    "Longitudinal gap [m]": longitudinal_gap,
                })

    return overlap_rows, lateral_rows, longitudinal_rows


# ============================================================
# NEW: CRITERION 4 - SPEED PLAUSIBILITY (FULL TRAJECTORY)
# ============================================================

def stats_block(series):
    s = series.dropna().astype(float)
    if len(s) == 0:
        return {k: np.nan for k in
                ["count", "min", "max", "mean", "median", "std", "p5", "p95"]}
    return {
        "count": len(s),
        "min": s.min(), "max": s.max(), "mean": s.mean(),
        "median": s.median(), "std": s.std(),
        "p5": s.quantile(0.05), "p95": s.quantile(0.95),
    }


def analyze_speed_plausibility(data):
    """Criterion 4. Uses the FULL trajectory dataset."""
    if "Speed [km/h]" not in data.columns:
        return None

    df = data.sort_values(["Track ID", "Global Time [s]"]).copy()

    overall_stats = stats_block(df["Speed [km/h]"])
    by_type_stats = {
        t: stats_block(g["Speed [km/h]"]) for t, g in df.groupby("Type")
    }

    # Consecutive speed change per track (jump detection)
    df["Speed change [km/h]"] = df.groupby("Track ID")["Speed [km/h]"].diff()

    def flag_row(row):
        spd = row["Speed [km/h]"]
        chg = row["Speed change [km/h]"]
        if pd.isna(spd):
            return "Normal"
        if spd < 0:
            return "Potential data or tracking issue"
        if spd > SPEED_MAX_PLAUSIBLE_KMH:
            return "Potential data or tracking issue"
        if pd.notna(chg) and abs(chg) > SPEED_JUMP_THRESHOLD_KMH:
            return "Unusual / investigate"
        return "Normal"

    df["Plausibility flag"] = df.apply(flag_row, axis=1)

    suspicious = df[df["Plausibility flag"] != "Normal"][
        ["Track ID", "Type", "Global Time [s]", "Speed [km/h]",
         "Speed change [km/h]", "Plausibility flag"]
    ].rename(columns={"Global Time [s]": "Time [s]"})

    return {
        "overall": overall_stats,
        "by_type": by_type_stats,
        "full_table": df,
        "suspicious": suspicious,
    }


# ============================================================
# NEW: CRITERION 5 - ACCELERATION PLAUSIBILITY (FULL TRAJECTORY)
# ============================================================

def analyze_acceleration_plausibility(data):
    """Criterion 5. Uses the FULL trajectory dataset."""
    has_tan = "Tan. Acc. [m/s2]" in data.columns
    has_lat = "Lat. Acc. [m/s2]" in data.columns
    if not (has_tan or has_lat):
        return None

    df = data.sort_values(["Track ID", "Global Time [s]"]).copy()

    tan_overall = stats_block(df["Tan. Acc. [m/s2]"]) if has_tan else None
    lat_overall = stats_block(df["Lat. Acc. [m/s2]"]) if has_lat else None

    def flag_row(row):
        tan = row.get("Tan. Acc. [m/s2]", np.nan)
        lat = row.get("Lat. Acc. [m/s2]", np.nan)
        vals = [v for v in [tan, lat] if pd.notna(v)]
        if not vals:
            return "Normal"
        if any(abs(v) > ACC_EXTREME_THRESHOLD for v in vals):
            return "Potential data or tracking issue"
        if (pd.notna(tan) and abs(tan) > TAN_ACC_ABRUPT_THRESHOLD) or \
           (pd.notna(lat) and abs(lat) > LAT_ACC_ABRUPT_THRESHOLD):
            return "Unusual / investigate"
        return "Normal"

    df["Plausibility flag"] = df.apply(flag_row, axis=1)

    cols = ["Track ID", "Type", "Global Time [s]"]
    if has_tan:
        cols.append("Tan. Acc. [m/s2]")
    if has_lat:
        cols.append("Lat. Acc. [m/s2]")
    cols.append("Plausibility flag")

    suspicious = df[df["Plausibility flag"] != "Normal"][cols].rename(
        columns={"Global Time [s]": "Time [s]"}
    )

    return {
        "tan_overall": tan_overall,
        "lat_overall": lat_overall,
        "full_table": df,
        "suspicious": suspicious,
        "has_tan": has_tan,
        "has_lat": has_lat,
    }


# ============================================================
# NEW: CRITERIA 6 & 7 - POSITION-DERIVED CONSISTENCY
# ============================================================

def compute_position_derived_kinematics(data):
    """
    For each Track ID, using the FULL trajectory (sorted by time):
      dt, position-derived speed (Criterion 6), position-derived
      acceleration (Criterion 7).

    x/y coordinates are used (no s/l coordinates are available, see
    HAS_SL_COORDINATES / documented limitation above).
    """
    df = data.sort_values(["Track ID", "Global Time [s]"]).copy()

    df["dt [s]"] = df.groupby("Track ID")["Global Time [s]"].diff()
    df["dx [m]"] = df.groupby("Track ID")["x [m]"].diff()
    df["dy [m]"] = df.groupby("Track ID")["y [m]"].diff()
    df["distance [m]"] = np.hypot(df["dx [m]"], df["dy [m]"])

    valid_dt = df["dt [s]"] > 0
    df["Large dt flag"] = np.where(
        df["dt [s]"] > LARGE_DT_THRESHOLD_S, "Large time gap - derivative caution", ""
    )

    df["v_xy [m/s]"] = np.where(valid_dt, df["distance [m]"] / df["dt [s]"], np.nan)
    df["v_xy [km/h]"] = df["v_xy [m/s]"] * 3.6

    # Position-derived acceleration from consecutive position-derived speeds
    df["dv_xy [m/s]"] = df.groupby("Track ID")["v_xy [m/s]"].diff()
    df["a_xy [m/s2]"] = np.where(valid_dt, df["dv_xy [m/s]"] / df["dt [s]"], np.nan)

    return df


def analyze_position_speed_consistency(kin_df):
    """Criterion 6."""
    if "Speed [km/h]" not in kin_df.columns:
        return None

    df = kin_df.copy()
    df["Speed error [km/h]"] = df["v_xy [km/h]"] - df["Speed [km/h]"]
    df["Absolute speed error [km/h]"] = df["Speed error [km/h]"].abs()

    def flag_row(v):
        if pd.isna(v):
            return "N/A"
        return "Flagged" if v > SPEED_CONSISTENCY_FLAG_KMH else "Consistent"

    df["Consistency flag"] = df["Absolute speed error [km/h]"].apply(flag_row)

    valid = df["Absolute speed error [km/h]"].dropna()
    err = df["Speed error [km/h]"].dropna()

    def summarize(sub):
        e = sub["Speed error [km/h]"].dropna()
        ae = sub["Absolute speed error [km/h]"].dropna()
        if len(ae) == 0:
            return {k: np.nan for k in
                    ["MAE", "RMSE", "mean_error", "median_error", "std_error",
                     "max_abs_error", "p95_abs_error"]}
        return {
            "MAE": ae.mean(),
            "RMSE": math.sqrt((e ** 2).mean()) if len(e) else np.nan,
            "mean_error": e.mean(), "median_error": e.median(),
            "std_error": e.std(), "max_abs_error": ae.max(),
            "p95_abs_error": ae.quantile(0.95),
        }

    overall = summarize(df)
    by_type = {t: summarize(g) for t, g in df.groupby("Type")}

    return {"full_table": df, "overall": overall, "by_type": by_type}


def analyze_position_acceleration_consistency(kin_df):
    """Criterion 7."""
    if "Tan. Acc. [m/s2]" not in kin_df.columns:
        return None

    df = kin_df.copy()
    df["Acceleration error [m/s2]"] = df["a_xy [m/s2]"] - df["Tan. Acc. [m/s2]"]
    df["Absolute acceleration error [m/s2]"] = df["Acceleration error [m/s2]"].abs()

    def flag_row(v):
        if pd.isna(v):
            return "N/A"
        return "Flagged" if v > ACC_CONSISTENCY_FLAG else "Consistent"

    df["Consistency flag"] = df["Absolute acceleration error [m/s2]"].apply(flag_row)

    def summarize(sub):
        e = sub["Acceleration error [m/s2]"].dropna()
        ae = sub["Absolute acceleration error [m/s2]"].dropna()
        if len(ae) == 0:
            return {k: np.nan for k in
                    ["MAE", "RMSE", "mean_error", "median_error", "std_error",
                     "max_abs_error", "p95_abs_error"]}
        return {
            "MAE": ae.mean(),
            "RMSE": math.sqrt((e ** 2).mean()) if len(e) else np.nan,
            "mean_error": e.mean(), "median_error": e.median(),
            "std_error": e.std(), "max_abs_error": ae.max(),
            "p95_abs_error": ae.quantile(0.95),
        }

    overall = summarize(df)
    by_type = {t: summarize(g) for t, g in df.groupby("Type")}

    return {"full_table": df, "overall": overall, "by_type": by_type}


# ============================================================
# PLOTTING: SNAPSHOT PLOTS  (ORIGINAL plot_snapshot, EXTENDED)
# ============================================================
# MODIFICATION: now optionally draws approximate vehicle footprints,
# highlights potential-overlap pairs, supports fixed axis limits (for
# cross-snapshot comparability), and labels Track IDs.

def plot_snapshot(snapshot_df, target_time, type_styles, output_dir,
                   snapshot_number=None, overlap_pairs=None,
                   xlim=None, ylim=None, filename=None):
    """
    Create and save one vehicle-position plot for one exact snapshot time.
    """
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=FIGSIZE)

    if snapshot_df.empty:
        ax.text(0.5, 0.5, f"No vehicle data available\nat t = {target_time:.6f} s",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
        ax.set_title(f"Vehicle Positions at t = {target_time:.6f} s")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.grid(True, alpha=0.3)
    else:
        overlap_ids = set()
        if overlap_pairs:
            for a, b in overlap_pairs:
                overlap_ids.add(a)
                overlap_ids.add(b)

        for vehicle_type, group in snapshot_df.groupby("Type", sort=False):
            vehicle_type = str(vehicle_type)
            style = type_styles[vehicle_type]
            ax.scatter(group["x [m]"], group["y [m]"], s=28, marker=style["marker"],
                       color=style["color"], alpha=0.85, label=vehicle_type, edgecolors="none",
                       zorder=3)

        # Approximate vehicle footprints (oriented rectangles where heading known)
        for _, row in snapshot_df.iterrows():
            dims = get_dimensions(row["Type"])
            heading = row.get("Heading [rad]", np.nan)
            if pd.isna(heading):
                continue
            corners = rectangle_corners(row["x [m]"], row["y [m]"], heading,
                                         dims["length"], dims["width"])
            is_overlap = row["Track ID"] in overlap_ids
            poly = MplPolygon(corners, closed=True,
                               facecolor="red" if is_overlap else "none",
                               edgecolor="red" if is_overlap else "gray",
                               alpha=0.25 if is_overlap else 0.6,
                               linewidth=1.2 if is_overlap else 0.6, zorder=2)
            ax.add_patch(poly)

            ax.annotate(str(int(row["Track ID"])) if float(row["Track ID"]).is_integer()
                        else str(row["Track ID"]),
                        (row["x [m]"], row["y [m]"]), fontsize=6, alpha=0.8,
                        xytext=(3, 3), textcoords="offset points", zorder=4)

        title = f"Vehicle Positions at t = {target_time:.6f} s"
        if snapshot_number is not None:
            title = f"Snapshot {snapshot_number:02d} - " + title
        ax.set_title(title)
        ax.set_xlabel("x [m]  (coordinate system: DataFromSky x,y; no road-relative s/l available)")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.3)

        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)

        handles, labels = ax.get_legend_handles_labels()
        if overlap_ids:
            handles.append(MplPolygon([[0, 0]], closed=True, facecolor="red", edgecolor="red", alpha=0.25))
            labels.append("Potential overlap")
        ax.legend(handles, labels, title="Vehicle Type", loc="best", fontsize=8,
                  title_fontsize=9, frameon=True)

    plt.tight_layout()

    if filename is None:
        time_text = format_snapshot_time(target_time)
        filename = f"vehicle_positions_t_{time_text}s.png"
    output_path = os.path.join(output_dir, filename)

    plt.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot:\n{output_path}")
    return output_path


def plot_combined_snapshots(snapshot_frames_ordered, type_styles, output_dir,
                             overlap_by_snapshot, xlim, ylim):
    """NEW: one combined figure with all 10 snapshots as subplots."""
    n = len(snapshot_frames_ordered)
    ncols = 5
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.6 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for i, (snap_num, target_time, snapshot_df) in enumerate(snapshot_frames_ordered):
        ax = axes[i]
        overlap_ids = set()
        for a, b in overlap_by_snapshot.get(snap_num, []):
            overlap_ids.add(a)
            overlap_ids.add(b)

        if not snapshot_df.empty:
            for vehicle_type, group in snapshot_df.groupby("Type", sort=False):
                style = type_styles[str(vehicle_type)]
                colors = ["red" if tid in overlap_ids else style["color"]
                          for tid in group["Track ID"]]
                ax.scatter(group["x [m]"], group["y [m]"], s=10, marker=style["marker"],
                           color=colors, alpha=0.85, edgecolors="none")

        ax.set_title(f"Snap {snap_num:02d}\nt={target_time:.2f}s", fontsize=9)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.25)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle("All 10 Selected Snapshots (combined view, x/y coordinates)", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    output_path = os.path.join(output_dir, "snapshots_combined.png")
    plt.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot:\n{output_path}")
    return output_path


# ============================================================
# PLOTTING: ADDITIONAL PLOTS (NEW, Plots A-M)
# ============================================================

def _save(fig, output_dir, filename):
    path = os.path.join(output_dir, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot:\n{path}")
    return path


def plot_gap_vs_time(times, values, ylabel, title, filename, output_dir, color="tab:blue"):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(times, values, marker="o", color=color)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="red", linestyle="--", linewidth=0.8, alpha=0.6)
    return _save(fig, output_dir, filename)


def plot_overlap_count(times, counts, output_dir):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([f"{t:.1f}" for t in times], counts, color="tab:red", alpha=0.75)
    ax.set_xlabel("Snapshot Time [s]")
    ax.set_ylabel("Number of potential overlaps")
    ax.set_title("Plot C - Potential Overlap Count by Snapshot")
    ax.grid(True, alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return _save(fig, output_dir, "plot_C_overlap_count_by_snapshot.png")


def plot_distribution(series, xlabel, title, filename, output_dir, color="tab:blue"):
    s = series.dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    if len(s) > 0:
        ax.hist(s, bins=50, color=color, alpha=0.8, edgecolor="white")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis="y")
    return _save(fig, output_dir, filename)


def plot_vs_time(df, time_col, value_col, ylabel, title, filename, output_dir, color="tab:blue"):
    fig, ax = plt.subplots(figsize=(9, 5))
    sub = df.dropna(subset=[time_col, value_col])
    if len(sub) > 0:
        ax.scatter(sub[time_col], sub[value_col], s=3, alpha=0.35, color=color)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return _save(fig, output_dir, filename)


def plot_consistency_scatter(df, x_col, y_col, xlabel, ylabel, title, filename, output_dir):
    fig, ax = plt.subplots(figsize=(7, 7))
    sub = df.dropna(subset=[x_col, y_col])
    if len(sub) > 0:
        ax.scatter(sub[x_col], sub[y_col], s=4, alpha=0.3, color="tab:blue")
        lims = [min(sub[x_col].min(), sub[y_col].min()), max(sub[x_col].max(), sub[y_col].max())]
        ax.plot(lims, lims, color="red", linestyle="--", linewidth=1.2, label="1:1 reference")
        ax.legend()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return _save(fig, output_dir, filename)


def plot_error_distribution(series, xlabel, title, filename, output_dir, color="tab:orange"):
    return plot_distribution(series, xlabel, title, filename, output_dir, color=color)


def plot_speed_summary_by_type(speed_result, output_dir):
    if speed_result is None:
        return None
    types = list(speed_result["by_type"].keys())
    means = [speed_result["by_type"][t]["mean"] for t in types]
    stds = [speed_result["by_type"][t]["std"] for t in types]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(types, means, yerr=stds, capsize=4, color="tab:blue", alpha=0.8)
    ax.set_ylabel("Mean speed [km/h] (error bars = std. dev.)")
    ax.set_title("Speed Summary by Vehicle Type")
    ax.grid(True, alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return _save(fig, output_dir, "speed_summary_by_type.png")


# ============================================================
# EXCEL EXPORT (MODIFIED / EXTENDED to 13 sheets)
# ============================================================

def series_stats_to_df(stats_dict, label_col="Statistic"):
    return pd.DataFrame(
        [{label_col: k, "Value": v} for k, v in stats_dict.items()]
    )


def export_excel(context):
    """
    Export the full 13-sheet workbook.
    context: dict with all the intermediate results computed in main().
    """
    os.makedirs(EXCEL_DIR, exist_ok=True)

    with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:

        # ---------------- Sheet 1: Summary ----------------
        summary_rows = [
            ("Number of snapshots", N_SNAPSHOTS),
            ("Random seed", RANDOM_SEED),
            ("Number of unique vehicles", context["n_unique_vehicles"]),
            ("Number of vehicle observations", context["n_observations"]),
            ("Number of vehicle pairs evaluated (overlap)", len(context["overlap_df"])),
            ("Number of potential overlaps",
             int((context["overlap_df"]["Overlap status"] == "Potential overlap").sum())
             if len(context["overlap_df"]) else 0),
            ("Minimum lateral gap [m]",
             context["lateral_df"]["Lateral gap [m]"].min() if len(context["lateral_df"]) else np.nan),
            ("Minimum longitudinal gap [m]",
             context["longitudinal_df"]["Longitudinal gap [m]"].min() if len(context["longitudinal_df"]) else np.nan),
        ]

        if context["speed_result"] is not None:
            o = context["speed_result"]["overall"]
            summary_rows += [
                ("Speed - minimum [km/h]", o["min"]), ("Speed - maximum [km/h]", o["max"]),
                ("Speed - mean [km/h]", o["mean"]), ("Speed - median [km/h]", o["median"]),
                ("Speed - std dev [km/h]", o["std"]), ("Speed - 95th percentile [km/h]", o["p95"]),
            ]

        if context["accel_result"] is not None:
            if context["accel_result"]["tan_overall"] is not None:
                t = context["accel_result"]["tan_overall"]
                summary_rows += [
                    ("Tan. Acc. - minimum [m/s2]", t["min"]), ("Tan. Acc. - maximum [m/s2]", t["max"]),
                    ("Tan. Acc. - mean [m/s2]", t["mean"]), ("Tan. Acc. - 95th percentile [m/s2]", t["p95"]),
                ]
            if context["accel_result"]["lat_overall"] is not None:
                l = context["accel_result"]["lat_overall"]
                summary_rows += [
                    ("Lat. Acc. - minimum [m/s2]", l["min"]), ("Lat. Acc. - maximum [m/s2]", l["max"]),
                    ("Lat. Acc. - mean [m/s2]", l["mean"]), ("Lat. Acc. - 95th percentile [m/s2]", l["p95"]),
                ]

        if context["speed_consistency"] is not None:
            sc = context["speed_consistency"]["overall"]
            summary_rows += [
                ("Position-speed consistency MAE [km/h]", sc["MAE"]),
                ("Position-speed consistency RMSE [km/h]", sc["RMSE"]),
                ("Position-speed consistency mean error [km/h]", sc["mean_error"]),
                ("Position-speed consistency median error [km/h]", sc["median_error"]),
                ("Position-speed consistency max abs error [km/h]", sc["max_abs_error"]),
                ("Position-speed consistency 95th pct abs error [km/h]", sc["p95_abs_error"]),
            ]

        if context["accel_consistency"] is not None:
            ac = context["accel_consistency"]["overall"]
            summary_rows += [
                ("Position-acceleration consistency MAE [m/s2]", ac["MAE"]),
                ("Position-acceleration consistency RMSE [m/s2]", ac["RMSE"]),
                ("Position-acceleration consistency mean error [m/s2]", ac["mean_error"]),
                ("Position-acceleration consistency median error [m/s2]", ac["median_error"]),
                ("Position-acceleration consistency max abs error [m/s2]", ac["max_abs_error"]),
                ("Position-acceleration consistency 95th pct abs error [m/s2]", ac["p95_abs_error"]),
            ]

        pd.DataFrame(summary_rows, columns=["Metric", "Value"]).to_excel(
            writer, sheet_name="Summary", index=False)

        # ---------------- Sheet 2: Selected_Snapshots ----------------
        pd.DataFrame({
            "Snapshot number": list(range(1, N_SNAPSHOTS + 1)),
            "Time [s]": context["snapshot_times"],
        }).to_excel(writer, sheet_name="Selected_Snapshots", index=False)

        # ---------------- Sheet 3: Snapshot_Vehicles ----------------
        context["snapshot_vehicles_df"].to_excel(writer, sheet_name="Snapshot_Vehicles", index=False)

        # ---------------- Sheet 4: Overlap_Check ----------------
        context["overlap_df"].to_excel(writer, sheet_name="Overlap_Check", index=False)

        # ---------------- Sheet 5: Lateral_Gap ----------------
        context["lateral_df"].to_excel(writer, sheet_name="Lateral_Gap", index=False)

        # ---------------- Sheet 6: Longitudinal_Gap ----------------
        context["longitudinal_df"].to_excel(writer, sheet_name="Longitudinal_Gap", index=False)

        # ---------------- Sheet 7: Speed_Check ----------------
        if context["speed_result"] is not None:
            st = context["speed_result"]["full_table"][
                ["Track ID", "Type", "Global Time [s]", "Speed [km/h]",
                 "Speed change [km/h]", "Plausibility flag"]
            ].rename(columns={"Global Time [s]": "Time [s]"})
            st.to_excel(writer, sheet_name="Speed_Check", index=False)
        else:
            pd.DataFrame({"Note": ["Speed [km/h] column not available in input data."]}).to_excel(
                writer, sheet_name="Speed_Check", index=False)

        # ---------------- Sheet 8: Acceleration_Check ----------------
        if context["accel_result"] is not None:
            cols = ["Track ID", "Type", "Global Time [s]"]
            if context["accel_result"]["has_tan"]:
                cols.append("Tan. Acc. [m/s2]")
            if context["accel_result"]["has_lat"]:
                cols.append("Lat. Acc. [m/s2]")
            cols.append("Plausibility flag")
            at = context["accel_result"]["full_table"][cols].rename(
                columns={"Global Time [s]": "Time [s]"})
            at.to_excel(writer, sheet_name="Acceleration_Check", index=False)
        else:
            pd.DataFrame({"Note": ["Tan./Lat. Acc. columns not available in input data."]}).to_excel(
                writer, sheet_name="Acceleration_Check", index=False)

        # ---------------- Sheet 9: Position_Speed_Consistency ----------------
        if context["speed_consistency"] is not None:
            sc_df = context["speed_consistency"]["full_table"][
                ["Track ID", "Type", "Global Time [s]", "dt [s]", "x [m]", "y [m]",
                 "v_xy [km/h]", "Speed [km/h]", "Speed error [km/h]",
                 "Absolute speed error [km/h]", "Consistency flag"]
            ].rename(columns={
                "Global Time [s]": "Time [s]", "v_xy [km/h]": "Position-derived speed [km/h]",
                "Speed [km/h]": "DataFromSky speed [km/h]"
            })
            sc_df.to_excel(writer, sheet_name="Position_Speed_Consistency", index=False)
        else:
            pd.DataFrame({"Note": ["Speed [km/h] column not available; Criterion 6 skipped."]}).to_excel(
                writer, sheet_name="Position_Speed_Consistency", index=False)

        # ---------------- Sheet 10: Position_Acceleration_Consistency ----------------
        if context["accel_consistency"] is not None:
            ac_df = context["accel_consistency"]["full_table"][
                ["Track ID", "Type", "Global Time [s]", "dt [s]", "v_xy [m/s]",
                 "a_xy [m/s2]", "Tan. Acc. [m/s2]", "Acceleration error [m/s2]",
                 "Absolute acceleration error [m/s2]", "Consistency flag"]
            ].rename(columns={
                "Global Time [s]": "Time [s]", "v_xy [m/s]": "Position-derived speed [m/s]",
                "a_xy [m/s2]": "Position-derived acceleration [m/s2]",
                "Tan. Acc. [m/s2]": "DataFromSky tangential acceleration [m/s2]"
            })
            ac_df.to_excel(writer, sheet_name="Position_Accel_Consistency", index=False)
        else:
            pd.DataFrame({"Note": ["Tan. Acc. [m/s2] column not available; Criterion 7 skipped."]}).to_excel(
                writer, sheet_name="Position_Accel_Consistency", index=False)

        # ---------------- Sheet 11: Vehicle_Type_Summary ----------------
        type_summary_rows = []
        for vt in VEHICLE_DIMENSIONS.keys():
            row = {"Type": vt}
            type_data = context["data"][context["data"]["Type"] == vt]
            row["Number of vehicles"] = type_data["Track ID"].nunique()
            row["Number of observations"] = len(type_data)
            if context["speed_result"] is not None and vt in context["speed_result"]["by_type"]:
                s = context["speed_result"]["by_type"][vt]
                row["Speed mean [km/h]"] = s["mean"]
                row["Speed std [km/h]"] = s["std"]
                row["Speed p95 [km/h]"] = s["p95"]
            if context["accel_result"] is not None:
                sub = context["accel_result"]["full_table"]
                sub = sub[sub["Type"] == vt]
                if context["accel_result"]["has_tan"]:
                    row["Tan. Acc. mean [m/s2]"] = sub["Tan. Acc. [m/s2]"].mean()
                if context["accel_result"]["has_lat"]:
                    row["Lat. Acc. mean [m/s2]"] = sub["Lat. Acc. [m/s2]"].mean()
            if context["speed_consistency"] is not None and vt in context["speed_consistency"]["by_type"]:
                sc = context["speed_consistency"]["by_type"][vt]
                row["Position-speed MAE [km/h]"] = sc["MAE"]
                row["Position-speed RMSE [km/h]"] = sc["RMSE"]
            if context["accel_consistency"] is not None and vt in context["accel_consistency"]["by_type"]:
                ac = context["accel_consistency"]["by_type"][vt]
                row["Position-acceleration MAE [m/s2]"] = ac["MAE"]
                row["Position-acceleration RMSE [m/s2]"] = ac["RMSE"]
            type_summary_rows.append(row)
        pd.DataFrame(type_summary_rows).to_excel(writer, sheet_name="Vehicle_Type_Summary", index=False)

        # ---------------- Sheet 12: Data_Quality ----------------
        dq = context["data_quality_log"]
        dq_rows = [
            ("Original row count", dq.get("original_row_count")),
            ("Cleaned row count", dq.get("cleaned_row_count")),
            ("Rows removed (missing essential values)", dq.get("rows_removed_missing_essential")),
            ("Missing Track ID", dq.get("missing_track_id")),
            ("Missing Type", dq.get("missing_type")),
            ("Missing Time [s]", dq.get("missing_time")),
            ("Missing x/y", dq.get("missing_xy")),
            ("Duplicate (Track ID, Time) records removed", dq.get("duplicate_records")),
            ("Missing optional columns", ", ".join(dq.get("missing_optional_columns", [])) or "None"),
            ("Unique Track IDs", context["n_unique_vehicles"]),
            ("Unique timestamps (Global Time)", context["n_unique_timestamps"]),
            ("Selected snapshots", N_SNAPSHOTS),
        ]
        pd.DataFrame(dq_rows, columns=["Item", "Value"]).to_excel(
            writer, sheet_name="Data_Quality", index=False)

        # ---------------- Sheet 13: Methodology ----------------
        methodology_text = build_methodology_text()
        pd.DataFrame({"Methodology / Assumptions / Limitations": methodology_text}).to_excel(
            writer, sheet_name="Methodology", index=False)

    print(f"\nSaved Excel workbook:\n{EXCEL_PATH}")
    return EXCEL_PATH


def build_methodology_text():
    lines = [
        f"Random seed: {RANDOM_SEED}",
        f"Number of snapshots: {N_SNAPSHOTS} (selected from unique Global Time [s] values)",
        "",
        "Vehicle dimensions (ASSUMED / representative, NOT measured by DataFromSky):",
    ] + [f"  {t}: length={d['length']} m, width={d['width']} m" for t, d in VEHICLE_DIMENSIONS.items()] + [
        "",
        "Coordinate system: DataFromSky x [m], y [m] (georeferenced). No road-relative",
        "s/l transformation is available in the source data, and no road geometry has",
        "been invented. A per-vehicle heading is estimated from consecutive observed",
        "positions and used only to decompose vehicle-pair separation into an",
        "approximate along-heading (longitudinal-like) / across-heading (lateral-like)",
        "pair. This is an approximation, not a true road-relative coordinate.",
        "",
        "Overlap method (Criterion 1): oriented-rectangle footprints (Separating Axis",
        "Theorem) using estimated heading and representative vehicle dimensions, for",
        "pairs within 60 m of each other. When heading cannot be estimated for either",
        "vehicle, a circumscribed-circle fallback is used and the pair is labelled",
        "'Cannot determine conclusively'.",
        "",
        "Lateral gap equation (Criterion 2): Gap_lateral = |l_i - l_j| - (W_i+W_j)/2,",
        "where l is the approximate across-heading coordinate described above.",
        "Evaluated for pairs with heading difference <= 45 deg that are roughly",
        "alongside each other longitudinally.",
        "",
        "Longitudinal gap equation (Criterion 3): Gap_longitudinal = |s_i - s_j| -",
        "(L_i+L_j)/2, where s is the approximate along-heading coordinate. Evaluated",
        "for pairs with heading difference <= 20 deg that are roughly in the same lane.",
        "",
        f"Speed plausibility thresholds: negative speed or speed > {SPEED_MAX_PLAUSIBLE_KMH} km/h",
        "-> 'Potential data or tracking issue'; consecutive speed change >",
        f"{SPEED_JUMP_THRESHOLD_KMH} km/h -> 'Unusual / investigate'.",
        "",
        f"Acceleration plausibility thresholds: |Tan./Lat. Acc.| > {ACC_EXTREME_THRESHOLD} m/s2",
        "-> 'Potential data or tracking issue'; > "
        f"{TAN_ACC_ABRUPT_THRESHOLD} m/s2 -> 'Unusual / investigate'.",
        "",
        "Position-derived speed (Criterion 6): v_xy = distance(x,y) / dt, using the",
        "FULL trajectory of each Track ID, converted to km/h and compared against the",
        "DataFromSky Speed [km/h] field. This is an INTERNAL CONSISTENCY CHECK, not an",
        "absolute accuracy measurement, because both quantities are derived/reported",
        "from the same trajectory system rather than an independent reference.",
        f"Flag threshold: |error| > {SPEED_CONSISTENCY_FLAG_KMH} km/h -> 'Flagged'.",
        "",
        "Position-derived acceleration (Criterion 7): a_xy = d(v_xy)/dt (SI units),",
        "using the FULL trajectory, compared against DataFromSky Tan. Acc. [m/s2].",
        "Also an INTERNAL CONSISTENCY CHECK, not an absolute accuracy measurement.",
        f"Flag threshold: |error| > {ACC_CONSISTENCY_FLAG} m/s2 -> 'Flagged'.",
        "",
        f"Large time-gap threshold for derivatives: dt > {LARGE_DT_THRESHOLD_S} s is",
        "flagged; derivatives are still computed but should be interpreted with caution.",
        "Records with dt <= 0 are excluded from derivative calculations.",
        "",
        "IMPORTANT - Accuracy vs. consistency: absence of overlap, positive gaps, and",
        "small position-derived vs. reported errors are evidence of physical / internal",
        "trajectory CONSISTENCY. They do not, by themselves, prove absolute positional",
        "accuracy, which would require independent ground-truth reference positions",
        "(not available in this dataset).",
    ]
    return lines


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("DataFromSky Physical Validity Analysis (7-Criteria Framework)")
    print("=" * 60)

    print(f"\nPython script directory:\n{SCRIPT_DIR}")
    print(f"\nInput Excel file:\n{FILE_PATH}")
    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(EXCEL_DIR, exist_ok=True)

    if not os.path.exists(FILE_PATH):
        raise FileNotFoundError(
            "\n\nINPUT FILE NOT FOUND\n====================\n\n"
            f"{FILE_PATH}\n\nPlease put the input Excel file "
            "in the same folder as this Python script."
        )

    data_quality_log = {}

    print("\nLoading Excel data...")
    data = load_data(FILE_PATH, SHEETS, data_quality_log)
    print(f"\nTotal observations loaded: {len(data):,}")

    data = compute_global_time(data)
    print(f"Valid observations after global-time calculation: {len(data):,}")

    data = data.sort_values(["Track ID", "Global Time [s]"]).reset_index(drop=True)

    print("\nEstimating per-vehicle heading (approx., from consecutive positions)...")
    data = estimate_headings(data)

    all_types = data["Type"].dropna().astype(str).unique()
    type_styles = create_type_style(all_types)
    print("\nVehicle types found:")
    for vehicle_type in sorted(type_styles):
        print(f"  - {vehicle_type}")

    n_unique_vehicles = data["Track ID"].nunique()
    n_unique_timestamps = data["Global Time [s]"].nunique()
    print(f"\nUnique vehicles: {n_unique_vehicles:,}")
    print(f"Unique timestamps: {n_unique_timestamps:,}")

    # --------------------------------------------------------
    # NEW: Random snapshot selection
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"SELECTING {N_SNAPSHOTS} RANDOM SNAPSHOTS (seed={RANDOM_SEED})")
    print("=" * 60)
    snapshot_times = select_random_snapshots(data)
    for i, t in enumerate(snapshot_times, start=1):
        print(f"  Snapshot {i:02d}: t = {t:.6f} s")

    # --------------------------------------------------------
    # Snapshot extraction + Criteria 1-3 (per snapshot)
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("EXTRACTING SNAPSHOT POSITIONS AND SPATIAL ANALYSIS (Criteria 1-3)")
    print("=" * 60)

    snapshot_frames_ordered = []
    snapshot_vehicle_rows = []
    all_overlap_rows, all_lateral_rows, all_longitudinal_rows = [], [], []
    overlap_by_snapshot = {}
    overlap_count_by_snapshot = []
    min_lateral_by_snapshot = []
    min_longitudinal_by_snapshot = []

    plot_paths = []

    for snap_num, target_time in enumerate(snapshot_times, start=1):
        print(f"\nProcessing snapshot {snap_num:02d}: t = {target_time:.6f} s")

        snapshot_df = get_snapshot_positions(data=data, target_time=target_time)
        snapshot_frames_ordered.append((snap_num, target_time, snapshot_df))

        if not snapshot_df.empty:
            print(f"  Vehicles: {len(snapshot_df):,}")
            for _, row in snapshot_df.iterrows():
                dims = get_dimensions(row["Type"])
                snapshot_vehicle_rows.append({
                    "Snapshot number": snap_num, "Time [s]": target_time,
                    "Track ID": row["Track ID"], "Type": row["Type"],
                    "x [m]": row["x [m]"], "y [m]": row["y [m]"],
                    "s [m]": np.nan, "l [m]": np.nan,  # not available, see limitation
                    "Speed [km/h]": row.get("Speed [km/h]", np.nan),
                    "Tan. Acc. [m/s2]": row.get("Tan. Acc. [m/s2]", np.nan),
                    "Lat. Acc. [m/s2]": row.get("Lat. Acc. [m/s2]", np.nan),
                    "Vehicle length [m]": dims["length"], "Vehicle width [m]": dims["width"],
                    "Position Method": row.get("Position Method", ""),
                })
        else:
            print("  No vehicles available.")

        overlap_rows, lateral_rows, longitudinal_rows = analyze_snapshot_pairs(
            snapshot_df, snap_num, target_time
        )
        all_overlap_rows.extend(overlap_rows)
        all_lateral_rows.extend(lateral_rows)
        all_longitudinal_rows.extend(longitudinal_rows)

        overlap_pairs = [
            (r["Track ID 1"], r["Track ID 2"]) for r in overlap_rows
            if r["Overlap status"] == "Potential overlap"
        ]
        overlap_by_snapshot[snap_num] = overlap_pairs
        overlap_count_by_snapshot.append(len(overlap_pairs))

        min_lateral_by_snapshot.append(
            min([r["Lateral gap [m]"] for r in lateral_rows]) if lateral_rows else np.nan
        )
        min_longitudinal_by_snapshot.append(
            min([r["Longitudinal gap [m]"] for r in longitudinal_rows]) if longitudinal_rows else np.nan
        )

    # Consistent axis limits across all 10 snapshot plots
    all_x = pd.concat([f[2]["x [m]"] for f in snapshot_frames_ordered if not f[2].empty], ignore_index=True) \
        if any(not f[2].empty for f in snapshot_frames_ordered) else pd.Series([0, 1])
    all_y = pd.concat([f[2]["y [m]"] for f in snapshot_frames_ordered if not f[2].empty], ignore_index=True) \
        if any(not f[2].empty for f in snapshot_frames_ordered) else pd.Series([0, 1])
    margin_x = max((all_x.max() - all_x.min()) * 0.05, 2.0)
    margin_y = max((all_y.max() - all_y.min()) * 0.05, 2.0)
    xlim = (all_x.min() - margin_x, all_x.max() + margin_x)
    ylim = (all_y.min() - margin_y, all_y.max() + margin_y)

    print("\n" + "=" * 60)
    print("SAVING 10 INDIVIDUAL SNAPSHOT PLOTS + 1 COMBINED PLOT")
    print("=" * 60)

    for snap_num, target_time, snapshot_df in snapshot_frames_ordered:
        path = plot_snapshot(
            snapshot_df=snapshot_df, target_time=target_time, type_styles=type_styles,
            output_dir=FIG_DIR, snapshot_number=snap_num,
            overlap_pairs=overlap_by_snapshot.get(snap_num, []),
            xlim=xlim, ylim=ylim,
            filename=f"snapshot_{snap_num:02d}.png",
        )
        plot_paths.append(path)

    plot_combined_snapshots(snapshot_frames_ordered, type_styles, FIG_DIR, overlap_by_snapshot, xlim, ylim)

    overlap_df = pd.DataFrame(all_overlap_rows)
    lateral_df = pd.DataFrame(all_lateral_rows)
    longitudinal_df = pd.DataFrame(all_longitudinal_rows)
    snapshot_vehicles_df = pd.DataFrame(snapshot_vehicle_rows)

    print(f"\nTotal vehicle pairs evaluated (overlap): {len(overlap_df):,}")
    n_potential_overlap = int((overlap_df["Overlap status"] == "Potential overlap").sum()) if len(overlap_df) else 0
    print(f"Potential overlaps: {n_potential_overlap:,}")

    # Plots A, B, C
    plot_gap_vs_time(snapshot_times, min_lateral_by_snapshot, "Minimum lateral gap [m]",
                      "Plot A - Minimum Lateral Gap Across 10 Snapshots",
                      "plot_A_min_lateral_gap.png", FIG_DIR, color="tab:green")
    plot_gap_vs_time(snapshot_times, min_longitudinal_by_snapshot, "Minimum longitudinal gap [m]",
                      "Plot B - Minimum Longitudinal Gap Across 10 Snapshots",
                      "plot_B_min_longitudinal_gap.png", FIG_DIR, color="tab:purple")
    plot_overlap_count(snapshot_times, overlap_count_by_snapshot, FIG_DIR)

    # --------------------------------------------------------
    # Criterion 4: Speed plausibility (full trajectory)
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("CRITERION 4 - SPEED PLAUSIBILITY (full trajectory)")
    print("=" * 60)
    speed_result = analyze_speed_plausibility(data)
    if speed_result is not None:
        o = speed_result["overall"]
        print(f"  Speed: min={o['min']:.2f} max={o['max']:.2f} mean={o['mean']:.2f} km/h "
              f"(n={o['count']:,})")
        print(f"  Suspicious observations: {len(speed_result['suspicious']):,}")
        plot_distribution(speed_result["full_table"]["Speed [km/h]"], "Speed [km/h]",
                           "Plot D - Speed Distribution (full trajectory)",
                           "plot_D_speed_distribution.png", FIG_DIR)
        plot_vs_time(speed_result["full_table"], "Global Time [s]", "Speed [km/h]",
                     "Speed [km/h]", "Plot G - Speed vs Time (full trajectory)",
                     "plot_G_speed_vs_time.png", FIG_DIR)
        plot_speed_summary_by_type(speed_result, FIG_DIR)
    else:
        print("  SKIPPED: 'Speed [km/h]' column not found in input data.")

    # --------------------------------------------------------
    # Criterion 5: Acceleration plausibility (full trajectory)
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("CRITERION 5 - ACCELERATION PLAUSIBILITY (full trajectory)")
    print("=" * 60)
    accel_result = analyze_acceleration_plausibility(data)
    if accel_result is not None:
        if accel_result["has_tan"]:
            t = accel_result["tan_overall"]
            print(f"  Tan. Acc.: min={t['min']:.2f} max={t['max']:.2f} m/s2")
            plot_distribution(accel_result["full_table"]["Tan. Acc. [m/s2]"], "Tan. Acc. [m/s2]",
                               "Plot E - Tangential Acceleration Distribution",
                               "plot_E_tan_acc_distribution.png", FIG_DIR, color="tab:orange")
            plot_vs_time(accel_result["full_table"], "Global Time [s]", "Tan. Acc. [m/s2]",
                         "Tan. Acc. [m/s2]", "Plot H - Tangential Acceleration vs Time",
                         "plot_H_tan_acc_vs_time.png", FIG_DIR, color="tab:orange")
        if accel_result["has_lat"]:
            l = accel_result["lat_overall"]
            print(f"  Lat. Acc.: min={l['min']:.2f} max={l['max']:.2f} m/s2")
            plot_distribution(accel_result["full_table"]["Lat. Acc. [m/s2]"], "Lat. Acc. [m/s2]",
                               "Plot F - Lateral Acceleration Distribution",
                               "plot_F_lat_acc_distribution.png", FIG_DIR, color="tab:red")
            plot_vs_time(accel_result["full_table"], "Global Time [s]", "Lat. Acc. [m/s2]",
                         "Lat. Acc. [m/s2]", "Plot I - Lateral Acceleration vs Time",
                         "plot_I_lat_acc_vs_time.png", FIG_DIR, color="tab:red")
        print(f"  Suspicious observations: {len(accel_result['suspicious']):,}")
    else:
        print("  SKIPPED: Tan./Lat. Acc. columns not found in input data.")

    # --------------------------------------------------------
    # Criteria 6 & 7: Position-derived consistency (full trajectory)
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("CRITERIA 6 & 7 - POSITION-DERIVED CONSISTENCY (full trajectory)")
    print("=" * 60)
    kin_df = compute_position_derived_kinematics(data)

    dt_series = kin_df["dt [s]"].dropna()
    dt_series = dt_series[dt_series > 0]
    if len(dt_series) > 0:
        print(f"  dt: min={dt_series.min():.4f}s max={dt_series.max():.4f}s "
              f"mean={dt_series.mean():.4f}s median={dt_series.median():.4f}s "
              f"std={dt_series.std():.4f}s")

    speed_consistency = analyze_position_speed_consistency(kin_df)
    if speed_consistency is not None:
        sc = speed_consistency["overall"]
        print(f"  Criterion 6 (position-speed consistency): "
              f"MAE={sc['MAE']:.2f} km/h RMSE={sc['RMSE']:.2f} km/h")
        plot_consistency_scatter(
            speed_consistency["full_table"], "Speed [km/h]", "v_xy [km/h]",
            "DataFromSky Speed [km/h]", "Position-derived Speed [km/h]",
            "Plot J - Position-derived vs DataFromSky Speed",
            "plot_J_speed_consistency_scatter.png", FIG_DIR)
        plot_error_distribution(
            speed_consistency["full_table"]["Speed error [km/h]"],
            "Position-derived speed - DataFromSky speed [km/h]",
            "Plot K - Speed Consistency Error Distribution",
            "plot_K_speed_error_distribution.png", FIG_DIR)
        plot_vs_time(speed_consistency["full_table"], "Global Time [s]", "Speed error [km/h]",
                     "Speed error [km/h]", "Speed Error vs Time",
                     "plot_speed_error_vs_time.png", FIG_DIR, color="tab:orange")
    else:
        print("  Criterion 6 SKIPPED: 'Speed [km/h]' column not found.")

    accel_consistency = analyze_position_acceleration_consistency(kin_df)
    if accel_consistency is not None:
        ac = accel_consistency["overall"]
        print(f"  Criterion 7 (position-acceleration consistency): "
              f"MAE={ac['MAE']:.2f} m/s2 RMSE={ac['RMSE']:.2f} m/s2")
        plot_consistency_scatter(
            accel_consistency["full_table"], "Tan. Acc. [m/s2]", "a_xy [m/s2]",
            "DataFromSky Tangential Acceleration [m/s2]", "Position-derived Acceleration [m/s2]",
            "Plot L - Position-derived vs DataFromSky Tangential Acceleration",
            "plot_L_accel_consistency_scatter.png", FIG_DIR)
        plot_error_distribution(
            accel_consistency["full_table"]["Acceleration error [m/s2]"],
            "Position-derived accel. - DataFromSky tangential accel. [m/s2]",
            "Plot M - Acceleration Consistency Error Distribution",
            "plot_M_accel_error_distribution.png", FIG_DIR)
        plot_vs_time(accel_consistency["full_table"], "Global Time [s]", "Acceleration error [m/s2]",
                     "Acceleration error [m/s2]", "Acceleration Error vs Time",
                     "plot_accel_error_vs_time.png", FIG_DIR, color="tab:purple")
    else:
        print("  Criterion 7 SKIPPED: 'Tan. Acc. [m/s2]' column not found.")

    # --------------------------------------------------------
    # Excel export
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("EXPORTING EXCEL RESULTS")
    print("=" * 60)

    context = {
        "data": data,
        "snapshot_times": snapshot_times,
        "n_unique_vehicles": n_unique_vehicles,
        "n_unique_timestamps": n_unique_timestamps,
        "n_observations": len(data),
        "snapshot_vehicles_df": snapshot_vehicles_df,
        "overlap_df": overlap_df,
        "lateral_df": lateral_df,
        "longitudinal_df": longitudinal_df,
        "speed_result": speed_result,
        "accel_result": accel_result,
        "speed_consistency": speed_consistency,
        "accel_consistency": accel_consistency,
        "data_quality_log": data_quality_log,
    }
    excel_path = export_excel(context)

    # --------------------------------------------------------
    # Final console summary
    # --------------------------------------------------------
    print("\n==================================================")
    print("DataFromSky Physical Validity Analysis")
    print("==================================================")
    print(f"\nRandom snapshots: {N_SNAPSHOTS}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"\nUnique vehicles: {n_unique_vehicles:,}")
    print(f"Vehicle observations: {len(data):,}")
    print(f"\nPotential overlaps: {n_potential_overlap:,}")
    min_lat = lateral_df["Lateral gap [m]"].min() if len(lateral_df) else float("nan")
    min_lon = longitudinal_df["Longitudinal gap [m]"].min() if len(longitudinal_df) else float("nan")
    print(f"\nMinimum lateral gap: {min_lat:.2f} m")
    print(f"Minimum longitudinal gap: {min_lon:.2f} m")

    if speed_result is not None:
        o = speed_result["overall"]
        print(f"\nSpeed:\n    Minimum: {o['min']:.2f} km/h\n    Maximum: {o['max']:.2f} km/h"
              f"\n    Mean: {o['mean']:.2f} km/h")
    if accel_result is not None and accel_result["has_tan"]:
        t = accel_result["tan_overall"]
        print(f"\nTangential acceleration:\n    Minimum: {t['min']:.2f} m/s2"
              f"\n    Maximum: {t['max']:.2f} m/s2")
    if accel_result is not None and accel_result["has_lat"]:
        l = accel_result["lat_overall"]
        print(f"\nLateral acceleration:\n    Minimum: {l['min']:.2f} m/s2"
              f"\n    Maximum: {l['max']:.2f} m/s2")
    if speed_consistency is not None:
        sc = speed_consistency["overall"]
        print(f"\nPosition-derived speed consistency:\n    MAE: {sc['MAE']:.2f} km/h"
              f"\n    RMSE: {sc['RMSE']:.2f} km/h"
              f"\n    95th percentile error: {sc['p95_abs_error']:.2f} km/h")
    if accel_consistency is not None:
        ac = accel_consistency["overall"]
        print(f"\nPosition-derived acceleration consistency:\n    MAE: {ac['MAE']:.2f} m/s2"
              f"\n    RMSE: {ac['RMSE']:.2f} m/s2"
              f"\n    95th percentile error: {ac['p95_abs_error']:.2f} m/s2")

    print(f"\nExcel output:\n{os.path.abspath(excel_path)}")
    print(f"\nFigures output:\n{os.path.abspath(FIG_DIR)}")
    print("\n==================================================")


if __name__ == "__main__":
    main()
