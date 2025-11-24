import os
import pickle
import math
import json
from pathlib import Path
from collections import defaultdict
from typing import Optional, List, Tuple, Set, Dict, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

# ============================================================================
# CONSTANTS
# ============================================================================

KEYPOINT_DIR_3D = Path("~/datasets/aist_plusplus_final/keypoints3d").expanduser()
KEYPOINT_DIR_2D = Path("~/datasets/aist_plusplus_final/keypoints2d").expanduser()
FPS = 60.0

JOINTS = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

PHI_FEATURES = [
    "phi_mean", "phi_std",
    "rotation_speed_mean", "rotation_speed_std",
    "rotation_accel_mean", "rotation_accel_std",
    "phi_fft_mean", "phi_fft_std"
]

LIMB_DISTANCE_FEATURES = [
    "hand_dist_mean", "hand_dist_std",
    "hand_speed_mean", "hand_speed_std",
    "hand_accel_mean", "hand_accel_std",
    "hand_fft_mean", "hand_fft_std",
    "foot_dist_mean", "foot_dist_std",
    "foot_speed_mean", "foot_speed_std",
    "foot_accel_mean", "foot_accel_std",
    "foot_fft_mean", "foot_fft_std",
    "hand_foot_cross_dist_mean", "hand_foot_cross_dist_std",
    "hand_foot_cross_speed_mean", "hand_foot_cross_speed_std",
    "hand_foot_cross_accel_mean", "hand_foot_cross_accel_std",
    "hand_foot_cross_fft_mean", "hand_foot_cross_fft_std"
]

FEATURE_STATS = [
    "mean_dist", "std_dist",
    "mean_speed", "std_speed",
    "mean_accel", "std_accel",
    "mean_fft", "std_fft"
]

# ============================================================================
# FEATURE EXTRACTION FUNCTIONS
# ============================================================================

def calculate_phi_features(df: pd.DataFrame, fps: float = 60.0, keypoint_dim: int = 3) -> dict:
    """Calculates Phi angles (3D) or shoulder width features (2D) as well as velocity and acceleration."""
    dt = 1.0 / fps

    if keypoint_dim == 2:
        shoulder_width = np.abs(df['left_shoulder_x'] - df['right_shoulder_x'])

        if len(shoulder_width) > 1:
            width_speed = np.diff(shoulder_width.values) / dt
            width_speed = np.concatenate([[0], width_speed])
        else:
            width_speed = np.zeros(len(shoulder_width))

        if len(width_speed) > 1:
            width_accel = np.diff(width_speed) / dt
            width_accel = np.concatenate([[0], width_accel])
        else:
            width_accel = np.zeros_like(width_speed)

        if len(shoulder_width) > 3:
            width_centered = shoulder_width.values - np.mean(shoulder_width)
            n = len(width_centered)
            fft_vals = np.fft.fft(width_centered)
            fft_mags = np.abs(fft_vals[: n // 2])
        else:
            fft_mags = np.array([0.0])

        return {
            'phi_angles': shoulder_width.values,
            'phi_angles_raw': shoulder_width.values,
            'rotation_speed': width_speed,
            'rotation_accel': width_accel,
            'fft_mags_phi': fft_mags
        }

    hip_center_x = (df['left_hip_x'] + df['right_hip_x']) * 0.5
    hip_center_y = (df['left_hip_y'] + df['right_hip_y']) * 0.5
    hip_center_z = (df['left_hip_z'] + df['right_hip_z']) * 0.5

    spine_shoulder_x = (df['left_shoulder_x'] + df['right_shoulder_x']) * 0.5
    spine_shoulder_y = (df['left_shoulder_y'] + df['right_shoulder_y']) * 0.5
    spine_shoulder_z = (df['left_shoulder_z'] + df['right_shoulder_z']) * 0.5

    v_x = spine_shoulder_x - hip_center_x
    v_y = spine_shoulder_y - hip_center_y
    v_z = spine_shoulder_z - hip_center_z

    phi_angles_raw: list[float] = []
    phi_angles_continuous: list[float] = []

    for i in range(len(df)):
        v_proj_x = v_x.iloc[i]
        v_proj_z = v_z.iloc[i]
        phi_raw = math.atan2(v_proj_x, v_proj_z)
        phi_angles_raw.append(phi_raw)

        if i == 0:
            phi_continuous = phi_raw
        else:
            diff = phi_raw - phi_angles_raw[i - 1]
            if diff > math.pi:
                diff -= 2 * math.pi
            elif diff < -math.pi:
                diff += 2 * math.pi
            phi_continuous = phi_angles_continuous[i - 1] + diff

        phi_angles_continuous.append(phi_continuous)

    phi_array = np.array(phi_angles_continuous)
    phi_array_raw = np.array(phi_angles_raw)

    if len(phi_array) > 1:
        rotation_speed = np.diff(phi_array) / dt
        rotation_speed = np.concatenate([[0], rotation_speed])
    else:
        rotation_speed = np.zeros_like(phi_array)

    if len(rotation_speed) > 1:
        rotation_accel = np.diff(rotation_speed) / dt
        rotation_accel = np.concatenate([[0], rotation_accel])
    else:
        rotation_accel = np.zeros_like(rotation_speed)

    if len(phi_array) > 3:
        phi_centered = phi_array - np.nanmean(phi_array)
        n = len(phi_centered)
        fft_vals = np.fft.fft(phi_centered)
        fft_mags_phi = np.abs(fft_vals[: n // 2])
    else:
        fft_mags_phi = np.array([0.0])

    return {
        'phi_angles': phi_array,
        'phi_angles_raw': phi_array_raw,
        'rotation_speed': rotation_speed,
        'rotation_accel': rotation_accel,
        'fft_mags_phi': fft_mags_phi
    }

def calculate_limb_distances(df: pd.DataFrame, fps: float = 60.0, keypoint_dim: int = 3) -> dict:
    """Calculates distances between hands and feet and their dynamics."""
    dt = 1.0 / fps

    hand_distances = []
    foot_distances = []
    hand_foot_cross_distances = []

    for i in range(len(df)):
        if keypoint_dim == 2:
            hand_dist = np.sqrt(
                (df['left_wrist_x'].iloc[i] - df['right_wrist_x'].iloc[i]) ** 2 +
                (df['left_wrist_y'].iloc[i] - df['right_wrist_y'].iloc[i]) ** 2
            )
            foot_dist = np.sqrt(
                (df['left_ankle_x'].iloc[i] - df['right_ankle_x'].iloc[i]) ** 2 +
                (df['left_ankle_y'].iloc[i] - df['right_ankle_y'].iloc[i]) ** 2
            )
            hand_foot_cross_lr = np.sqrt(
                (df['left_wrist_x'].iloc[i] - df['right_ankle_x'].iloc[i]) ** 2 +
                (df['left_wrist_y'].iloc[i] - df['right_ankle_y'].iloc[i]) ** 2
            )
            hand_foot_cross_rl = np.sqrt(
                (df['right_wrist_x'].iloc[i] - df['left_ankle_x'].iloc[i]) ** 2 +
                (df['right_wrist_y'].iloc[i] - df['left_ankle_y'].iloc[i]) ** 2
            )
        else:
            hand_dist = np.sqrt(
                (df['left_wrist_x'].iloc[i] - df['right_wrist_x'].iloc[i]) ** 2 +
                (df['left_wrist_y'].iloc[i] - df['right_wrist_y'].iloc[i]) ** 2 +
                (df['left_wrist_z'].iloc[i] - df['right_wrist_z'].iloc[i]) ** 2
            )
            foot_dist = np.sqrt(
                (df['left_ankle_x'].iloc[i] - df['right_ankle_x'].iloc[i]) ** 2 +
                (df['left_ankle_y'].iloc[i] - df['right_ankle_y'].iloc[i]) ** 2 +
                (df['left_ankle_z'].iloc[i] - df['right_ankle_z'].iloc[i]) ** 2
            )
            hand_foot_cross_lr = np.sqrt(
                (df['left_wrist_x'].iloc[i] - df['right_ankle_x'].iloc[i]) ** 2 +
                (df['left_wrist_y'].iloc[i] - df['right_ankle_y'].iloc[i]) ** 2 +
                (df['left_wrist_z'].iloc[i] - df['right_ankle_z'].iloc[i]) ** 2
            )
            hand_foot_cross_rl = np.sqrt(
                (df['right_wrist_x'].iloc[i] - df['left_ankle_x'].iloc[i]) ** 2 +
                (df['right_wrist_y'].iloc[i] - df['left_ankle_y'].iloc[i]) ** 2 +
                (df['right_wrist_z'].iloc[i] - df['left_ankle_z'].iloc[i]) ** 2
            )

        hand_distances.append(hand_dist)
        foot_distances.append(foot_dist)
        hand_foot_cross_distances.append((hand_foot_cross_lr + hand_foot_cross_rl) / 2)

    hand_dist_array = np.array(hand_distances)
    foot_dist_array = np.array(foot_distances)
    hand_foot_cross_array = np.array(hand_foot_cross_distances)

    hand_speed = np.diff(hand_dist_array) / dt if len(hand_dist_array) > 1 else np.array([0])
    hand_speed = np.concatenate([[0], hand_speed])
    foot_speed = np.diff(foot_dist_array) / dt if len(foot_dist_array) > 1 else np.array([0])
    foot_speed = np.concatenate([[0], foot_speed])
    hand_foot_cross_speed = np.diff(hand_foot_cross_array) / dt if len(hand_foot_cross_array) > 1 else np.array([0])
    hand_foot_cross_speed = np.concatenate([[0], hand_foot_cross_speed])

    hand_accel = np.diff(hand_speed) / dt if len(hand_speed) > 1 else np.array([0])
    hand_accel = np.concatenate([[0], hand_accel])
    foot_accel = np.diff(foot_speed) / dt if len(foot_speed) > 1 else np.array([0])
    foot_accel = np.concatenate([[0], foot_accel])
    hand_foot_cross_accel = np.diff(hand_foot_cross_speed) / dt if len(hand_foot_cross_speed) > 1 else np.array([0])
    hand_foot_cross_accel = np.concatenate([[0], hand_foot_cross_accel])

    def fft_stats(signal: np.ndarray) -> tuple[float, float]:
        if len(signal) > 3:
            centered = signal - np.nanmean(signal)
            n = len(centered)
            mags = np.abs(np.fft.fft(centered)[: n // 2])
            return float(np.nanmean(mags)), float(np.nanstd(mags))
        return 0.0, 0.0

    hand_fft_mean, hand_fft_std = fft_stats(hand_dist_array)
    foot_fft_mean, foot_fft_std = fft_stats(foot_dist_array)
    hand_foot_cross_fft_mean, hand_foot_cross_fft_std = fft_stats(hand_foot_cross_array)

    return {
        'hand_distances': hand_dist_array,
        'foot_distances': foot_dist_array,
        'hand_foot_cross_distances': hand_foot_cross_array,
        'hand_speed': hand_speed,
        'foot_speed': foot_speed,
        'hand_foot_cross_speed': hand_foot_cross_speed,
        'hand_accel': hand_accel,
        'foot_accel': foot_accel,
        'hand_foot_cross_accel': hand_foot_cross_accel,
        'hand_fft_mean': hand_fft_mean,
        'hand_fft_std': hand_fft_std,
        'foot_fft_mean': foot_fft_mean,
        'foot_fft_std': foot_fft_std,
        'hand_foot_cross_fft_mean': hand_foot_cross_fft_mean,
        'hand_foot_cross_fft_std': hand_foot_cross_fft_std
    }

def extract_segmented_features(df: pd.DataFrame, n_segments: int = 10, fps: float = 60.0, keypoint_dim: int = 3) -> np.ndarray:
    """Extracts features segment-wise from keypoint time series."""
    dt = 1.0 / fps
    hip_x = (df['left_hip_x'] + df['right_hip_x']) * 0.5
    hip_y = (df['left_hip_y'] + df['right_hip_y']) * 0.5

    if keypoint_dim == 3:
        hip_z = (df['left_hip_z'] + df['right_hip_z']) * 0.5

    n_frames = len(df)
    seg_len = n_frames // n_segments if n_segments else n_frames

    joints = [col.rsplit('_', 1)[0] for col in df.columns if col.endswith('_x')]

    features: list[float] = []
    for seg in range(n_segments):
        start = seg * seg_len
        end = start + seg_len if seg < n_segments - 1 else n_frames
        if start >= end:
            continue

        df_seg = df.iloc[start:end]
        phi_features = calculate_phi_features(df_seg, fps, keypoint_dim)
        limb_features = calculate_limb_distances(df_seg, fps, keypoint_dim)

        segment_joint_features = [
            float(np.nanmean(phi_features['phi_angles'])), float(np.nanstd(phi_features['phi_angles'])),
            float(np.nanmean(np.abs(phi_features['rotation_speed']))), float(np.nanstd(phi_features['rotation_speed'])),
            float(np.nanmean(np.abs(phi_features['rotation_accel']))), float(np.nanstd(phi_features['rotation_accel'])),
            float(np.nanmean(phi_features['fft_mags_phi'])), float(np.nanstd(phi_features['fft_mags_phi'])),
            float(np.nanmean(limb_features['hand_distances'])), float(np.nanstd(limb_features['hand_distances'])),
            float(np.nanmean(np.abs(limb_features['hand_speed']))), float(np.nanstd(limb_features['hand_speed'])),
            float(np.nanmean(np.abs(limb_features['hand_accel']))), float(np.nanstd(limb_features['hand_accel'])),
            limb_features['hand_fft_mean'], limb_features['hand_fft_std'],
            float(np.nanmean(limb_features['foot_distances'])), float(np.nanstd(limb_features['foot_distances'])),
            float(np.nanmean(np.abs(limb_features['foot_speed']))), float(np.nanstd(limb_features['foot_speed'])),
            float(np.nanmean(np.abs(limb_features['foot_accel']))), float(np.nanstd(limb_features['foot_accel'])),
            limb_features['foot_fft_mean'], limb_features['foot_fft_std'],
            float(np.nanmean(limb_features['hand_foot_cross_distances'])), float(np.nanstd(limb_features['hand_foot_cross_distances'])),
            float(np.nanmean(np.abs(limb_features['hand_foot_cross_speed']))), float(np.nanstd(limb_features['hand_foot_cross_speed'])),
            float(np.nanmean(np.abs(limb_features['hand_foot_cross_accel']))), float(np.nanstd(limb_features['hand_foot_cross_accel'])),
            limb_features['hand_foot_cross_fft_mean'], limb_features['hand_foot_cross_fft_std'],
        ]

        hx_seg = hip_x.iloc[start:end].values
        hy_seg = hip_y.iloc[start:end].values
        if keypoint_dim == 3:
            hz_seg = hip_z.iloc[start:end].values

        for joint in joints:
            x = df_seg[f'{joint}_x'].values
            y = df_seg[f'{joint}_y'].values

            if len(x) < 3:
                segment_joint_features.extend([0.0] * 8)
                continue

            if keypoint_dim == 3:
                z = df_seg[f'{joint}_z'].values
                d = np.sqrt((x - hx_seg) ** 2 + (y - hy_seg) ** 2 + (z - hz_seg) ** 2)
            else:
                d = np.sqrt((x - hx_seg) ** 2 + (y - hy_seg) ** 2)

            v = np.diff(d) / dt if len(d) > 1 else np.array([0])
            v = np.concatenate([[0], v])
            a = np.diff(v) / dt if len(v) > 1 else np.array([0])
            a = np.concatenate([[0], a])

            d_centered = d - np.nanmean(d) if len(d) > 0 else d
            n = len(d_centered)
            mags = np.abs(np.fft.fft(d_centered)[: n // 2]) if n > 0 else np.array([0])

            segment_joint_features.extend([
                float(np.nanmean(d)), float(np.nanstd(d)),
                float(np.nanmean(v)), float(np.nanstd(v)),
                float(np.nanmean(a)), float(np.nanstd(a)),
                float(np.nanmean(mags)), float(np.nanstd(mags))
            ])

        features.extend(segment_joint_features)

    feature_array = np.array(features).reshape(n_segments, -1) if features else np.zeros((n_segments, 0))
    return feature_array

def get_feature_names(n_segments: int | None = None) -> list[str]:
    """Generates consistent feature names for segmented and concatenated variants."""
    base_features = (
        PHI_FEATURES
        + LIMB_DISTANCE_FEATURES
        + [f"{joint}_{stat}" for joint in JOINTS for stat in FEATURE_STATS]
    )

    if n_segments is None:
        return base_features

    feature_names_concat = []
    for seg_idx in range(n_segments):
        for feat in base_features:
            feature_names_concat.append(f"seg{seg_idx}_{feat}")
    return feature_names_concat

def filter_features(
    df: pd.DataFrame,
    include_groups: list[str] | None = None,
    exclude_groups: list[str] | None = None,
    include_patterns: list[str] | None = None,
    exclude_patterns: list[str] | None = None,
 ) -> pd.DataFrame:
    """Filters feature columns based on group or pattern specifications."""
    metadata_cols = ['style', 'file', 'modality']
    if 'segment' in df.columns:
        metadata_cols.append('segment')

    feature_cols = [col for col in df.columns if col not in metadata_cols]
    selected = set(feature_cols)

    def expand_groups(groups: list[str], is_concat: bool) -> set[str]:
        group_features = set()
        base_phi = PHI_FEATURES
        base_limb = LIMB_DISTANCE_FEATURES
        base_joints = [f"{joint}_{stat}" for joint in JOINTS for stat in FEATURE_STATS]

        if is_concat:
            seg_indices = set()
            for col in feature_cols:
                if col.startswith('seg') and '_' in col:
                    seg_id = col.split('_')[0][3:]
                    if seg_id.isdigit():
                        seg_indices.add(int(seg_id))
            n_segments = max(seg_indices) + 1 if seg_indices else 10

            for seg_idx in range(n_segments):
                if 'phi' in groups:
                    group_features.update([f"seg{seg_idx}_{feat}" for feat in base_phi])
                if any(g in groups for g in ['limb', 'limbs', 'spatial']):
                    group_features.update([f"seg{seg_idx}_{feat}" for feat in base_limb])
                if any(g in groups for g in ['joints', 'joint']):
                    group_features.update([f"seg{seg_idx}_{feat}" for feat in base_joints])
        else:
            if 'phi' in groups:
                group_features.update(base_phi)
            if any(g in groups for g in ['limb', 'limbs', 'spatial']):
                group_features.update(base_limb)
            if any(g in groups for g in ['joints', 'joint']):
                group_features.update(base_joints)
        return group_features

    is_concat = any(col.startswith('seg') and '_' in col for col in feature_cols)

    if include_groups:
        selected &= expand_groups(include_groups, is_concat)

    if exclude_groups:
        selected -= expand_groups(exclude_groups, is_concat)

    if include_patterns:
        selected = {col for col in selected if any(pattern in col for pattern in include_patterns)}

    if exclude_patterns:
        selected = {col for col in selected if not any(pattern in col for pattern in exclude_patterns)}

    final_cols = metadata_cols + sorted(selected)
    return df[final_cols]

def load_ignore_list(dataset_root: Path) -> set[str]:
    """Reads an optional ignore_list.txt and returns file stems."""
    ignore_path = Path(dataset_root) / "ignore_list.txt"
    if ignore_path.exists():
        with open(ignore_path, "r") as fh:
            return {line.strip() for line in fh if line.strip()}
    return set()

def get_available_files(keypoint_dir: Path, ignore_list: set[str] | None = None) -> set[str]:
    """Returns all available keypoint files (incl. .pkl) considering the ignore list."""
    files = {f for f in os.listdir(keypoint_dir) if f.endswith('.pkl')}
    if not ignore_list:
        return files
    return {f for f in files if f.split('.')[0] not in ignore_list}

def extract_features_for_files(
    file_list: list[str],
    output_csv: str,
    modality: str = '3d',
    concatenate_segments: bool = False,
    n_segments: int = 10,
    keypoint_dir: Path | None = None,
    ignore_list: set[str] | None = None,
 ) -> pd.DataFrame:
    """Extracts features for a list of keypoint files and saves them as CSV."""
    rows: list[dict] = []

    feature_names_seg = get_feature_names(n_segments=None)
    feature_names_concat = get_feature_names(n_segments=n_segments)

    if keypoint_dir is None:
        keypoint_dir = KEYPOINT_DIR_3D if modality == '3d' else KEYPOINT_DIR_2D
    keypoint_dir = Path(keypoint_dir).expanduser()

    available_files = get_available_files(keypoint_dir, ignore_list)

    filtered_files = []
    for filename in file_list:
        file_stem = filename.split('.')[0]
        if ignore_list and file_stem in ignore_list:
            continue
        if filename not in available_files:
            continue
        filtered_files.append(filename)

    for filename in filtered_files:
        pkl_path = keypoint_dir / filename
        try:
            with open(pkl_path, "rb") as fh:
                data = pickle.load(fh)

            if modality == '3d':
                keypoints = data['keypoints3d']
                columns = [f"{joint}_{axis}" for joint in JOINTS for axis in ('x', 'y', 'z')]
                keypoint_dim = 3
            else:
                keypoints = data['keypoints2d'][0]
                columns = [f"{joint}_{axis}" for joint in JOINTS for axis in ('x', 'y', 'conf')]
                keypoint_dim = 2

            df_kp = pd.DataFrame(
                keypoints.reshape(keypoints.shape[0], -1),
                columns=columns
            )

            if modality == '2d':
                df_kp = df_kp[[col for col in df_kp.columns if not col.endswith('_conf')]]

            feat_arr = extract_segmented_features(df_kp, n_segments=n_segments, fps=FPS, keypoint_dim=keypoint_dim)

            if concatenate_segments:
                feat_vec = feat_arr.flatten()
                row = dict(zip(feature_names_concat, feat_vec))
                row.update({
                    "style": filename.split('_')[0][1:],
                    "file": filename,
                    "modality": modality
                })
                rows.append(row)
            else:
                for seg_idx, feat_vec in enumerate(feat_arr):
                    row = dict(zip(feature_names_seg, feat_vec.tolist()))
                    row.update({
                        "style": filename.split('_')[0][1:],
                        "file": filename,
                        "segment": seg_idx,
                        "modality": modality
                    })
                    rows.append(row)
        except Exception as exc:
            print(f"Error with {modality.upper()} {filename}: {exc}")
            continue

    df_result = pd.DataFrame(rows)
    df_result.to_csv(output_csv, index=False)

    if concatenate_segments:
        print(f"    Saved (concat): {output_csv} with {len(df_result)} videos")
    else:
        print(f"    Saved (segmented): {output_csv} with {len(df_result)} segments")

    return df_result

def export_full_dataset_features(
    dataset_dir: str | Path = "~/datasets/aist_plusplus_final",
    segment_counts: tuple[int, ...] | list[int] = (10,),
    modalities: tuple[str, ...] | list[str] = ("3d", "2d"),
    include_concat: bool = True,
    output_subdir: str = "features_full",
) -> None:
    """Extracts features once for the entire dataset and saves consolidated CSVs."""
    base_dir = Path(dataset_dir).expanduser()
    output_dir = base_dir / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    base_ignore = load_ignore_list(base_dir)

    modalities = tuple(modalities)
    ignore_list = set(base_ignore)

    print("Total Feature Extraction")
    print("=" * 80)
    print(f"Base directory: {base_dir}")

    for modality in modalities:
        keypoint_dir = base_dir / ("keypoints3d" if modality == "3d" else "keypoints2d")
        all_files = sorted(get_available_files(keypoint_dir, ignore_list))
        if not all_files:
            print(f"No files found for {modality.upper()}")
            continue

        print(f"\n{modality.upper()}: {len(all_files)} files")
        for n_segments in segment_counts:
            seg_out = output_dir / f"features_full_{modality}_{n_segments}_segments.csv"
            concat_out = output_dir / f"features_full_{modality}_{n_segments}_segments_concat.csv"

            if seg_out.exists():
                print(f"  Skipping segmented variant ({n_segments} segments) - file exists")
            else:
                print(f"  Segmented variant ({n_segments} segments)")
                extract_features_for_files(
                    all_files,
                    str(seg_out),
                    modality=modality,
                    concatenate_segments=False,
                    n_segments=n_segments,
                    keypoint_dir=keypoint_dir,
                    ignore_list=ignore_list,
                )

            if include_concat:
                if concat_out.exists():
                    print(f"  Skipping concatenated variant ({n_segments} segments) - file exists")
                else:
                    print(f"  Concatenated variant ({n_segments} segments)")
                    extract_features_for_files(
                        all_files,
                        str(concat_out),
                        modality=modality,
                        concatenate_segments=True,
                        n_segments=n_segments,
                        keypoint_dir=keypoint_dir,
                        ignore_list=ignore_list,
                    )

    print("\nComplete feature tables created!")
    print(f"Output: {output_dir}")

# ============================================================================
# SPLIT CREATION FUNCTIONS
# ============================================================================

def export_feature_split(df: pd.DataFrame, files: set[str], output_path: Path) -> None:
    """Writes subsets of a feature table for the specified fold."""
    subset = df[df['file'].isin(files)].copy()
    if subset.empty:
        print(f"    No data for {output_path.name}, skipping")
        return

    sort_cols = ['file']
    if 'segment' in subset.columns:
        sort_cols.append('segment')
    subset = subset.sort_values(sort_cols)

    if 'fold' in subset.columns:
        subset = subset.drop(columns=['fold'])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(output_path, index=False)
    print(f"    {output_path}: {len(subset)} rows / {len(subset.columns)} columns")

def build_feature_tables(
    feature_root: Path,
    segment_counts: tuple[int, ...],
    modalities: tuple[str, ...],
    include_concat: bool,
    file_to_fold: dict[str, int],
) -> dict[tuple[str, int, str], pd.DataFrame]:
    """Loads global feature tables and annotates each entry with the fold."""
    tables: dict[tuple[str, int, str], pd.DataFrame] = {}

    for modality in modalities:
        for n_segments in segment_counts:
            seg_path = feature_root / f"features_full_{modality}_{n_segments}_segments.csv"
            if seg_path.exists():
                df_seg = pd.read_csv(seg_path)
                df_seg = df_seg[df_seg['file'].isin(file_to_fold)].copy()
                df_seg['fold'] = df_seg['file'].map(file_to_fold)
                df_seg = df_seg.dropna(subset=['fold'])
                df_seg['fold'] = df_seg['fold'].astype(int)
                tables[(modality, n_segments, 'segmented')] = df_seg
            else:
                print(f"File missing: {seg_path}")

            if not include_concat:
                continue

            concat_path = feature_root / f"features_full_{modality}_{n_segments}_segments_concat.csv"
            if concat_path.exists():
                df_concat = pd.read_csv(concat_path)
                df_concat = df_concat[df_concat['file'].isin(file_to_fold)].copy()
                df_concat['fold'] = df_concat['file'].map(file_to_fold)
                df_concat = df_concat.dropna(subset=['fold'])
                df_concat['fold'] = df_concat['fold'].astype(int)
                tables[(modality, n_segments, 'concat')] = df_concat
            else:
                print(f"File missing: {concat_path}")

    return tables

def create_consistent_kfold_splits(
    data_dir: Path,
    n_splits: int = 5,
    random_state: int = 42,
    feature_root: Path | None = None,
    segment_counts: tuple[int, ...] | list[int] = (10,),
    modalities: tuple[str, ...] | list[str] = ("3d", "2d"),
    include_concat: bool = True,
) -> None:
    """Creates consistent 5-fold splits based on pre-extracted features."""
    data_dir = Path(data_dir).expanduser()
    base_dir = data_dir.parent
    feature_root = Path(feature_root).expanduser() if feature_root else base_dir / 'features_full'
    segment_counts = tuple(segment_counts)
    modalities = tuple(modalities)

    folders = ['5fold_mixed', '5fold_beginner', '5fold_advanced']
    for folder in folders:
        (base_dir / folder).mkdir(parents=True, exist_ok=True)

    ignore_list = load_ignore_list(base_dir)

    genre_choreo_to_files = defaultdict(list)
    genre_choreo_to_beginner = defaultdict(list)
    genre_choreo_to_advanced = defaultdict(list)
    file_to_genre_choreo: dict[str, str] = {}

    for filename in os.listdir(data_dir):
        if not filename.endswith('.pkl'):
            continue
        stem = filename.split('.')[0]
        if stem in ignore_list:
            continue

        parts = filename.split('_')
        try:
            genre = parts[0]
            difficulty = parts[1]
            choreo = parts[-1].split('.')[0]
            genre_choreo = f"{genre}_{choreo}"

            genre_choreo_to_files[genre_choreo].append(filename)
            file_to_genre_choreo[filename] = genre_choreo

            if difficulty == 'sBM':
                genre_choreo_to_beginner[genre_choreo].append(filename)
            elif difficulty == 'sFM':
                genre_choreo_to_advanced[genre_choreo].append(filename)
        except Exception as exc:
            print(f"Error with {filename}: {exc}")
            continue

    genre_choreos = list(genre_choreo_to_files.keys())
    genres = [combo.split('_')[0] for combo in genre_choreos]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_assignments: dict[str, int] = {}
    for fold, (_, test_idx) in enumerate(skf.split(genre_choreos, genres), start=1):
        for idx in test_idx:
            fold_assignments[genre_choreos[idx]] = fold

    file_to_fold: dict[str, int] = {}
    for genre_choreo, files in genre_choreo_to_files.items():
        fold = fold_assignments.get(genre_choreo)
        if fold is None:
            continue
        for filename in files:
            file_to_fold[filename] = fold

    feature_tables = build_feature_tables(feature_root, segment_counts, modalities, include_concat, file_to_fold)

    print("Creating 5-fold splits...")

    for fold in range(1, n_splits + 1):
        for split_type, data_dict in [
            ('mixed', genre_choreo_to_files),
            ('beginner', genre_choreo_to_beginner),
            ('advanced', genre_choreo_to_advanced)
        ]:
            train_files: list[str] = []
            test_files: list[str] = []

            for genre_choreo, files in data_dict.items():
                assigned_fold = fold_assignments.get(genre_choreo)
                if assigned_fold is None:
                    continue
                if assigned_fold == fold:
                    test_files.extend(files)
                else:
                    train_files.extend(files)

            if not train_files and not test_files:
                continue

            fold_dir = base_dir / f'5fold_{split_type}' / f'fold{fold}'
            fold_dir.mkdir(parents=True, exist_ok=True)

            with open(fold_dir / 'training.txt', 'w') as fh:
                fh.write('\n'.join(train_files))
            with open(fold_dir / 'test.txt', 'w') as fh:
                fh.write('\n'.join(test_files))

            print(f"\n{split_type} fold{fold}: {len(train_files)} train, {len(test_files)} test")

            train_set = set(train_files)
            test_set = set(test_files)

            for (modality, n_segments, variant), df in feature_tables.items():
                suffix = '' if variant == 'segmented' else '_concat'
                train_csv = fold_dir / f"features_train_{modality}_{n_segments}_segments{suffix}.csv"
                test_csv = fold_dir / f"features_test_{modality}_{n_segments}_segments{suffix}.csv"

                if train_csv.exists() and test_csv.exists():
                    print(f"    Skipping {train_csv.name} and {test_csv.name} - files exist")
                    continue

                export_feature_split(df[df['fold'] != fold], train_set, train_csv)
                export_feature_split(df[df['fold'] == fold], test_set, test_csv)

    print("\nSplits created!")
    print_statistics(genre_choreo_to_files, genre_choreo_to_beginner, genre_choreo_to_advanced, data_dir)

def print_statistics(mixed_dict, beginner_dict, advanced_dict, data_dir):
    """Prints detailed statistics."""
    print("\nStatistics:")
    print(f"Genre-Choreo combinations total: {len(mixed_dict)}")
    print(f"Genre-Choreo combinations Beginner: {len(beginner_dict)}")
    print(f"Genre-Choreo combinations Advanced: {len(advanced_dict)}")

    total_mixed = sum(len(files) for files in mixed_dict.values())
    total_beginner = sum(len(files) for files in beginner_dict.values())
    total_advanced = sum(len(files) for files in advanced_dict.values())

    print(f"Files total: {total_mixed}")
    print(f"Files Beginner: {total_beginner}")
    print(f"Files Advanced: {total_advanced}")

    print("\nConsistency Check:")
    for fold in range(1, 6):
        mixed_test = count_test_files('5fold_mixed', fold, data_dir)
        beginner_test = count_test_files('5fold_beginner', fold, data_dir)
        advanced_test = count_test_files('5fold_advanced', fold, data_dir)

        print(f"Fold {fold}: Mixed={mixed_test}, BM={beginner_test}, FM={advanced_test}")
        print(f"  Sum BM+FM: {beginner_test + advanced_test} (should be {mixed_test})")

def count_test_files(folder, fold, data_dir):
    """Counts test files in a specific fold."""
    base_dir = Path(data_dir).expanduser().parent
    test_file = base_dir / folder / f'fold{fold}' / 'test.txt'
    if test_file.exists():
        with open(test_file, 'r') as fh:
            return len(fh.read().splitlines())
    return 0

if __name__ == "__main__":
    # Example usage
    export_full_dataset_features(segment_counts=[1, 5, 10, 15, 20], modalities=["2d", "3d"], include_concat=True)
    create_consistent_kfold_splits(
        data_dir=KEYPOINT_DIR_3D,
        n_splits=5,
        random_state=42,
        segment_counts=[1, 5, 10, 15, 20],
        modalities=("3d", "2d"),
        include_concat=True,
    )
