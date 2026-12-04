"""Launch arguments shared by the MuJoCo launch files, loaded from YAML config."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import yaml

# Chassis-dependent LiDAR mount keys (resolved from lidar_mount_by_chassis in mujoco_launch_defaults.yaml).
CHASSIS_LIDAR_MOUNT_KEYS = (
    "lidar_mount_preset",
    "lidar_mount_x",
    "lidar_mount_y",
    "lidar_mount_height",
    "lidar_mount_tilt_direction",
    "lidar_mount_tilt_deg",
)

# Keys that belong to the shared LIO/sensor launch-argument dictionary.
_LIO_ARGUMENT_KEYS = (
    "start_roll",
    "start_pitch",
    "enable_test_obstacle_fixture",
    "use_identified_odometry",
    "localization_source",
    "imu_topic",
    "imu_rate_hz",
    "ground_truth_odom_topic",
    "ground_truth_rate_hz",
    "livox_points_topic",
    "lidar_segment_ms",
    "lidar_state_queue_depth",
    "lidar_threads",
    "lidar_max_range",
    "lidar_self_exclusion",
    "noise_seed",
    "enable_range_noise",
    "range_noise_sigma_m",
    "enable_imu_noise",
    "enable_imu_saturation",
    *CHASSIS_LIDAR_MOUNT_KEYS,
    "base_footprint_height",
)


def _as_launch_str(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def resolve_mujoco_launch_defaults_path(config_path: Optional[str] = None) -> Path:
    if config_path:
        return Path(config_path)
    # 1) Installed ROS 2 share directory when available.
    try:
        from ament_index_python.packages import get_package_share_directory
        installed = Path(get_package_share_directory("ats_mujoco_sim")) / "config" / "mujoco_launch_defaults.yaml"
        if installed.is_file():
            return installed
    except Exception:
        pass
    # 2) Source-tree fallback (works without sourcing ROS or during static inspection).
    return Path(__file__).resolve().parents[1] / "config" / "mujoco_launch_defaults.yaml"


def resolve_default_node_params_path() -> Path:
    """Resolve the formal root node_params.yaml path."""
    try:
        from ament_index_python.packages import get_package_share_directory
        installed = Path(get_package_share_directory("ats_sentry_bringup")) / "params" / "node_params.yaml"
        if installed.is_file():
            return installed
    except Exception:
        pass
    return Path(__file__).resolve().parents[3] / "ats_sentry_bringup" / "params" / "node_params.yaml"


def resolve_chassis_profile(
    params_path: str = "",
    chassis_arg: str = "",
    chassis_params_arg: str = "",
) -> Tuple[str, str, Dict[str, dict]]:
    """Resolve (chassis_type, chassis_params_file, merged_node_params) from node_params.yaml + chassis_*.yaml."""
    default_params = resolve_default_node_params_path()
    resolved_params = Path(params_path).resolve() if (params_path or "").strip() else default_params
    base_raw = yaml.safe_load(resolved_params.read_text(encoding="utf-8")) or {} if resolved_params.is_file() else {}
    chassis = (chassis_arg or "").strip().lower()
    if not chassis:
        chassis = str(
            ((base_raw.get("chassis_profile") or {}).get("ros__parameters") or {}).get("chassis_type", "")
        ).strip().lower()
    if chassis not in ("swerve", "omni_x"):
        raise ValueError(
            f"chassis_type must be 'swerve' or 'omni_x' (configured in {str(resolved_params)!r} "
            f"under chassis_profile.ros__parameters.chassis_type), got {chassis!r}"
        )
    cp_str = (chassis_params_arg or "").strip()
    if cp_str:
        cp_path = Path(cp_str)
    else:
        sibling = resolved_params.parent / f"chassis_{chassis}.yaml"
        cp_path = sibling if sibling.is_file() else default_params.parent / f"chassis_{chassis}.yaml"
    if not cp_path.is_file():
        raise FileNotFoundError(f"Chassis parameter file not found: {cp_path}")
    chassis_raw = yaml.safe_load(cp_path.read_text(encoding="utf-8")) or {}
    merged: Dict[str, dict] = {}
    for source in (base_raw, chassis_raw):
        for node_name, section in source.items():
            if isinstance(section, dict) and isinstance(section.get("ros__parameters"), dict):
                merged.setdefault(node_name, {}).update(section["ros__parameters"])
    return chassis, str(cp_path), merged


def load_chassis_lidar_mount(
    chassis_type: str,
    config_path: Optional[str] = None,
) -> Dict[str, str]:
    """Load chassis-specific LiDAR mount preset from config/mujoco_launch_defaults.yaml."""
    path = resolve_mujoco_launch_defaults_path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    mounts = raw.get("lidar_mount_by_chassis") or {}
    chassis = (chassis_type or "").strip().lower()
    if chassis not in mounts:
        raise ValueError(f"No lidar_mount_by_chassis entry for chassis_type={chassis!r} in {path}")
    return {str(key): _as_launch_str(value) for key, value in mounts[chassis].items()}


def load_profile_chassis_model(
    profile: str,
    chassis_type: str,
    config_path: Optional[str] = None,
) -> str:
    """Resolve scene XML model filename for (profile, chassis_type) from mujoco_launch_defaults.yaml."""
    path = resolve_mujoco_launch_defaults_path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    profile_cfg = (raw.get("profiles") or {}).get(profile) or {}
    chassis = (chassis_type or "").strip().lower()
    chassis_models = profile_cfg.get("chassis_models") or {}
    if chassis in chassis_models:
        return str(chassis_models[chassis])
    if "model_file" in profile_cfg:
        return str(profile_cfg["model_file"])
    raise ValueError(f"No model_file configured for profile={profile!r}, chassis_type={chassis!r} in {path}")


def load_mujoco_launch_defaults(
    profile: Optional[str] = None,
    config_path: Optional[str] = None,
) -> Dict[str, str]:
    """Load merged launch defaults (localization + auto_mapping + simulation + profile)."""
    path = resolve_mujoco_launch_defaults_path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    merged: Dict[str, str] = {}
    for section in ("localization", "auto_mapping", "simulation"):
        for key, value in (raw.get(section) or {}).items():
            if not isinstance(value, dict):
                merged[str(key)] = _as_launch_str(value)
    if profile:
        profile_cfg = (raw.get("profiles") or {}).get(profile) or {}
        for key, value in profile_cfg.items():
            if not isinstance(value, dict):
                merged[str(key)] = _as_launch_str(value)
    return merged


def load_lio_arguments(
    profile: Optional[str] = None,
    config_path: Optional[str] = None,
    chassis_type: Optional[str] = None,
) -> Dict[str, str]:
    """Return the shared LIO/sensor argument defaults for a given MuJoCo profile."""
    merged = load_mujoco_launch_defaults(profile=profile, config_path=config_path)
    mount_chassis = (chassis_type or "").strip().lower()
    if not mount_chassis:
        try:
            mount_chassis, _, _ = resolve_chassis_profile()
        except Exception:
            mount_chassis = "swerve"
    merged.update(load_chassis_lidar_mount(mount_chassis, config_path=config_path))
    return {key: merged[key] for key in _LIO_ARGUMENT_KEYS if key in merged}


# Dynamically loaded from config/mujoco_launch_defaults.yaml (no inline hardcoding).
SIM_LIO_ARGUMENTS: Dict[str, str] = load_lio_arguments()
