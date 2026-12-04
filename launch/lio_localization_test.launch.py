#!/usr/bin/env python3
"""MuJoCo physics + the LIO localization chain only (no planning stack).

For S0 localization drift/ATE runs: the scenario driver publishes
/motion_control itself, so no planner or MPC may command the chassis.
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetLaunchConfiguration,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

from ats_mujoco_sim.launch_args import (
    CHASSIS_LIDAR_MOUNT_KEYS,
    load_chassis_lidar_mount,
    load_lio_arguments,
    load_mujoco_launch_defaults,
    load_profile_chassis_model,
    resolve_chassis_profile,
)
from ats_mujoco_sim.lio_launch import lio_chain_nodes

DEFAULTS_LIO_TEST = load_mujoco_launch_defaults("lio_localization_test")
ARGUMENTS = load_lio_arguments("lio_localization_test")


def _chain(context, *args, **kwargs):
    return lio_chain_nodes(context.launch_configurations)


def generate_launch_description() -> LaunchDescription:
    share = FindPackageShare("ats_mujoco_sim")
    d = DEFAULTS_LIO_TEST
    model = PathJoinSubstitution([share, "models", LaunchConfiguration("model_file")])

    def _resolve_chassis(context):
        lc = context.launch_configurations
        chassis, cp_file, _ = resolve_chassis_profile(
            lc["params_file"], lc.get("chassis_type", ""), lc.get("chassis_params_file", "")
        )
        actions = [
            SetLaunchConfiguration("chassis_type", chassis),
            SetLaunchConfiguration("chassis_params_file", cp_file),
        ]
        if not lc.get("model_file", "").strip():
            actions.append(SetLaunchConfiguration(
                "model_file", load_profile_chassis_model("lio_localization_test", chassis)
            ))
        lidar_mount = load_chassis_lidar_mount(chassis)
        for key in CHASSIS_LIDAR_MOUNT_KEYS:
            if not lc.get(key, "").strip():
                actions.append(SetLaunchConfiguration(key, lidar_mount[key]))
        return actions

    return LaunchDescription([
        *[
            DeclareLaunchArgument(n, default_value="" if n in CHASSIS_LIDAR_MOUNT_KEYS else v)
            for n, v in ARGUMENTS.items()
        ],
        DeclareLaunchArgument("chassis_type", default_value=""),
        DeclareLaunchArgument("chassis_params_file", default_value=""),
        DeclareLaunchArgument("model_file", default_value=""),
        DeclareLaunchArgument("start_x", default_value=d["start_x"]),
        DeclareLaunchArgument("start_y", default_value=d["start_y"]),
        DeclareLaunchArgument("start_z", default_value=d["start_z"]),
        DeclareLaunchArgument("start_yaw", default_value=d["start_yaw"]),
        DeclareLaunchArgument("params_file", default_value=PathJoinSubstitution([
            FindPackageShare("ats_sentry_bringup"), "params", "node_params.yaml"])),
        DeclareLaunchArgument("sim_rate_hz", default_value=d["sim_rate_hz"]),
        DeclareLaunchArgument("lidar_rate_hz", default_value=d["lidar_rate_hz"]),
        DeclareLaunchArgument("lidar_downsample", default_value=d["lidar_downsample"]),
        OpaqueFunction(function=_resolve_chassis),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([share, "launch", "ats_mujoco_sim.launch.py"])),
            launch_arguments={
                "params_file": LaunchConfiguration("params_file"),
                "chassis_params_file": LaunchConfiguration("chassis_params_file"),
                "chassis_type": LaunchConfiguration("chassis_type"),
                "model_path": model,
                "scene_file": model,
                "enable_static_walls": "false",
                "use_viewer": "false",
                "show_viewer": "false",
                "enable_lidar": "true",
                "enable_tof": "false",
                "lidar_backend": "cpu",
                "lidar_rate_hz": LaunchConfiguration("lidar_rate_hz"),
                "lidar_downsample": LaunchConfiguration("lidar_downsample"),
                "sim_rate_hz": LaunchConfiguration("sim_rate_hz"),
                "start_x": LaunchConfiguration("start_x"),
                "start_y": LaunchConfiguration("start_y"),
                "start_z": LaunchConfiguration("start_z"),
                "start_yaw": LaunchConfiguration("start_yaw"),
                "publish_map_to_odom_tf": "false",
                **{name: LaunchConfiguration(name) for name in ARGUMENTS},
            }.items(),
        ),
        TimerAction(period=1.0, actions=[OpaqueFunction(function=_chain)]),
    ])
