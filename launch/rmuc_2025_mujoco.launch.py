#!/usr/bin/env python3
"""Launch the RMUC 2025 MuJoCo field with the ATS navigation chain."""

import os
import tempfile
import uuid

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetLaunchConfiguration,
    TimerAction,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit, OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import IfElseSubstitution, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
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
from ats_mujoco_sim.robot_description import robot_state_publisher_nodes

_WAIT_READY_SCRIPT = (
    "import os, sys, time\n"
    "p = sys.argv[1]\n"
    "deadline = time.monotonic() + 180.0\n"
    "while not os.path.exists(p) and time.monotonic() < deadline:\n"
    "    time.sleep(0.1)\n"
    "sys.exit(0 if os.path.exists(p) else 1)\n"
)

DEFAULTS_2025 = load_mujoco_launch_defaults("rmuc_2025")
LIO_ARGUMENTS_2025 = load_lio_arguments("rmuc_2025")


def generate_launch_description() -> LaunchDescription:
    localization_source = LaunchConfiguration("localization_source")
    lio_mode = PythonExpression(["'", localization_source, "' == 'lio'"])
    truth_mode = PythonExpression(["'", localization_source, "' != 'lio'"])
    # localization_source:=lio runs the whole stack on the simulator's /clock.
    def _auto(name, truth_default, lio_default):
        """'auto' resolves to the truth or the lio default; anything else passes through."""
        return PythonExpression([
            "('", lio_default, "' if '", localization_source, "' == 'lio' else '",
            truth_default, "') if '", LaunchConfiguration(name), "' == 'auto' else '",
            LaunchConfiguration(name), "'",
        ])

    def _wall_window(seconds):
        """A node's wall-clock window, stretched by lio_lease_wall_scale in lio (slower than real time)."""
        # auto: 4x headless; 20x when the MuJoCo viewer or RViz drops the real-time factor.
        scale = LaunchConfiguration("lio_lease_wall_scale")
        windows = ["('", LaunchConfiguration("use_viewer"), "'.lower() == 'true' or '",
                   LaunchConfiguration("use_rviz"), "'.lower() == 'true')"]
        return ParameterValue(
            PythonExpression([
                str(seconds), " * ((20.0 if ", *windows, " else 4.0) if '", scale,
                "' == 'auto' else float('", scale, "')) if '", localization_source,
                "' == 'lio' else ", str(seconds),
            ]),
            value_type=float,
        )

    use_sim_time = PythonExpression([
        "'", localization_source, "' == 'lio' or '",
        LaunchConfiguration("use_sim_time"), "'.lower() in ('true', '1')",
    ])
    planning_grid_owner = LaunchConfiguration("planning_grid_owner")
    slam = LaunchConfiguration("slam")
    chassis_type = LaunchConfiguration("chassis_type")
    chassis_params_file = LaunchConfiguration("chassis_params_file")
    model_file = LaunchConfiguration("model_file")
    rmuc_2025_navigation_profile = PathJoinSubstitution([
        FindPackageShare("ats_mujoco_sim"),
        "config",
        "rmuc_2025_navigation.yaml",
    ])
    lio_odom_navigation_profile = PathJoinSubstitution([
        FindPackageShare("ats_mujoco_sim"), "config", "rog_map_lio_odom.yaml",
    ])

    static_map = Node(
        package="ats_mujoco_sim",
        executable="static_map_publisher",
        name="static_map_publisher",
        output="screen",
        condition=UnlessCondition(slam),
        parameters=[{
            "use_sim_time": use_sim_time,
            "map_yaml_file": LaunchConfiguration("map_yaml_file"),
            "map_topic": "/map",
            "frame_id": "map",
        }],
    )
    # /terrain_map 只进 terrain_analysis_ext 的 4 m 近域点云 /terrain_map_ext（建图模式的
    # pointcloud_to_laserscan 与 RViz 在用），/traversability_grid 由 terrain_analysis_ext 自己的
    # 体素统计算出、不读它（调研报告 9.4 第 5 项），所以导航默认不启动。
    terrain = Node(
        package="terrain_analysis",
        executable="terrainAnalysis",
        name="terrain_analysis",
        output="screen",
        parameters=[LaunchConfiguration("params_file"), {"use_sim_time": use_sim_time}],
        condition=IfCondition(LaunchConfiguration("launch_terrain_analysis")),
    )
    # The RMUC profile overrides the planar lattice resolution here: the
    # traversability/slope grids are published at planarVoxelSize and sampled
    # nearest-cell into the 0.10 m planning grid, so the lattice size bounds how
    # far a single coarse obstacle verdict can over-report westward.
    terrain_ext = Node(
        package="terrain_analysis_ext",
        executable="terrainAnalysisExt",
        name="terrain_analysis_ext",
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            rmuc_2025_navigation_profile,
            LaunchConfiguration("scene_navigation_profile"),
            {"use_sim_time": use_sim_time},
        ],
    )
    fusion_parameters = {
            "use_identified_odometry": ParameterValue(LaunchConfiguration("use_identified_odometry"), value_type=bool),
            "identified_odom_topic": "/odometry_identified",
            "identity_monitor_topic": "/aft_mapped_to_init_identified",
            "use_sim_time": use_sim_time,
            "odom_topic": LaunchConfiguration("fusion_odom_topic"),
            "localization_topic": "/localization",
            "observation_topic": "/relocalization_observation",
            "status_topic": "/localization/status",
            "map_frame": "map",
            "odom_frame": "odom",
            "robot_base_frame": "gimbal_yaw_odom",
            "publish_tf": True,
            "allow_initial_identity": True,
            # Match ROGMap/planning odom patience. A 0.5 s blip under dense GICP
            # CPU load forces LOST before the first coarse+fine window can accept,
            # which opens multi_guess and historically wandered off origin.
            "odom_timeout_s": 2.0,
            "observation_timeout_s": 3.0,
            # Cold-start identity prior & slow-RTF (~0.25-0.30x) tunnel traversal need
            # enough wall-clock budget (~15 sim_s) before LOST opens the lattice.
            "observation_lost_timeout_s": 45.0,
            # 超过 epoch 阈值（0.05 m/0.05 rad）但不超过 0.20 m/0.10 rad 的 GICP 修正直接改
            # map->odom、不推进 epoch。此前出发后首次确认修正（实测 5~9 cm）都推进 epoch，
            # GoalManager 急停并整链重规划约 1.35 s；规划器复检按当前 TF 重新表达已提交参考，
            # MPC 在 odom 执行。超过上界的跳变仍推进 epoch。
            "continuous_correction_max_translation": 0.20,
            "continuous_correction_max_yaw": 0.10,
    }
    localization_fusion = Node(
        package="small_gicp_relocalization",
        executable="localization_fusion_node",
        name="localization_fusion",
        output="screen",
        condition=IfCondition(truth_mode),
        parameters=[LaunchConfiguration("params_file"), fusion_parameters],
    )
    # In lio mode odom is Point-LIO's start frame (origin on the ground below
    # the start pose, yaw = start yaw), so the known start pose is the initial
    # map->odom seed instead of the identity truth mode uses.
    localization_fusion_lio = Node(
        package="small_gicp_relocalization",
        executable="localization_fusion_node",
        name="localization_fusion",
        output="screen",
        condition=IfCondition(lio_mode),
        parameters=[LaunchConfiguration("params_file"), {
            **fusion_parameters,
            "allow_initial_identity": False,
            "use_initial_map_to_odom": True,
            "initial_map_to_odom_x": ParameterValue(LaunchConfiguration("start_x"), value_type=float),
            "initial_map_to_odom_y": ParameterValue(LaunchConfiguration("start_y"), value_type=float),
            # odom's initial datum is start_z minus the configured base height.
            # It approximates supporting ground on a level, settled spawn; a
            # contact-free elevated spawn or uneven ground need not equal terrain z.
            # A fixed 0.0 left GICP a 0.2-0.3 m vertical error on raised ground, which is
            # outside its 0.45 m correspondence reach once the first guess is off in x/y/yaw.
            "initial_map_to_odom_z": ParameterValue(
                PythonExpression([
                    "float('", LaunchConfiguration("start_z"), "') - float('",
                    LaunchConfiguration("base_footprint_height"), "')",
                ]),
                value_type=float,
            ),
            "initial_map_to_odom_yaw": ParameterValue(LaunchConfiguration("start_yaw"), value_type=float),
            # The fusion node ages the accepted observation on the steady (wall) clock: 3 s against a
            # GICP refresh of 1 s scan time (node_params.yaml: "smaller than fusion's 3 s lease").
            # The simulation runs at about 0.4x real time, so one refresh + accumulation + two
            # confirmations takes about 6.5 wall seconds and the lease expired every cycle
            # (DEGRADED 44 % of a red-box run, report 5.1.4 B2).  Scale the lease by the slowdown so
            # the design ratio holds; GICP's quality gates are untouched.
            "observation_timeout_s": _wall_window(3.0),
        }],
    )
    # MuJoCo publishes /registered_scan in odom/world coordinates.  Its matching
    # prior PCD uses the same map coordinates, so GICP consumes odom coordinates
    # directly.  Fusion remains the sole map->odom authority.
    relocalization = Node(
        package="small_gicp_relocalization",
        executable="small_gicp_relocalization_node",
        name="small_gicp_relocalization",
        output="screen",
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration("launch_small_gicp_relocalization"),
            "'.lower() in ('true', '1') and ", truth_mode,
        ])),
        # The scene profile may carry a small_gicp_relocalization section (RMUL needs finer covariance
        # scales than the RMUC defaults); scenes without that section keep node_params.yaml unchanged.
        parameters=[LaunchConfiguration("params_file"), LaunchConfiguration("scene_navigation_profile"), {
            "use_sim_time": use_sim_time,
            "prior_pcd_file": LaunchConfiguration("prior_pcd_file"),
            "map_frame": "map",
            "odom_frame": "odom",
            "robot_base_frame": "gimbal_yaw_odom",
            "publish_tf": False,
        }],
    )

    def lio_relocalization(context, *args, **kwargs):
        # GICP's initial guess must equal the fusion seed: odom is the
        # Point-LIO start frame, so map->odom is the known start pose.
        lc = context.launch_configurations
        mapping_mode = lc["slam"].lower() in ("true", "1")
        if (lc["localization_source"] != "lio" or
                (not mapping_mode and
                 lc["launch_small_gicp_relocalization"].lower() not in ("true", "1"))):
            return []
        init_pose = [
            float(lc["start_x"]), float(lc["start_y"]),
            float(lc["start_z"]) - float(lc["base_footprint_height"]),
            0.0, 0.0, float(lc["start_yaw"]),
        ]
        reloc_overrides = {
            "use_sim_time": True,
            "prior_pcd_file": lc["prior_pcd_file"],
            "mapping_mode": mapping_mode,
            "require_odom_identity": lc["use_identified_odometry"].lower() == "true",
            "map_frame": "map",
            "odom_frame": "odom",
            "robot_base_frame": "gimbal_yaw_odom",
            "publish_tf": False,
            "init_pose": init_pose,
        }
        ox_str = lc.get("odom_layer_origin_x", "").strip()
        oy_str = lc.get("odom_layer_origin_y", "").strip()
        if ox_str and oy_str:
            reloc_overrides["mapping.origin"] = [float(ox_str), float(oy_str), -10.0]
        return [Node(
            package="small_gicp_relocalization",
            executable="small_gicp_relocalization_node",
            name="small_gicp_relocalization",
            output="screen",
            parameters=[lc["params_file"], lc["scene_navigation_profile"], reloc_overrides],
        )]

    def lio_chain(context, *args, **kwargs):
        return lio_chain_nodes(context.launch_configurations)

    def robot_model(context, *args, **kwargs):
        # Vehicle shape for the RViz RobotModel; it publishes no TF (see robot_description.py).
        return robot_state_publisher_nodes(context.launch_configurations)

    # One process: the map node (/ats_rog_map) and the planning-map owner
    # (/ats_rog_map_adapter), which calls the projection in-process. `name=` is
    # left unset so launch_ros writes the override dict under '/**' and both nodes
    # receive it; each declares only its own keys, and the shared keys
    # (use_sim_time, require_odom_identity, planning_grid_owner) mean the same
    # thing in both. YAML sections stay keyed by node name.
    # planning_grid_owner:=rc_esdf starts the map node alone.
    def rog_map_nodes(context, *args, **kwargs):
        lc = context.launch_configurations
        rog_overrides = {
            "use_sim_time": use_sim_time,
            "planning_grid_owner": planning_grid_owner,
            "require_odom_identity": ParameterValue(LaunchConfiguration("use_identified_odometry"), value_type=bool),
            "identity_timeout_sec": _wall_window(1.0),
            "odom_layer.base_ground_offset": ParameterValue(
                LaunchConfiguration("base_footprint_height"), value_type=float),
            "mapping_mode": ParameterValue(slam, value_type=bool),
            "allow_missing_static_map": ParameterValue(slam, value_type=bool),
            "robot_unknown_clear_footprint": ParameterValue(slam, value_type=bool),
            "use_static_map_obstacles": ParameterValue(
                PythonExpression(["'", slam, "'.lower() != 'true'"]), value_type=bool),
            # The adapter ages /localization/status on the wall clock (1.0 s); its
            # projection TF lookup waits 0.1 s of sim time, i.e. 0.1 * slowdown wall
            # seconds with no status received. Scale it by the slowdown like the
            # fusion lease; truth mode keeps node_params.yaml.
            "localization_status_timeout_sec": _wall_window(1.0),
        }
        ox_str = lc.get("odom_layer_origin_x", "").strip()
        oy_str = lc.get("odom_layer_origin_y", "").strip()
        if ox_str and oy_str:
            rog_overrides["odom_layer.origin_x"] = float(ox_str)
            rog_overrides["odom_layer.origin_y"] = float(oy_str)
        return [Node(
            package="ats_rog_map",
            executable="ats_rog_map_node",
            output="screen",
            parameters=[LaunchConfiguration("params_file"), chassis_params_file,
                        rmuc_2025_navigation_profile,
                        LaunchConfiguration("scene_navigation_profile"),
                        IfElseSubstitution(lio_mode, lio_odom_navigation_profile,
                                           LaunchConfiguration("scene_navigation_profile")),
                        rog_overrides],
        )]

    rog_map = OpaqueFunction(function=rog_map_nodes)

    def _opt_float(lc, key):
        raw = lc.get(key, "").strip()
        return float(raw) if raw else None

    def _opt_bool(lc, key):
        raw = lc.get(key, "").strip().lower()
        if raw in ("true", "1"):
            return True
        if raw in ("false", "0"):
            return False
        return None

    def _make_nav_core_nodes(context):
        lc = context.launch_configurations
        chassis, cp_file, merged = resolve_chassis_profile(
            lc["params_file"], lc["chassis_type"], lc["chassis_params_file"]
        )
        use_sim_time_val = (
            lc["localization_source"] == "lio"
            or lc["use_sim_time"].lower() in ("true", "1")
        )
        slam_val = lc["slam"].lower() in ("true", "1")
        params_path = lc["params_file"]
        scene_nav_profile = lc["scene_navigation_profile"]

        max_lin_v = _opt_float(lc, "max_linear_speed")
        max_lin_a = _opt_float(lc, "max_linear_accel")
        max_ang_v = _opt_float(lc, "max_angular_z")
        max_ang_a = _opt_float(lc, "max_angular_accel")
        wheel_r = _opt_float(lc, "wheel_radius")
        max_wheel_v = _opt_float(lc, "max_wheel_speed")
        max_wheel_a = _opt_float(lc, "max_wheel_acceleration")
        max_steer_r = _opt_float(lc, "max_steer_rate")
        force_follow = _opt_bool(lc, "force_body_yaw_follow")
        follow_clr = _opt_float(lc, "body_yaw_follow_clearance")
        spin_en = _opt_bool(lc, "spin_enabled")
        spin_r = _opt_float(lc, "spin_rate")
        idle_spin_en = _opt_bool(lc, "idle_spin_enabled")
        idle_spin_r = _opt_float(lc, "idle_spin_rate")

        gm_overrides = {
            "use_sim_time": use_sim_time_val,
            "require_localization_status": True,
            "require_accepted_localization": True,
            "planner_start_in_planning_frame": True,
            # Keep estimator/control convergence tighter than the independent
            # 8 cm truth acceptance gate; prior mode aligns with node_params.yaml (0.05 m).
            "goal_position_tolerance": 0.03 if slam_val else 0.05,
            # Intermediate mapping waypoints can explicitly request a wider
            # bounded disk. Zero/default and final goals remain 0.03 m / 0.05 m.
            "max_goal_position_tolerance": 0.10 if slam_val else 0.08,
            # Motion progress uses ROS time when simulation time is active.
            # Keep physical intervals independent of rendering/LIO speed;
            # health leases elsewhere still use their steady-clock windows.
            "replan_stall_timeout_sec": 4.0,
            "replan_min_interval_sec": 2.0,
        }
        if idle_spin_en is not None:
            gm_overrides["idle_spin_enabled"] = idle_spin_en
        if idle_spin_r is not None:
            gm_overrides["idle_spin_rate"] = idle_spin_r
        goal_manager = Node(
            package="ats_goal_manager",
            executable="ats_goal_manager_node",
            name="ats_goal_manager",
            output="screen",
            parameters=[params_path, cp_file, rmuc_2025_navigation_profile, gm_overrides],
        )

        minco_overrides = {
            "use_sim_time": use_sim_time_val,
            # Admission offset plus MPC stopping error must fit inside
            # the manager's unchanged success disk (0.03 m mapping / 0.05 m prior).
            "goal_admission_position_tolerance": 0.02 if slam_val else 0.04,
            "goal_admission_position_step": 0.005 if slam_val else 0.01,
        }
        if force_follow is not None:
            minco_overrides["force_body_yaw_follow"] = force_follow
        if follow_clr is not None:
            minco_overrides["body_yaw_follow_clearance"] = follow_clr
        if spin_en is not None:
            minco_overrides["spin_enabled"] = spin_en
        if spin_r is not None:
            minco_overrides["spin_rate"] = spin_r
        if max_lin_v is not None:
            minco_overrides["reference_speed"] = max_lin_v
            minco_overrides["max_velocity"] = max_lin_v
        if max_lin_a is not None:
            minco_overrides["max_acceleration"] = max_lin_a
            minco_overrides["max_lateral_acceleration"] = max_lin_a
        if max_ang_v is not None:
            minco_overrides["yaw_rate_limit"] = max_ang_v
        if max_ang_a is not None:
            minco_overrides["yaw_acceleration_limit"] = max_ang_a
            minco_overrides["spin_angular_accel"] = max_ang_a
        if max_wheel_v is not None:
            minco_overrides["wheel_speed_time_scaling_limit"] = (
                round(max(0.5, max_wheel_v - 0.15), 3)
                if chassis == "omni_x"
                else round(max(0.5, max_wheel_v * 0.91667), 3)
            )
        minco = Node(
            package="minco_planner",
            executable="minco_planner_node",
            name="minco_planner",
            output="screen",
            parameters=[
                params_path,
                cp_file,
                rmuc_2025_navigation_profile,
                scene_nav_profile,
                minco_overrides,
            ],
        )

        mpc_overrides = {
            "use_sim_time": use_sim_time_val,
            "command_topic": "/cmd_vel/autonomy_raw",
            "goal_position_tolerance": 0.01 if slam_val else 0.015,
            # MINCO can admit up to 0.09 rad of yaw offset (0.15 * 0.60).
            # Leave room for it within the manager's original 0.15 rad success arc
            # in both mapping and prior modes.
            "goal_yaw_tolerance": 0.05,
            "execution_command_topic": "/planner/execution_command",
            "require_localization_status": True,
            "solver_mode": lc["solver_mode"],
            "telemetry_sampling_window_cycles": int(lc["telemetry_sampling_window_cycles"]),
            # LIO scan-rate odometry now arrives at 10 Hz in simulation time;
            # retain the existing wall-clock slowdown allowance for this input.
            "odometry_timeout": _wall_window(0.25),
        }
        if max_lin_v is not None:
            mpc_overrides["max_vx"] = max_lin_v
            mpc_overrides["max_vy"] = max_lin_v
        if max_ang_v is not None:
            mpc_overrides["max_wz"] = max_ang_v
        if max_lin_a is not None:
            mpc_overrides["max_ax"] = max_lin_a
            mpc_overrides["max_ay"] = max_lin_a
        if max_ang_a is not None:
            mpc_overrides["max_awz"] = max_ang_a
        if wheel_r is not None:
            mpc_overrides["wheel_radius"] = wheel_r
        if max_wheel_v is not None:
            mpc_overrides["max_wheel_speed"] = max_wheel_v
        if max_wheel_a is not None:
            mpc_overrides["max_wheel_acceleration"] = max_wheel_a
        if max_steer_r is not None:
            mpc_overrides["max_steer_rate"] = max_steer_r
        mpc = Node(
            package="ats_swerve_mpc",
            executable="ats_swerve_mpc_node",
            name="ats_swerve_mpc",
            output="screen",
            parameters=[params_path, cp_file, mpc_overrides],
        )

        cvt_yaml = merged["chassis_vel_transform"]
        bridge_max_lin = max_lin_v if max_lin_v is not None else float(cvt_yaml["max_linear_speed"])
        bridge_max_ang = max_ang_v if max_ang_v is not None else float(cvt_yaml["max_angular_speed"])
        twist_bridge = Node(
            package="ats_mujoco_sim",
            executable="twist_to_motion_ctrl",
            name="twist_to_motion_ctrl",
            output="screen",
            parameters=[{
                "input_topic": "/cmd_vel/selected",
                "output_topic": "/motion_control",
                "max_linear_speed": bridge_max_lin,
                "max_angular_z": bridge_max_ang,
            }],
        )
        return [goal_manager, minco, mpc, twist_bridge]

    nav_core_nodes = OpaqueFunction(function=_make_nav_core_nodes)
    cmd_vel_arbiter = Node(
        package="ats_cmd_vel_arbiter",
        executable="cmd_vel_arbiter_node",
        name="cmd_vel_arbiter",
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            {
                "use_sim_time": use_sim_time,
                "manual_cmd_vel_topic": "/cmd_vel",
                "autonomy_cmd_vel_topic": "/cmd_vel/autonomy_raw",
                "selected_cmd_vel_topic": "/cmd_vel/selected",
                "planner_status_topic": "/minco/planning_status",
                "map_ready_topic": "/rog_map_adapter/ready",
                "require_serial_link": False,
            },
        ],
    )
    sim_ready_file_path = os.path.join(
        tempfile.gettempdir(),
        f"ats_mujoco_sim_ready_{os.getpid()}_{uuid.uuid4().hex[:8]}.flag",
    )
    rviz_needs_sim_ready = PythonExpression([
        "'", LaunchConfiguration("launch_physics"), "'.lower() in ('true', '1') and ('",
        LaunchConfiguration("use_rviz"), "'.lower() in ('true', '1') or '",
        LaunchConfiguration("launch_mujoco_rviz"), "'.lower() in ('true', '1'))",
    ])

    def _make_sim_launch(context):
        lc = context.launch_configurations
        chassis, cp_file, merged = resolve_chassis_profile(
            lc["params_file"], lc["chassis_type"], lc["chassis_params_file"]
        )
        mpc_yaml = merged["ats_swerve_mpc"]
        sim_share = get_package_share_directory("ats_mujoco_sim")
        model_path_str = os.path.join(sim_share, "models", lc["model_file"])
        sim_wheel_radius = lc.get("wheel_radius", "").strip() or str(mpc_yaml["wheel_radius"])
        sim_max_wheel_speed = lc.get("max_wheel_speed", "").strip() or str(mpc_yaml["max_wheel_speed"])
        sim_max_wheel_accel = lc.get("max_wheel_acceleration", "").strip() or str(mpc_yaml["max_wheel_acceleration"])
        sim_max_steer_rate = lc.get("max_steer_rate", "").strip() or str(mpc_yaml["max_steer_rate"])
        return [IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(sim_share, "launch", "ats_mujoco_sim.launch.py")),
            launch_arguments={
                "params_file": lc["params_file"],
                "chassis_params_file": cp_file,
                "model_path": model_path_str,
                "scene_file": model_path_str,
                "enable_static_walls": LaunchConfiguration("enable_static_walls"),
                "map_ready_file": "",
                "map_wait_timeout_sec": "0.0",
                "sim_ready_file": IfElseSubstitution(rviz_needs_sim_ready, sim_ready_file_path, ""),
                "start_x": LaunchConfiguration("start_x"),
                "start_y": LaunchConfiguration("start_y"),
                "start_z": LaunchConfiguration("start_z"),
                "start_yaw": LaunchConfiguration("start_yaw"),
                "use_viewer": LaunchConfiguration("use_viewer"),
                "show_viewer": LaunchConfiguration("show_viewer"),
                "viewer_rate_hz": LaunchConfiguration("viewer_rate_hz"),
                "launch_mujoco_rviz": LaunchConfiguration("launch_mujoco_rviz"),
                "rviz_config_file": LaunchConfiguration("rviz_config_file"),
                "rviz_delay_sec": LaunchConfiguration("rviz_delay_sec"),
                "sim_rate_hz": _auto("sim_rate_hz", "300.0", "400.0"),
                "feedback_rate_hz": LaunchConfiguration("feedback_rate_hz"),
                "truth_rate_hz": LaunchConfiguration("truth_rate_hz"),
                "command_timeout": LaunchConfiguration("command_timeout"),
                "chassis_type": chassis,
                "wheel_radius": sim_wheel_radius,
                "max_wheel_speed": sim_max_wheel_speed,
                "max_wheel_acceleration": sim_max_wheel_accel,
                "max_steer_rate": sim_max_steer_rate,
                "freeze_motion": LaunchConfiguration("freeze_motion"),
                "enable_lidar": LaunchConfiguration("enable_lidar"),
                "lidar_backend": LaunchConfiguration("lidar_backend"),
                "lidar_model": "mid360",
                "lidar_downsample": _auto("lidar_downsample", "0", "0"),
                "lidar_rate_hz": _auto("lidar_rate_hz", "10.0", "10.0"),
                "lidar_rate_clock": LaunchConfiguration("lidar_rate_clock"),
                "lidar_state_rate_hz": LaunchConfiguration("lidar_state_rate_hz"),
                "lidar_topic": "/local_pointcloud",
                "lidar_frame_id": "front_mid360",
                "registered_scan_topic": "/registered_scan",
                "registered_scan_frame_id": "odom",
                "odom_topic": LaunchConfiguration("mujoco_odom_topic"),
                "publish_map_to_odom_tf": "false",
                "enable_tof": LaunchConfiguration("enable_tof"),
                "tof_backend": LaunchConfiguration("tof_backend"),
                "tof_rate_hz": LaunchConfiguration("tof_rate_hz"),
                "merged_tof_topic": "/perception/tof/points_merged",
                **{name: LaunchConfiguration(name) for name in LIO_ARGUMENTS_2025},
            }.items(),
        )]

    sim_launch = OpaqueFunction(function=_make_sim_launch)
    def rviz_after_mujoco(context):
        lc = context.launch_configurations
        if lc.get("use_rviz", "false").lower() not in ("true", "1"):
            return []
        use_sim_time_val = use_sim_time.perform(context).lower() in ("true", "1")
        delay = max(0.0, float(lc.get("rviz_delay_sec", "1.0")))
        rviz_nodes = [
            Node(
                package="rviz2",
                executable="rviz2",
                name="mujoco_navigation_rviz2",
                output="screen",
                parameters=[{"use_sim_time": use_sim_time_val}],
                arguments=["-d", lc["rviz_config_file"]],
            ),
            Node(
                package="ats_mujoco_sim",
                executable="robot_footprint_marker",
                name="robot_footprint_marker",
                output="screen",
                parameters=[{"use_sim_time": use_sim_time_val}],
            ),
        ]
        if lc.get("launch_physics", "true").lower() not in ("true", "1"):
            return [TimerAction(period=delay, actions=rviz_nodes)]
        wait_for_mujoco = ExecuteProcess(
            cmd=["python3", "-c", _WAIT_READY_SCRIPT, sim_ready_file_path],
            output="screen",
        )

        def _on_mujoco_ready(event, _ctx):
            if event.returncode != 0 or not os.path.exists(sim_ready_file_path):
                return []
            if delay <= 0.0:
                return rviz_nodes
            return [TimerAction(period=delay, actions=rviz_nodes)]

        def _cleanup_ready(_event, _ctx):
            try:
                if os.path.exists(sim_ready_file_path):
                    os.unlink(sim_ready_file_path)
            except OSError:
                pass
            return []

        return [
            wait_for_mujoco,
            RegisterEventHandler(
                OnProcessExit(target_action=wait_for_mujoco, on_exit=_on_mujoco_ready)
            ),
            RegisterEventHandler(OnShutdown(on_shutdown=_cleanup_ready)),
        ]

    rviz = OpaqueFunction(function=rviz_after_mujoco)

    d = DEFAULTS_2025
    lio_arg_decls = [
        DeclareLaunchArgument(
            n,
            default_value="" if n in CHASSIS_LIDAR_MOUNT_KEYS else v,
        )
        for n, v in LIO_ARGUMENTS_2025.items()
    ]

    def _resolve_yaml_driven_configs(context):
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
                "model_file",
                load_profile_chassis_model(lc["scene_profile"], chassis),
            ))
        lidar_mount = load_chassis_lidar_mount(chassis)
        for key in CHASSIS_LIDAR_MOUNT_KEYS:
            if not lc.get(key, "").strip():
                actions.append(SetLaunchConfiguration(key, lidar_mount[key]))
        return actions

    return LaunchDescription([
        DeclareLaunchArgument(
            "scene_profile",
            default_value="rmuc_2025",
            description="Profile name in mujoco_launch_defaults.yaml used to resolve chassis_models when model_file is empty.",
        ),
        DeclareLaunchArgument(
            "chassis_type",
            default_value="",
            description="Optional override ('swerve' or 'omni_x'); empty reads chassis_profile.chassis_type from params_file.",
        ),
        DeclareLaunchArgument(
            "chassis_params_file",
            default_value="",
            description="Optional override; empty auto-resolves chassis_<chassis_type>.yaml alongside params_file.",
        ),
        DeclareLaunchArgument("start_x", default_value=d["start_x"]),
        DeclareLaunchArgument("start_y", default_value=d["start_y"]),
        DeclareLaunchArgument("start_z", default_value=d["start_z"]),
        DeclareLaunchArgument("start_yaw", default_value=d["start_yaw"]),
        DeclareLaunchArgument(
            "model_file",
            default_value="",
            description="Optional MuJoCo XML filename or absolute path; empty resolves from mujoco_launch_defaults.yaml.",
        ),
        DeclareLaunchArgument("use_viewer", default_value=d["use_viewer"]),
        DeclareLaunchArgument("show_viewer", default_value=d["show_viewer"]),
        DeclareLaunchArgument("viewer_rate_hz", default_value=d["viewer_rate_hz"]),
        DeclareLaunchArgument(
            "launch_physics",
            default_value=d["launch_physics"],
            description="Start MuJoCo physics and sensor processes.",
        ),
        DeclareLaunchArgument(
            "launch_navigation",
            default_value=d["launch_navigation"],
            description="Start map, localization, planning and control processes.",
        ),
        DeclareLaunchArgument("use_rviz", default_value=d["use_rviz"]),
        DeclareLaunchArgument("launch_mujoco_rviz", default_value=d["launch_mujoco_rviz"]),
        DeclareLaunchArgument(
            "rviz_config_file",
            default_value=PathJoinSubstitution([
                FindPackageShare("ats_mujoco_sim"), "rviz", "mujoco_navigation.rviz"
            ]),
        ),
        DeclareLaunchArgument(
            "map_yaml_file",
            default_value=PathJoinSubstitution([
                FindPackageShare("ats_sentry_bringup"), "map", d["map_yaml_name"]
            ]),
        ),
        DeclareLaunchArgument(
            "prior_pcd_file",
            default_value=PathJoinSubstitution([
                FindPackageShare("ats_sentry_bringup"), "pcd", d["prior_pcd_name"]
            ]),
            description="GICP prior map; regenerate with scripts/transform_prior_pcd.py.",
        ),
        DeclareLaunchArgument(
            "params_file",
            default_value=PathJoinSubstitution([
                FindPackageShare("ats_sentry_bringup"), "params", "node_params.yaml"
            ]),
        ),
        DeclareLaunchArgument(
            "scene_navigation_profile",
            default_value=rmuc_2025_navigation_profile,
            description="Scene-specific parameter overlay applied after the common RMUC profile.",
        ),
        DeclareLaunchArgument(
            "solver_mode",
            default_value=d["solver_mode"],
            description="ats_swerve_mpc solver mode (only 'qp' OSQP SQP-RTI is supported).",
        ),
        DeclareLaunchArgument(
            "telemetry_sampling_window_cycles",
            default_value=d["telemetry_sampling_window_cycles"],
            description="Fixed MPC telemetry sample count; 0 keeps rolling diagnostics.",
        ),
        DeclareLaunchArgument(
            "launch_terrain_analysis",
            default_value=d["launch_terrain_analysis"],
            description="Start terrain_analysis; only the near field of /terrain_map_ext uses it.",
        ),
        DeclareLaunchArgument("map_start_delay_sec", default_value=d["map_start_delay_sec"]),
        DeclareLaunchArgument("rog_map_start_delay_sec", default_value=d["rog_map_start_delay_sec"]),
        DeclareLaunchArgument("nav_start_delay_sec", default_value=d["nav_start_delay_sec"]),
        DeclareLaunchArgument("rviz_delay_sec", default_value=d["rviz_delay_sec"]),
        DeclareLaunchArgument("save_odom_layer_on_shutdown", default_value=d["save_odom_layer_on_shutdown"]),
        DeclareLaunchArgument("mapping_output_prefix", default_value=d["mapping_output_prefix"]),
        DeclareLaunchArgument("odom_layer_origin_x", default_value=d["odom_layer_origin_x"]),
        DeclareLaunchArgument("odom_layer_origin_y", default_value=d["odom_layer_origin_y"]),
        DeclareLaunchArgument(
            "planning_grid_owner",
            default_value=d["planning_grid_owner"],
            description="Launch-time planning grid owner; only rog_map is implemented in this chain.",
        ),
        DeclareLaunchArgument(
            "slam", default_value=d["slam"],
            description="Mapping mode: omit the static PGM publisher and prior-PCD relocalization.",
        ),
        DeclareLaunchArgument("use_sim_time", default_value=d["use_sim_time"]),
        DeclareLaunchArgument(
            "enable_static_walls",
            default_value=d["enable_static_walls"],
            description=(
                "兼容通用 MuJoCo 场景的静态墙体开关；"
                "当前 RMUC 主场景源 XML 已移除墙体 include，参数不会恢复墙体，保留 heightfield 地形支撑。"
            ),
        ),
        DeclareLaunchArgument("mujoco_odom_topic", default_value=d["mujoco_odom_topic"]),
        DeclareLaunchArgument("fusion_odom_topic", default_value=d["fusion_odom_topic"]),
        DeclareLaunchArgument(
            "launch_small_gicp_relocalization",
            default_value=d["launch_small_gicp_relocalization"],
            description="Run real GICP; disable only for an isolated synthetic observation fixture.",
        ),
        *lio_arg_decls,
        DeclareLaunchArgument("lio_lease_wall_scale", default_value=d["lio_lease_wall_scale"]),
        DeclareLaunchArgument("sim_rate_hz", default_value=d["sim_rate_hz"]),
        DeclareLaunchArgument("feedback_rate_hz", default_value=d["feedback_rate_hz"]),
        DeclareLaunchArgument("truth_rate_hz", default_value=d["truth_rate_hz"]),
        DeclareLaunchArgument("command_timeout", default_value=d["command_timeout"]),
        DeclareLaunchArgument("wheel_radius", default_value="",
                              description="Optional wheel radius override [m]; empty reads chassis_<chassis_type>.yaml."),
        DeclareLaunchArgument("max_wheel_acceleration", default_value="",
                              description="Optional per-wheel acceleration override [m/s^2]; empty reads chassis_<chassis_type>.yaml."),
        DeclareLaunchArgument("max_steer_rate", default_value="",
                              description="Optional steer rate override [rad/s]; empty reads chassis_<chassis_type>.yaml."),
        DeclareLaunchArgument(
            "freeze_motion",
            default_value=d["freeze_motion"],
            description="Hold the simulated chassis while keeping sensors and localization active.",
        ),
        DeclareLaunchArgument("enable_lidar", default_value=d["enable_lidar"]),
        DeclareLaunchArgument("lidar_backend", default_value=d["lidar_backend"]),
        DeclareLaunchArgument("lidar_downsample", default_value=d["lidar_downsample"]),
        DeclareLaunchArgument("lidar_rate_hz", default_value=d["lidar_rate_hz"]),
        DeclareLaunchArgument("lidar_rate_clock", default_value=d["lidar_rate_clock"]),
        DeclareLaunchArgument("lidar_state_rate_hz", default_value=d["lidar_state_rate_hz"]),
        DeclareLaunchArgument("enable_tof", default_value=d["enable_tof"]),
        DeclareLaunchArgument("tof_backend", default_value=d["tof_backend"]),
        DeclareLaunchArgument("tof_rate_hz", default_value=d["tof_rate_hz"]),
        DeclareLaunchArgument("force_body_yaw_follow", default_value="",
                              description="Optional override [true|false]; empty reads node_params.yaml."),
        DeclareLaunchArgument("body_yaw_follow_clearance", default_value="",
                              description="Optional override [m]; empty reads node_params.yaml."),
        DeclareLaunchArgument("spin_enabled", default_value="",
                              description="Optional moving spin override [true|false]; empty reads node_params.yaml."),
        DeclareLaunchArgument("spin_rate", default_value="",
                              description="Optional moving spin rate override [rad/s]; empty reads chassis_<chassis_type>.yaml."),
        DeclareLaunchArgument("idle_spin_enabled", default_value="",
                              description="Optional static idle spin override [true|false]; empty reads node_params.yaml."),
        DeclareLaunchArgument("idle_spin_rate", default_value="",
                              description="Optional static idle spin rate override [rad/s]; empty reads chassis_<chassis_type>.yaml."),
        DeclareLaunchArgument("max_linear_speed", default_value="",
                              description="Optional body-frame max linear speed override [m/s]; empty reads chassis_<chassis_type>.yaml."),
        DeclareLaunchArgument("max_linear_accel", default_value="",
                              description="Optional body-frame max linear accel override [m/s^2]; empty reads chassis_<chassis_type>.yaml."),
        DeclareLaunchArgument("max_wheel_speed", default_value="",
                              description="Optional per-wheel max linear speed override [m/s]; empty reads chassis_<chassis_type>.yaml."),
        DeclareLaunchArgument("max_angular_z", default_value="",
                              description="Optional body-frame max yaw rate override [rad/s]; empty reads chassis_<chassis_type>.yaml."),
        DeclareLaunchArgument("max_angular_accel", default_value="",
                              description="Optional body-frame max yaw accel override [rad/s^2]; empty reads chassis_<chassis_type>.yaml."),
        DeclareLaunchArgument("log_level", default_value=d["log_level"]),
        OpaqueFunction(function=_resolve_yaml_driven_configs),
        GroupAction(
            condition=IfCondition(LaunchConfiguration("launch_physics")),
            actions=[sim_launch],
        ),
        GroupAction(
            condition=IfCondition(LaunchConfiguration("launch_navigation")),
            actions=[
                TimerAction(
                    period=LaunchConfiguration("map_start_delay_sec"),
                    actions=[static_map, OpaqueFunction(function=lio_chain)],
                ),
                TimerAction(
                    period=LaunchConfiguration("rog_map_start_delay_sec"),
                    actions=[rog_map],
                ),
                TimerAction(
                    period=LaunchConfiguration("nav_start_delay_sec"),
                    actions=[
                        terrain,
                        terrain_ext,
                        localization_fusion,
                        localization_fusion_lio,
                        relocalization,
                        OpaqueFunction(function=lio_relocalization),
                        nav_core_nodes,
                        cmd_vel_arbiter,
                    ],
                ),
                OpaqueFunction(function=robot_model),
                rviz,
            ],
        ),
    ])
