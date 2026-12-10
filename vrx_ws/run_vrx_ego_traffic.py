import copy
import json
import os
from datetime import datetime

import launch
import rclpy
from launch.actions import RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.actions import EmitEvent
from launch.events import Shutdown

from run_vrx_experiments import ExperimentManager, add_buoy_to_sdf, read_exp_setup

# Newtons on each thruster. With the training-model drag, about 250 N per side
# balances near 1.5 m/s. Both sides use the same value, so the ship holds its
# initial heading and does not steer.
TRAFFIC_THRUST = "120"
SCENARIO = "channel"

SCENES = {
    "gate": {
        "thrust": "250",
        "start": [[6.0, 27.5], [34.0, 26.0], [46.0, 29.0]],
        "goal": [[52.0, 27.5], [4.0, 26.0], [8.0, 29.0]],
        "init_theta": [0.0, 3.1416, 3.1416],
    },
    "gate_diag": {
        "thrust": "250",
        "start": [[10.0, 14.0], [33.4, 29.4], [41.3, 38.9]],
        "goal": [[48.0, 42.0], [4.4, 8.0], [12.3, 17.6]],
        "init_theta": [0.635, -2.5066, -2.5066],
    },
    "head_on": {
        "thrust": "250",
        "start": [[6.0, 27.5], [50.0, 28.5]],
        "goal": [[50.0, 27.5], [6.0, 28.5]],
        "init_theta": [0.0, 3.1416],
    },
    # Center ship forces a 6 m offset. Buoys sit on that offset, so the
    # first dodge is not enough. Outer ships are on opposite sides, 15 m
    # before the goal.
    "channel": {
        "thrust": "250",
        "start": [[4.0, 28.0], [18.0, 28.0], [30.0, 8.0], [37.0, 48.0]],
        "goal": [[52.0, 28.0], [4.0, 28.0], [6.0, 8.0], [8.0, 48.0]],
        "init_theta": [0.0, 3.1416, 3.1416, 3.1416],
        "obstacles": [[28.0, 22.0], [28.0, 34.0]],
    },
    # South ship first, north ship 15 m later. The second is timed for an ego
    # that slowed down while passing the first, so it is still on the line.
    "cross": {
        "thrust": "250",
        "start": [[4.0, 28.0], [12.0, 20.0], [27.0, 50.0]],
        "goal": [[52.0, 28.0], [12.0, 46.0], [27.0, 6.0]],
        "init_theta": [0.0, 1.5708, -1.5708],
        "obstacles": [[34.0, 23.0], [42.0, 28.0]],
    },
    # Two oncoming ships, one south of the line and one north, 16 m apart.
    # Buoys share an x and are split in y, after both ships.
    "converge": {
        "thrust": "250",
        "start": [[6.0, 28.0], [24.0, 24.5], [40.0, 33.0]],
        "goal": [[52.0, 28.0], [6.0, 24.5], [8.0, 33.0]],
        "init_theta": [0.0, 3.1416, 3.1416],
        "obstacles": [],
        # "obstacles": [[46.0, 20.0], [46.0, 40.0]],
    },
}
def make_scene(scene):
    obstacles = scene.get("obstacles", [])
    return {
        "env": {"obstacles": {"positions": obstacles, "r": [1.0] * len(obstacles)}},
        "robots": {
            "start": scene["start"],
            "goal": scene["goal"],
            "init_theta": scene["init_theta"],
        },
    }


def keep_ego_and_traffic(episode, traffic_count):
    ep = copy.deepcopy(episode)
    total = len(ep["robots"]["start"])
    keep = min(total, 1 + traffic_count)
    if keep < 2:
        raise RuntimeError("The experiment config needs at least 2 robots")
    robots = ep["robots"]
    for key, value in list(robots.items()):
        if isinstance(value, list) and len(value) == total:
            robots[key] = value[:keep]
        elif isinstance(value, dict):
            for sub_key, sub_value in list(value.items()):
                if isinstance(sub_value, list) and len(sub_value) == total:
                    value[sub_key] = sub_value[:keep]
    ep["env"]["num_robots"] = keep
    return ep


class EgoTrafficExperiment(ExperimentManager):
    """wamv1 uses the trained policy. Later ships hold a constant thrust."""

    def __init__(self, num_robots, successes_data, travel_times_data, traffic_thrust, save_traj=True):
        super().__init__(num_robots, successes_data, travel_times_data, save_traj)
        self.traffic_thrust = traffic_thrust

    def launch_simulation(self, init_poses, goals, buoy_poses, method, agent_type, model_path, world_name, mpc_sim_step, mpc_horizon_steps):
        traffic_names = " ".join(f"wamv{i}" for i in range(2, self.num_robots + 1))
        cmd = ['ros2', 'launch', 'vrx_gz', 'competition.launch.py',
               "init_poses:="+init_poses, "goals:="+goals, "method:="+method,
               "agent_type:="+agent_type, "model_path:="+model_path,
               "world:="+world_name, "headless:=False",
               "traffic_names:="+traffic_names, "traffic_thrust:="+self.traffic_thrust,
               "mpc_sim_step:="+str(mpc_sim_step),
               "mpc_horizon_steps:="+str(mpc_horizon_steps)]
        if len(buoy_poses) > 0:
            cmd.insert(5, "buoy_poses:="+buoy_poses)

        ld = launch.LaunchDescription()
        competition_launch_file = launch.actions.ExecuteProcess(cmd=cmd, output='screen')
        ld.add_action(competition_launch_file)
        ld.add_action(RegisterEventHandler(
            OnProcessExit(
                target_action=competition_launch_file,
                on_exit=[EmitEvent(event=Shutdown(reason='VRX Sim Ended'))]
            )
        ))

        import threading
        self.unpause_signal_thread = threading.Thread(target=self.start_unpause_signal_thread)
        self.unpause_signal_thread.start()
        self.robot_info_thread = threading.Thread(target=self.start_robot_info_subscribers)
        self.robot_info_thread.start()
        self.experiment_monitoring_thread = threading.Thread(target=self.experiment_monitoring)
        self.experiment_monitoring_thread.start()

        ls = launch.LaunchService()
        ls.include_launch_description(ld)
        self.ls = ls.run()
        self.unpause_signal_thread.join()
        self.robot_info_thread.join()
        self.experiment_monitoring_thread.join()

    def check_all_reach_goals_or_over_time(self):
        info = self.robot_info.get("wamv1", {})
        if "travel_time" not in info:
            return False
        if info["travel_time"] > 90:
            self.exp_success = False
            return True
        if info.get("reach_goal"):
            self.exp_success = True
            return True
        return False


if __name__ == "__main__":
    method = "RL"   # RL   MPC
    # MPC rollout step in seconds, and how many steps to predict.
    # 0.2 s times 25 steps is a 5 s horizon.
    MPC_SIM_STEP = 0.2
    MPC_HORIZON_STEPS = 25
    agent_type = "AC-IQN"
    model_path = "/home/cheng/dsn/Distributional_RL_Decision_and_Control/pretrained_models/traced_AC_IQN_lyapunov_model.pt"

    sdf_file_dir = "install/share/vrx_gz/worlds"
    input_sdf_file = f"{sdf_file_dir}/sydney_regatta_original.sdf"
    output_world = "sydney_regatta"
    output_sdf_file = f"{sdf_file_dir}/{output_world}.sdf"

    scene = SCENES[SCENARIO]
    TRAFFIC_THRUST = scene["thrust"]
    episode_setup = make_scene(scene)

    init_poses, goals, buoy_poses = read_exp_setup(episode_setup)
    add_buoy_to_sdf(input_sdf_file, output_sdf_file, buoy_poses)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    result_file_dir = os.path.join(
        "/home/cheng/dsn/Distributional_RL_Decision_and_Control/vrx_experiment_results",
        "AC-IQN-ego-traffic",
        timestamp,
    )
    os.makedirs(result_file_dir)

    print(f"\nEgo ship wamv1 uses {method}, MPC step {MPC_SIM_STEP} s, {MPC_HORIZON_STEPS} steps")
    print(f"Traffic ships: {len(scene['start']) - 1}, thrust {TRAFFIC_THRUST} N each side\n")

    rclpy.init()
    exp_manager = EgoTrafficExperiment(
        len(episode_setup["robots"]["start"]),
        [[]],
        [[]],
        TRAFFIC_THRUST,
        save_traj=True,
    )
    exp_manager.launch_simulation(
        init_poses, goals, buoy_poses, method, agent_type, model_path, output_world,
        MPC_SIM_STEP, MPC_HORIZON_STEPS,
    )

    timestamps = {}
    poses = {}
    velocities = {}
    for name in exp_manager.timestamp_data.keys():
        timestamps[name] = [round(t.stamp.sec + t.stamp.nanosec * 1e-9, 2) for t in exp_manager.timestamp_data[name]]
        poses[name] = [[p.position.x, p.position.y, p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
                       for p in exp_manager.pose_data[name]]
        velocities[name] = [[v.linear.x, v.linear.y] for v in exp_manager.velocity_data[name]]

    with open(os.path.join(result_file_dir, "vrx_exp_traj.json"), "w") as file:
        json.dump(dict(timestamps=timestamps, poses=poses, velocities=velocities), file)
    with open(os.path.join(result_file_dir, "vrx_exp_config.json"), "w") as file:
        json.dump(episode_setup, file)
    print(f"wamv1 success: {exp_manager.exp_success}")
