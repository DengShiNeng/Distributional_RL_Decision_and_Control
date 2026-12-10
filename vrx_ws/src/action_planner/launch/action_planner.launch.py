from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def launch(context):
    # Declare the argument to receive robot names
    robot_names_arg = DeclareLaunchArgument('robot_names', default_value='wamv1')
    
    method = LaunchConfiguration('method').perform(context)
    robot_names = LaunchConfiguration('robot_names').perform(context).split()
    model_path = LaunchConfiguration('model_path').perform(context)
    agent_type = LaunchConfiguration('agent_type').perform(context)
    traffic_names = set(LaunchConfiguration('traffic_names').perform(context).split())
    traffic_thrust = LaunchConfiguration('traffic_thrust').perform(context) or '250'
    mpc_sim_step = LaunchConfiguration('mpc_sim_step').perform(context) or '0.2'
    mpc_horizon_steps = LaunchConfiguration('mpc_horizon_steps').perform(context) or '25'
    print(robot_names)

    # Use the received robot names in your nodes
    nodes = []
    for i,robot_name in enumerate(robot_names):
        if robot_name in traffic_names:
            arguments = ['CONST', robot_name, traffic_thrust]
        else:
            arguments = [method, robot_name, model_path, agent_type]
            if method == "MPC":
                arguments.extend([mpc_sim_step, mpc_horizon_steps])
        node = Node(
            package='action_planner',
            executable='action_planner_node',
            name='action_planner_node_' + robot_name,
            namespace=robot_name,
            arguments=arguments
        )
        nodes.append(node)

    return nodes

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('traffic_names', default_value='',
                              description='Space-separated ships that hold a constant thrust'),
        DeclareLaunchArgument('traffic_thrust', default_value='250',
                              description='Thrust in newtons on each thruster of a constant-speed ship'),
        DeclareLaunchArgument('mpc_sim_step', default_value='0.2',
                              description='MPC rollout step in seconds'),
        DeclareLaunchArgument('mpc_horizon_steps', default_value='25',
                              description='Number of MPC rollout steps'),
        OpaqueFunction(function=launch)
    ])