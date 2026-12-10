from launch import LaunchDescription
from launch.actions import ExecuteProcess
from ament_index_python.packages import get_package_share_directory
from launch_ros.actions import Node
import os
import os.path
import sys


def _rviz_env():
    """Keep RViz off the overlay URDF plugin that needs a missing libsdformat12."""
    def drop(value):
        return ':'.join(
            path for path in value.split(':')
            if path and 'ros_overlay' not in path and 'libtorch' not in path
        )
    env = {}
    for key in ('AMENT_PREFIX_PATH', 'CMAKE_PREFIX_PATH', 'LD_LIBRARY_PATH'):
        if key in os.environ:
            env[key] = drop(os.environ[key])
    return env


def generate_launch_description():
    share = get_package_share_directory('vrx_gazebo')
    rvz = Node(
            package='rviz2',
            namespace='',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', os.path.join(share, 'config', 'rviz_vrx_multi.rviz')],
            parameters=[{'use_sim_time': True}],
            additional_env=_rviz_env(),
        )
    link_tf = ExecuteProcess(
            cmd=[sys.executable, os.path.join(share, 'launch', 'link_ship_tf.py')],
            output='screen',
        )
    return LaunchDescription([link_tf, rvz])