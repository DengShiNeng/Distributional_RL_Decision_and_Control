import numpy as np

from marinenav_env.envs.marinenav_env import MarineNavEnv3

# Constant speed of ships that do not steer. One action lasts dt * N = 0.5 s.
TRAFFIC_SPEED = 1.5


class EgoTrafficEnv(MarineNavEnv3):
    """One learning ship and one or more ships that shuttle on a straight line.

    Schedule field num_robots is the total number of ships. Robot 0 is the
    learner. The rest move between their own start and goal at constant speed
    and never react to the learner. The learner list seen by the trainer
    contains only robot 0, so success, collision and the replay buffer stay
    with that ship. The original MarineNavEnv3 behaviour is unchanged.
    """

    def __init__(self, seed=0, schedule=None, is_eval_env=False):
        super().__init__(seed=seed, schedule=schedule, is_eval_env=is_eval_env)
        self.traffic_ships = []

    def reset(self):
        super().reset()
        self._separate_traffic()
        return self.get_observations()

    def reset_with_eval_config(self, eval_config):
        super().reset_with_eval_config(eval_config)
        self._separate_traffic()
        return self.get_observations()

    def step(self, actions, is_continuous_action=True):
        self._move_traffic()
        return super().step(actions, is_continuous_action)

    def get_observations(self):
        observations = []
        collisions = []
        reach_goals = []
        visible = self.robots + self.traffic_ships
        for rob in self.robots:
            observation, collision, reach_goal = rob.perception_output(
                self.obstacles, visible, self.observation_in_robot_frame
            )
            if self.is_eval_env:
                self_obs, objects_obs = observation
                rob.observation_history.append([self_obs, objects_obs])
            observations.append(observation)
            collisions.append(collision)
            reach_goals.append(reach_goal)
        return observations, collisions, reach_goals

    def episode_data(self):
        learners = self.robots
        saved_num = self.num_robots
        self.robots = learners + self.traffic_ships
        self.num_robots = len(self.robots)
        try:
            return super().episode_data()
        finally:
            self.robots = learners
            self.num_robots = saved_num

    def _separate_traffic(self):
        if len(self.robots) < 2:
            raise RuntimeError(
                "EgoTrafficEnv needs num_robots >= 2 (1 learner + at least 1 traffic ship)"
            )
        self.traffic_ships = self.robots[1:]
        self.robots = self.robots[:1]
        for rob in self.traffic_ships:
            rob.traffic_forward = True
            self._set_traffic_course(rob, rob.goal)

    def _set_traffic_course(self, rob, target):
        pos = np.array([rob.x, rob.y], dtype=float)
        delta = np.array(target, dtype=float) - pos
        dist = np.linalg.norm(delta)
        if dist < 1e-6:
            delta = np.array([1.0, 0.0])
            dist = 1.0
        direction = delta / dist
        rob.traffic_direction = direction
        rob.theta = float(np.arctan2(direction[1], direction[0]))
        rob.velocity_r = np.array(
            [TRAFFIC_SPEED * direction[0], TRAFFIC_SPEED * direction[1], 0.0]
        )
        rob.update_velocity(self.get_velocity(rob.x, rob.y))

    def _move_traffic(self):
        for rob in self.traffic_ships:
            remaining = rob.dt * rob.N * TRAFFIC_SPEED
            pos = np.array([rob.x, rob.y], dtype=float)
            while remaining > 1e-8:
                target = np.array(rob.goal if rob.traffic_forward else rob.start, dtype=float)
                delta = target - pos
                dist = np.linalg.norm(delta)
                if dist > remaining:
                    rob.traffic_direction = delta / dist
                    pos = pos + rob.traffic_direction * remaining
                    remaining = 0.0
                else:
                    pos = target
                    remaining -= dist
                    rob.traffic_forward = not rob.traffic_forward
                    nxt = rob.goal if rob.traffic_forward else rob.start
                    turn = np.array(nxt, dtype=float) - pos
                    turn_norm = np.linalg.norm(turn)
                    if turn_norm > 1e-6:
                        rob.traffic_direction = turn / turn_norm
            rob.x = float(pos[0])
            rob.y = float(pos[1])
            direction = rob.traffic_direction
            rob.theta = float(np.arctan2(direction[1], direction[0]))
            rob.velocity_r = np.array(
                [TRAFFIC_SPEED * direction[0], TRAFFIC_SPEED * direction[1], 0.0]
            )
            rob.update_velocity(self.get_velocity(rob.x, rob.y))
