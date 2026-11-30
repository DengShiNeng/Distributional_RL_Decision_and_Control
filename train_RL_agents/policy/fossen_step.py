import torch

# Coefficients copied from marinenav_env.envs.utils.robot.Robot.
DT = 0.05
N_SUBSTEPS = 10
MASS = 400.0
WIDTH = 2.5
X_DOT_U = 20.0
MIN_THRUST = -500.0
MAX_THRUST = 1000.0
ACTION_TO_RATE = 1000.0

# M_RB + M_A with xDotU=20 and nDotR=-980. Other added-mass terms are zero.
INERTIA_DIAG = (380.0, 400.0, 1430.0)

# Guidance references. U_REF is below the steady thrust-drag speed, R_REF is
# below Robot.max_angular_speed. GOAL_SCALE matches the longest start distance.
U_REF = 2.0
R_REF = 0.4
GOAL_SCALE = 40.0
OBSTACLE_GATE = 15.0


def _substep(goal, velocity, thrust):
    """One 0.05 s body-frame step. Pose uses the incoming velocity; force uses thrust."""
    surge, sway, yaw_rate = velocity[:, 0], velocity[:, 1], velocity[:, 2]
    yaw_step = yaw_rate * DT
    cosine = torch.cos(yaw_step)
    sine = torch.sin(yaw_step)

    goal_x = goal[:, 0] - surge * DT
    goal_y = goal[:, 1] - sway * DT
    # R(yaw_step)^T, matching the world-frame pose update in Robot.update_state.
    goal_next = torch.stack(
        (cosine * goal_x + sine * goal_y, -sine * goal_x + cosine * goal_y),
        dim=-1,
    )

    surge_body = cosine * surge + sine * sway
    sway_body = -sine * surge + cosine * sway
    force_x = thrust[:, 0] + thrust[:, 1]
    moment = (thrust[:, 0] - thrust[:, 1]) * (WIDTH / 2.0)

    coriolis_x = -MASS * yaw_rate * sway_body
    coriolis_y = MASS * yaw_rate * surge_body
    added_y = -X_DOT_U * surge_body * yaw_rate
    added_n = X_DOT_U * surge_body * sway_body
    linear_x = 100.0 * surge_body
    linear_y = 100.0 * sway_body
    linear_n = 980.0 * yaw_rate
    quadratic_x = 150.0 * surge_body.abs() * surge_body
    quadratic_y = 150.0 * sway_body.abs() * sway_body
    quadratic_n = 950.0 * yaw_rate.abs() * yaw_rate

    force_b = torch.stack(
        (
            -coriolis_x - linear_x - quadratic_x + force_x,
            -coriolis_y - added_y - linear_y - quadratic_y,
            -added_n - linear_n - quadratic_n + moment,
        ),
        dim=-1,
    )
    inertia = goal.new_tensor(
        [
            [INERTIA_DIAG[0], 0.0, 0.0],
            [0.0, INERTIA_DIAG[1], 0.0],
            [0.0, 0.0, INERTIA_DIAG[2]],
        ]
    )
    acceleration = torch.linalg.solve(inertia, force_b.unsqueeze(-1)).squeeze(-1)
    velocity_next = torch.stack(
        (
            surge_body + acceleration[:, 0] * DT,
            sway_body + acceleration[:, 1] * DT,
            yaw_rate + acceleration[:, 2] * DT,
        ),
        dim=-1,
    )
    return goal_next, velocity_next


def fossen_action_step(self_state, action):
    """One environment action: thrust changes once, then integrates N_SUBSTEPS.

    self_state is [g_x, g_y, u, v, r, T_left, T_right]. action is the actor
    output in (-1, 1). Current velocity is zero and both rudder angles stay 0.
    """
    goal = self_state[:, 0:2]
    velocity = self_state[:, 2:5]
    thrust = torch.clamp(
        self_state[:, 5:7] + action * ACTION_TO_RATE * DT * N_SUBSTEPS,
        MIN_THRUST,
        MAX_THRUST,
    )
    for _ in range(N_SUBSTEPS):
        goal, velocity = _substep(goal, velocity, thrust)
    return goal, velocity


def lyapunov_value(goal, velocity):
    """Distance error plus surge/yaw tracking error, each term near order 1."""
    heading = torch.atan2(goal[:, 1], goal[:, 0])
    surge_ref = U_REF * torch.clamp(torch.cos(heading), min=0.0)
    yaw_ref = R_REF * torch.tanh(heading)
    position = (goal[:, 0] ** 2 + goal[:, 1] ** 2) / GOAL_SCALE ** 2
    surge_error = (velocity[:, 0] - surge_ref) / U_REF
    yaw_error = (velocity[:, 2] - yaw_ref) / R_REF
    return position + surge_error.square() + yaw_error.square()


def lyapunov_violation(self_state, action, decay, objects, object_mask):
    """Normalized one-action decrease violation. Zero when an object is inside the gate."""
    goal = self_state[:, 0:2]
    velocity = self_state[:, 2:5]
    goal_next, velocity_next = fossen_action_step(self_state, action)
    value = lyapunov_value(goal, velocity)
    value_next = lyapunov_value(goal_next, velocity_next)
    violation = torch.relu((value_next - (1.0 - decay) * value) / (value.detach() + 1.0))

    if objects is not None:
        distance = torch.linalg.vector_norm(objects[:, :, 0:2], dim=-1)
        nearby = (distance < OBSTACLE_GATE) & (object_mask > 0.5)
        violation = violation * (~nearby.any(dim=-1)).float()
    return violation
