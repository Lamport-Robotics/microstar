"""Stand-ins for the robot in the base task settings.

The base settings are written without a robot of their own. Every task in
microstar.tasks swaps in the robot from microstar.robot.constants before the
scene is built. What lives here is what those settings still need by name: a
home pose, the collision rule, the actuator defaults and the ball.
"""

from pathlib import Path

import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from microstar.base.actuator import (
    BacklashEncoderBamActuatorCfg,
    FrictionDRBamActuatorCfg,
)

# 70 mm, 15 g ball for the kick tasks.
BALL_XML: Path = Path(__file__).resolve().parents[1] / "robot/ball.xml"

SERVO_GEOM_SUFFIX = "_servo_collision"


def _no_robot() -> mujoco.MjSpec:
    raise RuntimeError(
        "The base task settings have no robot of their own. "
        "Use a task from microstar.tasks, which puts the robot in."
    )


def get_ball_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(BALL_XML))


HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={
        r".*hip_yaw.*": 0.0,
        r".*left_hip_roll.*": -0.0873,
        r".*right_hip_roll.*": 0.0873,
        r".*left_hip_pitch.*": -0.4579,
        r".*right_hip_pitch.*": 0.4579,
        r".*left_knee.*": -0.0049,
        r".*right_knee.*": 0.0049,
        r".*left_ankle.*": 0.4530,
        r".*right_ankle.*": -0.4530,
        r".*neck_pitch.*": 0.3491,
        r".*head_pitch.*": 0.3491,
        r".*head_yaw.*": 0.0,
        r".*head_roll.*": 0.0,
    },
    joint_vel={".*": 0.0},
)

FULL_COLLISION = CollisionCfg(
    geom_names_expr=[".*_collision"],
    condim={r"^(left|right)_foot_collision$": 3, ".*_collision": 1},
    priority={r"^(left|right)_foot_collision$": 1},
    friction={r"^(left|right)_foot_collision$": (1.0,)},
)

# Actuator defaults: full voltage control with load-dependent friction.
#   vin_range            battery voltage, drawn once per robot
#   vin_drop_gain_range  voltage sag under load, V_drop = gain * sum(|tau|)
#   vin_min              floor on the voltage after sag
# The Microstar robot copies these and then sets its own motor calibration.
_BAM_ACTUATOR_KWARGS = dict(
    motor_name="xl330",
    model="m6",
    target_names_expr=(r"^(?!passive_).*",),
    kp_fw=200.0,
    vin_range=(6.5, 8.2),
    vin_drop_gain_range=(0.0, 0.2),
    vin_min=6.0,
    delay_min_lag=3,
    delay_max_lag=6,
)
actuators = FrictionDRBamActuatorCfg(**_BAM_ACTUATOR_KWARGS)

# The same actuator, with the position loop reading the encoder through the
# passive_<joint>_backlash hinges.
backlash_actuators = BacklashEncoderBamActuatorCfg(**_BAM_ACTUATOR_KWARGS)

# Home pose for a model with backlash hinges. The first matching pattern wins,
# so the backlash rule comes first and keeps those hinges at zero.
BACKLASH_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={r".*_backlash$": 0.0, **HOME_FRAME.joint_pos},
    joint_vel={".*": 0.0},
)


def _stand_in(actuator, init_state=HOME_FRAME) -> EntityCfg:
    return EntityCfg(
        spec_fn=_no_robot,
        init_state=init_state,
        collisions=(FULL_COLLISION,),
        articulation=EntityArticulationInfoCfg(
            actuators=(actuator,),
            soft_joint_pos_limit_factor=0.9,
        ),
    )


BIPED_WALK_ROBOT_CFG = _stand_in(actuators)
BIPED_STANDUP_ROBOT_CFG = _stand_in(actuators)
BIPED_ALLCOLLISIONS_ROBOT_CFG = _stand_in(actuators)
BIPED_BACKLASH_ROBOT_CFG = _stand_in(backlash_actuators, BACKLASH_HOME_FRAME)

# The ball is placed at each reset. This position only holds before the first one.
BIPED_BALL_CFG = EntityCfg(
    spec_fn=get_ball_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0.3, 0.0, 0.035)),
)
