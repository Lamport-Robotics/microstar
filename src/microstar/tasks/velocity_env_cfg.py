"""Walking recipe from the 187251 training run on the microstar robot."""

from copy import deepcopy
from dataclasses import dataclass, fields, replace
from typing import Any

from mjlab.managers import EventTermCfg
from microstar.base.velocity_env_cfg import BipedRlCfg, make_biped_velocity_env_cfg
from microstar.base.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG
from microstar.actuator.fitted_bam import configure_calibration
from microstar.robot.constants import MICROSTAR_HOME_BASE_HEIGHT, MICROSTAR_WALK_ROBOT_CFG
from microstar.robot.resources import require_current_calibration
from .geometry import HEAD_BODY_NAMES
from .plane_mesh_contact import install_ground_contact_alignment
from microstar.base.mdp import randomize_bam_friction
from .velocity.commands import MotionSequenceCommandCfg
from .velocity.terms import configure_rewards


@dataclass
class VelocityPpoCfg(PpoWithSymmetryCfg):
    """Keep the symmetry dictionary compatible with native CLI help."""

    symmetry_cfg: dict[str, Any] | None = None


def make_velocity_config(*, play=False):
    cfg = deepcopy(make_biped_velocity_env_cfg(play=play))
    original = cfg.scene.entities["robot"]
    actuator, = deepcopy(original.articulation.actuators)
    parameters = require_current_calibration()
    actuator = replace(actuator, motor_name=None, model=None, json_path=str(parameters))
    robot = deepcopy(MICROSTAR_WALK_ROBOT_CFG)
    robot.articulation = replace(robot.articulation, actuators=(actuator,))
    cfg.scene.entities = {"robot": robot}
    configure_calibration(cfg, parameters, "official")
    cfg.events["reset_base"].params["pose_range"]["z"] = (
        MICROSTAR_HOME_BASE_HEIGHT - .005, MICROSTAR_HOME_BASE_HEIGHT + .005)
    cfg.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODY_NAMES
    cfg.events["foot_friction"].params["ranges"] = (.4, 1.5)
    cfg.events["randomize_joint_friction"].func = randomize_bam_friction
    cfg.events["ground_contact_alignment"] = EventTermCfg(
        func=install_ground_contact_alignment, mode="startup",
        params={"geom_names": ("robot/left_foot_collision", "robot/right_foot_collision")})
    for name, amplitude in (("base_ang_vel", .06), ("projected_gravity", .03), ("joint_pos", .01)):
        term = cfg.observations["actor"].terms[name]
        term.noise = replace(term.noise, n_min=-amplitude, n_max=amplitude)
    cfg.commands["twist"] = MotionSequenceCommandCfg(**vars(cfg.commands["twist"]))
    cfg.commands["head_pose"].zero_command_prob = .25
    configure_rewards(cfg, play=play)
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 1 if play else 4096
    cfg.seed = 42

    agent = deepcopy(BipedRlCfg)
    agent.algorithm = VelocityPpoCfg(**{
        field.name: getattr(agent.algorithm, field.name) for field in fields(agent.algorithm)})
    agent.seed = 42
    agent.algorithm.entropy_coef = .01
    agent.algorithm.symmetry_cfg = deepcopy(SYMMETRY_CFG)
    agent.resume = False
    agent.load_run = agent.load_checkpoint = ""
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.experiment_name = "microstar_velocity"
    agent.run_name = "velocity"
    return cfg, agent
