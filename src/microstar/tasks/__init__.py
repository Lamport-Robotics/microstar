"""Register the Microstar training tasks."""

from mjlab.tasks.registry import register_mjlab_task
import sys

from ..runner import MicrostarOnPolicyRunner
from ..kick_runner import LeftKickRunner, RightKickRunner
from ..velocity_runner import VelocityRunner
from ..velstand_runner import VelStandRunner
from .ball_kick_env_cfg import build_config as build_kick_config
from .standup_env_cfg import make_stand_config
from .sitstand_env_cfg import make_sitstand_config
from .action_exploration import SitStandRunner
from .velstand_env_cfg import make_velstand_config
from .velocity_env_cfg import make_velocity_config


_stand_env, _stand_agent = make_stand_config()
_stand_play_env, _ = make_stand_config(play=True)
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-Microstar",
    env_cfg=_stand_env,
    play_env_cfg=_stand_play_env,
    rl_cfg=_stand_agent,
    runner_cls=MicrostarOnPolicyRunner,
)

_velocity_env, _velocity_agent = make_velocity_config()
_velocity_play_env, _ = make_velocity_config(play=True)
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-Microstar",
    env_cfg=_velocity_env,
    play_env_cfg=_velocity_play_env,
    rl_cfg=_velocity_agent,
    runner_cls=VelocityRunner,
)

_sitstand_env, _sitstand_agent = make_sitstand_config()
_sitstand_play_env, _ = make_sitstand_config(play=True)
register_mjlab_task(
    task_id="Mjlab-SitStand-Flat-Microstar",
    env_cfg=_sitstand_env,
    play_env_cfg=_sitstand_play_env,
    rl_cfg=_sitstand_agent,
    runner_cls=SitStandRunner,
)

_velstand_env, _velstand_agent = make_velstand_config()
_velstand_play_env, _ = make_velstand_config(play=True)
register_mjlab_task(
    task_id="Mjlab-VelStand-Rough-Microstar",
    env_cfg=_velstand_env,
    play_env_cfg=_velstand_play_env,
    rl_cfg=_velstand_agent,
    runner_cls=VelStandRunner,
)

# No ground pick task: our head has no beak.

for _foot, _runner in (("left", LeftKickRunner), ("right", RightKickRunner)):
    _kick_env, _kick_agent = build_kick_config(_foot)
    _kick_play_env, _ = build_kick_config(_foot, num_envs=1, play=True)
    register_mjlab_task(
        task_id=f"Mjlab-BallKick-{_foot.capitalize()}-Flat-Microstar",
        env_cfg=_kick_env,
        play_env_cfg=_kick_play_env,
        rl_cfg=_kick_agent,
        runner_cls=_runner,
    )

if (any(arg.startswith('Mjlab-') and arg.endswith('-Microstar') for arg in sys.argv[1:])
        and any(arg.split('=', 1)[0] == '--init-checkpoint' for arg in sys.argv[1:])):
    # With ``python -m``, mjlab discovers plugins before argv[0] names train.py.
    # Reuse the upstream checkpoint hook for this native entry point.
    from microstar.checkpoints import consume_init_flag, install_init_checkpoint_patch

    sys.argv[1:] = consume_init_flag(sys.argv[1:])
    install_init_checkpoint_patch()

if 'Mjlab-BallKick-Left-Flat-Microstar' in sys.argv[1:]:
    # mjlab's native CLI constructs its environment class before the runner.
    # Select the cold-entry implementation only in this task's process.
    import mjlab.envs
    from .kick_left_entry import ColdEntryEnv

    mjlab.envs.ManagerBasedRlEnv = ColdEntryEnv
