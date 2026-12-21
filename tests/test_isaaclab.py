"""The Isaac Lab adapters, run against a stand-in for Isaac Sim.

The stand-in records the order in which the adapter touches things, because
with Isaac Sim the order *is* the contract: the application must start before
any simulator module is imported.  What these tests cannot show is that the
real simulators behave like the stand-in; see ``docs/simulation.md`` for the
verification status of each adapter.
"""

import argparse
import sys
import types

import numpy as np
import pytest

import surgkit
from surgkit.errors import SurgKitError
from surgkit.simulators import isaaclab, sonogym


class FakeTensor:
    """The part of torch.Tensor the adapters use."""

    def __init__(self, array):
        self.array = np.asarray(array)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array

    def unsqueeze(self, dim):
        return FakeTensor(np.expand_dims(self.array, dim))


def T(*values, shape=None, dtype=np.float32):
    array = np.asarray(values, dtype=dtype)
    return FakeTensor(array.reshape(shape) if shape else array)


class Space:
    def __init__(self, shape, low=-np.inf, high=np.inf):
        self.shape = shape
        self.low = np.full(shape, low)
        self.high = np.full(shape, high)


class TerminationManager:
    def __init__(self):
        self.terms = {}

    def get_term(self, name):
        if name not in self.terms:
            raise ValueError("no term " + name)
        return T(self.terms[name], dtype=bool)


class FakeIsaacEnv:
    """A one-instance, manager-based Isaac Lab environment."""

    def __init__(self, observation, action_dim=7, num_envs=1):
        self.unwrapped = self
        self.num_envs = num_envs
        self.device = "cuda:0"
        self.max_episode_length = 100
        self.step_dt = 0.02
        self.single_action_space = Space((action_dim,))
        self.action_space = Space((num_envs, action_dim))
        self.termination_manager = TerminationManager()
        self.observation = observation
        self.actions = []
        self.reset_args = []
        self.closed = False
        self.t = 0

    def reset(self, seed=None, options=None):
        self.reset_args.append(seed)
        self.t = 0
        return self.observation(self), {"log": object()}

    def step(self, action):
        assert isinstance(action, FakeTensor) and action.array.shape == (1, self.single_action_space.shape[0])
        assert action.array.dtype == np.float32
        self.actions.append(action.array[0].copy())
        self.t += 1
        done = self.t >= 3
        return self.observation(self), T(0.25 * self.t), T(done, dtype=bool), T(False, dtype=bool), {"log": {}}

    def close(self):
        self.closed = True


@pytest.fixture
def isaac(monkeypatch):
    """Install stand-ins for torch, gymnasium and an Isaac Lab namespace; returns a handle."""
    handle = types.SimpleNamespace(events=[], envs=[], cfgs=[], made=[], observation=None, action_dim=7)

    torch = types.ModuleType("torch")
    torch.float32 = np.float32
    torch.as_tensor = lambda data, dtype=None, device=None: FakeTensor(np.asarray(data, dtype=dtype))
    monkeypatch.setitem(sys.modules, "torch", torch)

    gym = types.ModuleType("gymnasium")

    def make(task, cfg=None, **kwargs):
        handle.events.append("gym.make")
        handle.made.append((task, cfg, kwargs))
        env = FakeIsaacEnv(handle.observation, handle.action_dim)
        handle.envs.append(env)
        return env

    gym.make = make
    monkeypatch.setitem(sys.modules, "gymnasium", gym)

    def install(namespace):
        class AppLauncher:
            def __init__(self, launcher_args=None):
                handle.events.append("launch")
                handle.launcher_args = launcher_args
                self.app = "the-app"

        app = types.ModuleType(namespace + ".app")
        app.AppLauncher = AppLauncher
        managers = types.ModuleType(namespace + ".managers")
        managers.TerminationTermCfg = lambda func, params=None: ("term", func, params)
        tasks = types.ModuleType(namespace + "_tasks")
        utils = types.ModuleType(namespace + "_tasks.utils")

        def parse_env_cfg(task, device=None, num_envs=None, use_fabric=None):
            handle.events.append("parse_env_cfg")
            cfg = types.SimpleNamespace(
                task=task, device=device, num_envs=num_envs, use_fabric=use_fabric,
                observations=types.SimpleNamespace(policy=types.SimpleNamespace(concatenate_terms=True)),
                terminations=types.SimpleNamespace(),
            )
            handle.cfgs.append(cfg)
            return cfg

        utils.parse_env_cfg = parse_env_cfg
        parts = namespace.split(".")
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            if name not in sys.modules:
                monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        for module in (app, managers, tasks, utils):
            monkeypatch.setitem(sys.modules, module.__name__, module)

    handle.install = install
    monkeypatch.setattr(isaaclab, "_APP", None)
    monkeypatch.setattr(isaaclab, "_ENV_OPEN", False)
    return handle


def module(monkeypatch, name, on_import=None, **attributes):
    """Register a stand-in module; ``on_import`` runs when it is first looked up."""
    mod = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(mod, key, value)
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


# -- shared helpers ------------------------------------------------------------


def test_split_observation_handles_groups_images_and_missing_cameras():
    obs = {
        "policy": {
            "joint_pos": T(*range(8), shape=(1, 8)),
            "wrist": FakeTensor(np.full((1, 224, 224, 3), 200, np.uint8)),
            "depth": FakeTensor(np.full((1, 64, 64, 1), 0.5, np.float32)),
            "room": None,  # a camera that is switched off
        }
    }
    images, state = isaaclab.split_observation(obs)
    assert set(images) == {"wrist", "depth"} and set(state) == {"joint_pos"}
    assert images["wrist"].shape == (224, 224, 3) and images["wrist"].max() == 200
    assert images["depth"].shape == (64, 64, 3) and images["depth"].max() == 128  # float [0,1] scaled
    assert state["joint_pos"].shape == (8,) and state["joint_pos"].dtype == np.float32

    images, state = isaaclab.split_observation({"policy": T(*range(5), shape=(1, 5))})
    assert images == {} and list(state) == ["policy"] and state["policy"].shape == (5,)

    _, state = isaaclab.split_observation({"policy": {"q": T(1, 2, shape=(1, 2))}, "critic": {"q": T(3, shape=(1, 1))}})
    assert set(state) == {"policy.q", "critic.q"}  # several groups keep their names

    float_255 = isaaclab.image_from_array(np.full((32, 32, 3), 180.0, np.float32))
    assert float_255.dtype == np.uint8 and float_255.max() == 180  # not mistaken for [0, 1]
    assert not isaaclab.looks_like_image(np.zeros((7, 3)))
    assert not isaaclab.looks_like_image(np.zeros((4, 4, 3)))  # too small to be a camera


def test_isaac_env_presents_one_instance(isaac):
    observation = lambda env: {"policy": {"joint_pos": T(*[env.t] * 8, shape=(1, 8)), "cam": FakeTensor(np.full((1, 32, 32, 3), env.t, np.uint8))}}
    raw = FakeIsaacEnv(observation)
    raw.termination_manager.terms["success"] = False
    env = isaaclab.IsaacLabEnv(
        raw, env_id="x/Task", simulator="x", task="Task", control="delta_ee_pose(6)+binary_gripper",
        instruction="lift", success=isaaclab.termination_flag("success"),
        metrics=lambda u: {"err_mm": 2.5 * u.t},
    )
    assert env.spec.action.dim == 7 and not env.spec.action.bounded
    assert env.spec.max_episode_steps == 100 and env.spec.control_hz == pytest.approx(50.0)
    obs, info = env.reset(seed=4)
    assert raw.reset_args == [4] and info == {}  # Isaac's extras are not forwarded
    surgkit.check_obs(obs, env.spec)
    assert set(env.spec.images) == {"cam"} and env.spec.state["joint_pos"].shape == (8,)
    assert obs["instruction"] == "lift"
    obs, reward, terminated, truncated, info = env.step(np.arange(7))
    assert np.array_equal(raw.actions[0], np.arange(7, dtype=np.float32))
    assert (reward, terminated, truncated) == (0.25, False, False)
    assert type(reward) is float and type(terminated) is bool
    assert info == {"success": False, "metrics": {"err_mm": 2.5}}
    raw.termination_manager.terms["success"] = True
    env.step(np.zeros(7))
    *_, terminated, truncated, info = env.step(np.zeros(7))
    assert terminated and info["success"] is True
    assert env.render().shape == (32, 32, 3)
    with pytest.raises(ValueError, match="shape"):
        env.step(np.zeros(6))
    env.close()
    assert raw.closed


def test_isaac_env_runs_under_the_evaluator(isaac):
    raw = FakeIsaacEnv(lambda env: {"policy": T(*[env.t] * 4, shape=(1, 4))}, action_dim=3)
    raw.termination_manager.terms["done"] = True
    env = isaaclab.IsaacLabEnv(raw, env_id="x/T", simulator="x", task="T", control="joint", success=isaaclab.termination_flag("done"))
    report = surgkit.evaluate(env, surgkit.load("random", seed=0), episodes=2)
    assert [e.length for e in report.episodes] == [3, 3] and report.summary()["success_rate"] == 1.0
    assert len(raw.actions) == 6 and all(a.shape == (3,) for a in raw.actions)


def test_missing_success_term_means_unknown_not_failure(isaac):
    raw = FakeIsaacEnv(lambda env: {"policy": T(0, shape=(1, 1))})
    env = isaaclab.IsaacLabEnv(raw, env_id="x/T", simulator="x", task="T", control="c", success=isaaclab.termination_flag("absent"))
    env.reset()
    assert "success" not in env.step(np.zeros(7))[4]


def test_vectorised_environments_are_refused(isaac):
    raw = FakeIsaacEnv(lambda env: {}, num_envs=16)
    with pytest.raises(SurgKitError, match="num_envs=16"):
        isaaclab.IsaacLabEnv(raw, env_id="x/T", simulator="x", task="T", control="c")


def test_one_isaac_environment_per_process(isaac):
    isaaclab.claim_single_env()
    with pytest.raises(SurgKitError, match="one at a time"):
        isaaclab.claim_single_env()


def test_parse_env_cfg_falls_back_to_the_isaac_lab_1_0_signature(isaac, monkeypatch):
    isaac.install("isaaclab")
    calls = []

    def old(task, use_gpu=None, num_envs=None, use_fabric=None):
        calls.append((task, use_gpu, num_envs, use_fabric))
        return "cfg"

    monkeypatch.setattr(sys.modules["isaaclab_tasks.utils"], "parse_env_cfg", old)
    assert isaaclab.parse_env_cfg("isaaclab", "Task", "cuda:0", True) == "cfg"
    assert calls == [("Task", True, 1, True)]


# -- ORBIT-Surgical ------------------------------------------------------------


def test_orbit_surgical_boot_order_and_lift_success_term(isaac, monkeypatch):
    isaac.install("omni.isaac.lab")
    isaac.observation = lambda env: {"policy": {"joint_pos": T(*range(8), shape=(1, 8)), "object_position": T(1, 2, 3, shape=(1, 3))}}
    reached = lambda env, threshold=0.02: None
    module(monkeypatch, "orbit.surgical.tasks")
    module(monkeypatch, "orbit.surgical.tasks.surgical.lift.mdp", object_reached_goal=reached)

    env = surgkit.make("orbit-surgical/Isaac-Lift-Needle-PSM-IK-Rel-v0", success_threshold=0.01)
    assert isaac.events == ["launch", "parse_env_cfg", "gym.make"]
    assert isaac.launcher_args == {"headless": True, "enable_cameras": False, "device": "cuda:0"}
    cfg = isaac.cfgs[0]
    assert (cfg.task, cfg.num_envs, cfg.device) == ("Isaac-Lift-Needle-PSM-IK-Rel-v0", 1, "cuda:0")
    assert cfg.observations.policy.concatenate_terms is False  # named terms, not one vector
    assert cfg.terminations.object_reached_goal == ("term", reached, {"threshold": 0.01})
    assert isaac.made[0][1] is cfg
    assert env.spec.id == "orbit-surgical/Isaac-Lift-Needle-PSM-IK-Rel-v0"
    assert env.spec.action.control == "delta_ee_pose(6)+binary_gripper"
    assert env.spec.robot == "dVRK PSM" and "needle" in env.spec.instruction
    isaac.envs[0].termination_manager.terms["object_reached_goal"] = True
    obs, _ = env.reset(seed=1)
    assert set(obs["state"]) == {"joint_pos", "object_position"}
    assert env.step(np.zeros(7))[4] == {"success": True}
    env.close()


def test_orbit_surgical_reach_has_no_success_and_ecm_enables_cameras(isaac, monkeypatch):
    isaac.install("omni.isaac.lab")
    isaac.observation = lambda env: {"policy": T(*range(6), shape=(1, 6))}
    isaac.action_dim = 4
    module(monkeypatch, "orbit.surgical.tasks")
    env = surgkit.make("orbit-surgical/Isaac-Reach-ECM-v0", named_observations=False)
    assert isaac.launcher_args["enable_cameras"] is True
    assert isaac.cfgs[0].observations.policy.concatenate_terms is True
    assert not hasattr(isaac.cfgs[0].terminations, "object_reached_goal")
    assert env.spec.action.control == "joint_position" and env.spec.robot == "dVRK ECM"
    env.reset()
    assert "success" not in env.step(np.zeros(4))[4]
    env.close()
    # Dual-arm ids must not be mistaken for their single-arm prefixes.
    from surgkit.simulators.orbit_surgical import _family

    assert _family("Isaac-Reach-Dual-PSM-IK-Abs-v0")[1] == "2x dVRK PSM"
    assert _family("Isaac-Reach-PSM-v0")[1] == "dVRK PSM"


def test_orbit_surgical_missing_extension_is_explained(isaac):
    isaac.install("omni.isaac.lab")
    with pytest.raises(SurgKitError, match="ORBIT-Surgical"):
        surgkit.make("orbit-surgical/Isaac-Reach-PSM-v0", where="local")


# -- SonoGym -------------------------------------------------------------------


class FakeYAML:
    """ruamel.yaml.YAML stand-in whose load() returns a prepared document."""

    documents = {}

    def load(self, stream):
        import copy

        return copy.deepcopy(FakeYAML.documents[stream.name])


@pytest.fixture
def fake_yaml(monkeypatch):
    package = module(monkeypatch, "ruamel")
    yaml = module(monkeypatch, "ruamel.yaml", YAML=FakeYAML)
    package.yaml = yaml
    monkeypatch.setattr(sonogym, "_patched", False)
    monkeypatch.setattr(sonogym, "_loaded_us_mode", {})
    original = FakeYAML.load
    yield FakeYAML
    FakeYAML.load = original


GUIDANCE_YAML = {
    "patient": {"id_list": ["s0010"]},
    "sim": {"us": "net", "vis_us": True, "vis_seg_map": True, "patient_xz_range": [[0, 0, 0], [300, 300, 3.0]]},
    "if_record_traj": True,
    "observation": {"scale": 0.02},
}


def test_sonogym_yaml_patch_applies_settings_only_to_task_files(fake_yaml):
    fake_yaml.documents = {
        "/pkg/tasks/robot_US_guidance/cfgs/robotic_US_guidance.yaml": GUIDANCE_YAML,
        "/pkg/other/us_cfg.yaml": {"sim": {"us": "net", "vis_us": True}},
    }
    sonogym.patch_yaml(["s0011", "s0014"], "conv", True, {"observation": {"scale": 0.5}, "extra": 1})
    stream = types.SimpleNamespace(name="/pkg/tasks/robot_US_guidance/cfgs/robotic_US_guidance.yaml")
    data = fake_yaml().load(stream)
    assert data["patient"]["id_list"] == ["s0011", "s0014"]
    assert data["sim"]["us"] == "conv" and data["sim"]["vis_us"] is False and data["sim"]["vis_seg_map"] is False
    assert data["if_record_traj"] is False
    assert data["sim"]["patient_xz_range"][1][2] == 3.5  # the goal at 3.14 rad becomes reachable
    assert data["observation"]["scale"] == 0.5 and data["extra"] == 1
    assert sonogym._loaded_us_mode == {"mode": "conv"}
    untouched = fake_yaml().load(types.SimpleNamespace(name="/pkg/other/us_cfg.yaml"))
    assert untouched == {"sim": {"us": "net", "vis_us": True}}


def test_sonogym_ultrasound_images():
    guidance = {"policy": FakeTensor(np.full((1, 1, 200, 150), 0.1, np.float32))}
    frame = sonogym._ultrasound_image(guidance, "guidance", gain=6.0)
    assert frame.shape == (200, 150) and frame.dtype == np.uint8 and frame.max() == 153  # 0.6 * 255
    assert sonogym._ultrasound_image(guidance, "guidance", gain=20.0).max() == 255  # clipped
    volume = np.stack([np.full((50, 37), i / 25.0, np.float32) for i in range(25)])[None]
    surgery = {"policy": {"image": FakeTensor(volume)}}
    tiled = sonogym._ultrasound_image(surgery, "surgery", gain=1.0)
    assert tiled.shape == (50, 5 * 37)  # five evenly spaced slices side by side
    assert [int(tiled[0, k * 37]) for k in range(5)] == [0, 61, 122, 184, 245]
    assert sonogym._ultrasound_image({"policy": {}}, "reconstruction", 1.0) is None


def test_sonogym_metrics_use_label_resolution():
    env = types.SimpleNamespace(
        cur_cmd_pose=T(10, 20, 0.5, shape=(1, 3)),
        goal_cmd_pose=T(13, 24, 0.6, shape=(1, 3)),
        US_slicer=types.SimpleNamespace(label_res=0.0015),
    )
    metrics = sonogym._guidance_metrics(env)
    assert metrics["pos_err_mm"] == pytest.approx(5 * 0.0015 * 1000)  # 5 voxels -> 7.5 mm
    assert metrics["rot_err_deg"] == pytest.approx(np.degrees(0.1), rel=1e-4)
    assert sonogym._guidance_metrics(types.SimpleNamespace()) == {}
    surgery = types.SimpleNamespace(tip_to_traj_dist=T(0.002), angle=T(3.0), extras={"cost": T(1.0)})
    assert sonogym._surgery_metrics(surgery) == {"side_err_mm": pytest.approx(2.0), "rot_err_deg": 3.0, "unsafe": 1.0}


def test_sonogym_make_end_to_end(isaac, fake_yaml, monkeypatch):
    isaac.install("isaaclab")
    isaac.action_dim = 3
    wandb_calls = []
    module(monkeypatch, "wandb", init=lambda **kwargs: wandb_calls.append(kwargs))

    def observation(env):
        env.cur_cmd_pose = T(10, 20, 0.5, shape=(1, 3))
        env.goal_cmd_pose = T(10 + env.t, 20, 0.5, shape=(1, 3))
        env.US_slicer = types.SimpleNamespace(label_res=0.001)
        return {"policy": FakeTensor(np.full((1, 1, 200, 150), 0.05, np.float32))}

    isaac.observation = observation
    # Importing the package is when SonoGym reads its YAML, so the patch, the
    # running application and the disabled wandb must all be in place by then.
    import importlib.abc
    import importlib.util

    seen = {}

    class Loader(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, mod):
            seen.update(patched=sonogym._patched, events=list(isaac.events), wandb=list(wandb_calls))

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "spinal_surgery":
                return importlib.util.spec_from_loader(name, Loader())
            return None

    monkeypatch.setattr(sys, "meta_path", [Finder()] + sys.meta_path)
    monkeypatch.delitem(sys.modules, "spinal_surgery", raising=False)
    try:
        env = surgkit.make(
            "sonogym/Isaac-robot-US-guidance-v0", where="local", us="conv",
            success_thresholds={"pos_err_mm": 1.5, "rot_err_deg": 5.0},
        )
    finally:
        sys.modules.pop("spinal_surgery", None)
    assert seen == {"patched": True, "events": ["launch"], "wandb": [{"mode": "disabled"}]}
    assert isaac.events == ["launch", "parse_env_cfg", "gym.make"]
    assert env.spec.action.dim == 3 and "dyaw" in env.spec.action.control
    obs, _ = env.reset(seed=0)
    assert obs["images"]["ultrasound"].shape == (200, 150, 3)
    assert obs["images"]["ultrasound"].max() == 13  # 0.05 * gain 1.0 (conv) * 255
    info = env.step(np.zeros(3))[4]
    assert info["metrics"]["pos_err_mm"] == pytest.approx(1.0) and info["success"] is True
    assert env.step(np.zeros(3))[4]["success"] is False  # 2 mm > 1.5 mm
    assert env.render().shape == (200, 150, 3)
    env.close()
    with pytest.raises(SurgKitError, match="no task"):
        surgkit.make("sonogym/Isaac-robot-US-nope-v0", where="local")


# -- Isaac for Healthcare ------------------------------------------------------


def test_i4h_follows_upstreams_boot_sequence(isaac, monkeypatch):
    isaac.install("isaaclab")
    isaac.action_dim = 6
    isaac.observation = lambda env: {
        "policy": {"joint_pos": T(*range(7), shape=(1, 7)), "wrist": FakeTensor(np.zeros((1, 224, 224, 3), np.uint8)), "room": None}
    }

    class Scene:
        def __init__(self, spec, args):
            self.spec, self.args = spec, args

        def configure_args(self, args):
            isaac.events.append("configure_args")
            args.enable_cameras = not args.no_cameras
            args.action_device = "ik_abs"
            if args.presets is None:
                args.presets = "physx"

        def register_assets(self):
            isaac.events.append("register_assets")

        def gym_spec(self, config_transform=None):
            isaac.events.append("gym_spec")
            cfg = types.SimpleNamespace(recorders="export-everything")
            return "panda_phantom", config_transform(cfg)

    specs = {"panda_phantom": types.SimpleNamespace(action_space="ee_pose", embodiment="panda", max_steps=250)}

    def load_scene(name, args, register_assets=True):
        isaac.events.append("load_scene(register_assets={})".format(register_assets))
        return Scene(specs[name], args)

    module(monkeypatch, "i4h_arena.scenes.base", load_scene=load_scene, scene_specs=lambda: specs)
    env = surgkit.make("i4h/panda_phantom", where="local", seed=3, scene_args={"patient_twin": None})
    assert isaac.events == [
        "load_scene(register_assets=False)", "configure_args", "launch", "register_assets", "gym_spec", "gym.make",
    ]
    args = isaac.launcher_args
    assert isinstance(args, argparse.Namespace)
    assert (args.num_envs, args.seed, args.headless, args.enable_cameras, args.presets) == (1, 3, True, True, "physx")
    assert args.patient_twin is None  # scene_args are set as namespace attributes
    task, cfg, kwargs = isaac.made[0]
    assert task == "panda_phantom" and cfg.recorders is None and kwargs == {"render_mode": "rgb_array"}
    assert env.spec.max_episode_steps == 250 and env.spec.action.control == "ee_pose"
    isaac.envs[0].termination_manager.terms["success"] = True
    obs, _ = env.reset()
    assert set(obs["images"]) == {"wrist"} and set(obs["state"]) == {"joint_pos"}
    assert env.step(np.zeros(6))[4]["success"] is True
    env.close()

    monkeypatch.setattr(isaaclab, "_ENV_OPEN", False)
    with pytest.raises(SurgKitError, match="no scene 'nope'"):
        surgkit.make("i4h/nope", where="local")
