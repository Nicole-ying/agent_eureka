from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


@dataclass(frozen=True)
class EnvTemplateSpec:
    env_id: str
    env_class_name: str
    template_candidates: Tuple[str, ...]
    env_kwargs: Dict[str, Any] = field(default_factory=dict)
    default_max_episode_steps: int | None = None

    def resolve_template_path(self, base_dir: Path) -> Path:
        for relative_path in self.template_candidates:
            candidate = (base_dir / relative_path).resolve()
            if candidate.exists():
                return candidate
        return Path()


_REGISTRY: Dict[str, EnvTemplateSpec] = {
    "BipedalWalker-v3": EnvTemplateSpec(
        env_id="BipedalWalker-v3",
        env_class_name="BipedalWalker",
        template_candidates=(
            "envs/bipedal_walker_eureka/env.py",
            "../envs/bipedal_walker/env_code/env.py",
        ),
        default_max_episode_steps=1600,
    ),
    "BipedalWalkerHardcore-v3": EnvTemplateSpec(
        env_id="BipedalWalkerHardcore-v3",
        env_class_name="BipedalWalker",
        template_candidates=(
            "envs/bipedal_walker_eureka/env.py",
            "../envs/bipedal_walker/env_code/env.py",
        ),
        env_kwargs={"hardcore": True},
        default_max_episode_steps=2000,
    ),
    "LunarLander-v2": EnvTemplateSpec(
        env_id="LunarLander-v2",
        env_class_name="LunarLander",
        template_candidates=("../envs/lunar_lander/env_code/env.py",),
        env_kwargs={"continuous": False},
        default_max_episode_steps=1000,
    ),
    "MountainCarContinuous-v0": EnvTemplateSpec(
        env_id="MountainCarContinuous-v0",
        env_class_name="Continuous_MountainCarEnv",
        template_candidates=("../envs/mountain_car_continuous/env_code/env.py",),
        default_max_episode_steps=999,
    ),
    "CartPole-v1": EnvTemplateSpec(
        env_id="CartPole-v1",
        env_class_name="CartPoleEurekaEnv",
        template_candidates=("envs/cartpole_eureka/env.py",),
        default_max_episode_steps=500,
    ),
}


def get_registered_env_ids() -> Iterable[str]:
    return _REGISTRY.keys()


def get_env_template_spec(env_id: str) -> EnvTemplateSpec:
    if env_id in _REGISTRY:
        return _REGISTRY[env_id]

    available = ", ".join(sorted(_REGISTRY.keys()))
    raise ValueError(
        f"环境 '{env_id}' 没有注册到 EnvTemplateRegistry。"
        f" 当前已支持: {available}。"
        " 如果你新增了 env_configs，请同时补充对应环境模板或注册规则。"
    )


def resolve_env_template_path(env_id: str, registry_dir: Path | None = None) -> Path:
    base_dir = registry_dir or Path(__file__).resolve().parent
    spec = get_env_template_spec(env_id)
    return spec.resolve_template_path(base_dir)


def build_dynamic_env_id(exp_name: str, env_id: str) -> str:
    slug = "".join(char.lower() if char.isalnum() else "-" for char in env_id)
    while "--" in slug:
        slug = slug.replace("--", "-")
    slug = slug.strip("-")
    return f"{exp_name}-{slug}-eureka-v0"