from __future__ import annotations

from typing import Any, Callable

from omegaconf import OmegaConf

from .errors import ConfigError

RegistryFactory = Callable[[dict[str, Any]], Any]

_DECOMPOSERS: dict[str, RegistryFactory] = {}
_TRAIN_PREPROCESS: dict[str, RegistryFactory] = {}
_MODELS: dict[str, RegistryFactory] = {}


def _as_dict(cfg: Any) -> dict[str, Any]:
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return dict(cfg)
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def register_decomposer(name: str):
    def deco(factory: RegistryFactory):
        _DECOMPOSERS[name] = factory
        return factory
    return deco


def register_train_preprocess(name: str):
    def deco(factory: RegistryFactory):
        _TRAIN_PREPROCESS[name] = factory
        return factory
    return deco


def register_model(name: str):
    def deco(factory: RegistryFactory):
        _MODELS[name] = factory
        return factory
    return deco


def create_decomposer(cfg: Any):
    d = _as_dict(cfg)
    name = d.get("name")
    if name not in _DECOMPOSERS:
        raise ConfigError(f"Unknown decomposer: {name}. Registered: {sorted(_DECOMPOSERS)}")
    return _DECOMPOSERS[name](d)


def create_train_preprocess(cfg: Any):
    d = _as_dict(cfg)
    name = d.get("name")
    if name not in _TRAIN_PREPROCESS:
        raise ConfigError(f"Unknown train_preprocess: {name}. Registered: {sorted(_TRAIN_PREPROCESS)}")
    return _TRAIN_PREPROCESS[name](d)


def create_model(cfg: Any):
    d = _as_dict(cfg)
    name = d.get("name")
    if name not in _MODELS:
        raise ConfigError(f"Unknown model: {name}. Registered: {sorted(_MODELS)}")
    return _MODELS[name](d)


def import_builtin_plugins() -> None:
    # Keep imports centralized; processes do not import concrete classes directly.
    import nsmd.plugins.decomposers.pod  # noqa: F401
    import nsmd.plugins.decomposers.dmd  # noqa: F401
    import nsmd.plugins.decomposers.fixed_basis  # noqa: F401
    import nsmd.plugins.train_preprocess.standardize  # noqa: F401
    import nsmd.plugins.models.sklearn_models  # noqa: F401
