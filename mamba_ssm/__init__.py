__version__ = "2.3.2.post1+fork"

import importlib

# Each name is imported from its module when it is first read, so that importing one module of
# the package does not import the others and their dependencies.
_EXPORTS = {
    "selective_scan_fn": "mamba_ssm.ops.selective_scan_interface",
    "mamba_inner_fn": "mamba_ssm.ops.selective_scan_interface",
    "Mamba": "mamba_ssm.modules.mamba_simple",
    "Mamba2": "mamba_ssm.modules.mamba2",
    "Mamba3": "mamba_ssm.modules.mamba3",
    "MambaLMHeadModel": "mamba_ssm.models.mixer_seq_simple",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
