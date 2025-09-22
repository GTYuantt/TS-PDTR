# ------------------------------------------------------------------------
# TS-PDTR
# Copyright (c) 2024. All Rights Reserved.
# ------------------------------------------------------------------------

"""
Model registry for TS-PDTR.
Handles model building and component registration.
"""

from .ts_pdtr import build_ts_pdtr
from .deformable_transformer import build_deformable_transformer
from .matcher import build_matcher
from .two_stream_backbone import build_two_stream_backbone
from .position_encoding import build_position_encoding

class ModuleBuilder:
    """Registry for model building functions."""

    def __init__(self):
        self._module_dict = {}
        self._register_default_modules()

    def _register_default_modules(self):
        """Register default TS-PDTR modules."""
        self._module_dict['ts_pdtr'] = build_ts_pdtr

    def register_module(self, name, module_func):
        """Register a new module."""
        self._module_dict[name] = module_func

    def get(self, name):
        """Get module building function by name."""
        return self._module_dict.get(name)

    @property
    def module_dict(self):
        """Get all registered modules."""
        return self._module_dict

# Global registry instance
MODULE_BUILD_FUNCS = ModuleBuilder()

# Export commonly used functions
def build_model(args):
    """Build model based on args.modelname."""
    return MODULE_BUILD_FUNCS.get(args.modelname)(args)

def build_criterion(args):
    """Build criterion based on configuration."""
    # Import here to avoid circular imports
    from .deformable_transformer import build_criterion
    return build_criterion(args)

def build_postprocessors(args):
    """Build postprocessors based on configuration."""
    # Import here to avoid circular imports
    from .deformable_transformer import build_postprocessors
    return build_postprocessors(args)

__all__ = [
    'MODULE_BUILD_FUNCS',
    'build_model',
    'build_criterion',
    'build_postprocessors',
    'build_two_stream_backbone',
    'build_deformable_transformer',
    'build_matcher',
    'build_position_encoding'
]