"""VLA deployment bridge: typed observations, model adapters and guarded execution."""

from vla_bridge.adapters import BaseVLAAdapter
from vla_bridge.schemas import ActionChunk, MultiModalObservation

__all__ = ["ActionChunk", "BaseVLAAdapter", "MultiModalObservation"]
__version__ = "0.1.0"
