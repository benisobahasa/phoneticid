"""PhoneticID: cross-lingual voice identity integrity."""
from .types import PhoneInterval, SegmentSet
from .decision import IntegrityPipeline, PipelineConfig, Decision

__version__ = "0.1.0"
__all__ = ["PhoneInterval", "SegmentSet", "IntegrityPipeline", "PipelineConfig", "Decision"]
