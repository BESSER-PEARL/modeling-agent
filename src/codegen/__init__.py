"""Generator triggers: BESSER generators, the Spec-Driven Agent and GitHub."""

from .generation_handler import (
    handle_generation_request,
    should_route_to_generation,
)
from .smart_generation_handler import (
    GenerationClassification,
    build_trigger_smart_generator_payload,
)

__all__ = [
    "should_route_to_generation",
    "handle_generation_request",
    "GenerationClassification",
    "build_trigger_smart_generator_payload",
]
