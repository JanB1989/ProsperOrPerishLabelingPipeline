"""OpenAI-compatible LLM client (e.g. LM Studio) driven by evaluator ``labeling_model_config``."""

from .client import LlmChatResult, LlmHttpError, complete_chat, complete_chat_with_metadata
from .config import LabelingModelConfig, load_labeling_model_config

__all__ = [
    "LabelingModelConfig",
    "LlmChatResult",
    "LlmHttpError",
    "complete_chat",
    "complete_chat_with_metadata",
    "load_labeling_model_config",
]
