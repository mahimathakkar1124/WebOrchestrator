from dataclasses import dataclass, field
from langchain_core.language_models.chat_models import BaseChatModel


@dataclass
class SessionConfig:
    llm: BaseChatModel | None = None
    system_prompt_extra: str = ""
