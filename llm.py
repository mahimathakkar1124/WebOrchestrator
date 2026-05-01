import os
from langchain_core.language_models.chat_models import BaseChatModel

# Models available per provider for the /model command
AVAILABLE_MODELS: dict[str, list[str]] = {
    "anthropic": [
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "claude-haiku-4-5",
    ],
    "openai": [
        "gpt-4o",
        "gpt-4o-mini",
        "o1",
        "o3-mini",
    ],
    "bedrock": [
        "amazon.nova-pro-v1:0",
        "amazon.nova-lite-v1:0",
        "anthropic.claude-3-5-sonnet-20241022-v2:0",
    ],
}


def get_llm() -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "").lower()

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o", api_key=api_key)

    elif provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic")
        model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, api_key=api_key)

    elif provider == "bedrock":
        model_id = os.getenv("BEDROCK_MODEL_ID", "amazon.nova-pro-v1:0")
        from langchain_aws import ChatBedrockConverse
        return ChatBedrockConverse(model=model_id)

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER={provider!r}. Must be one of: openai, anthropic, bedrock"
        )


def get_llm_for_model(model_name: str) -> BaseChatModel:
    """Return an LLM instance for the given model name using the configured provider.

    Model switching stays within the provider set in LLM_PROVIDER — credentials
    are never crossed. Only models listed in AVAILABLE_MODELS[provider] are valid.
    """
    provider = os.getenv("LLM_PROVIDER", "").lower()
    valid = AVAILABLE_MODELS.get(provider, [])
    if model_name not in valid:
        raise ValueError(
            f"Model {model_name!r} is not available for provider {provider!r}. "
            f"Available: {valid}"
        )

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model_name, api_key=api_key)

    if provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic")
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model_name, api_key=api_key)

    if provider == "bedrock":
        from langchain_aws import ChatBedrockConverse
        return ChatBedrockConverse(model=model_name)

    raise ValueError(
        f"Unknown LLM_PROVIDER={provider!r}. Must be one of: openai, anthropic, bedrock"
    )
