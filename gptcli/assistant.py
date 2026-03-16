import os
import re
import sys
from attr import dataclass
import platform
from typing import Any, Dict, Iterator, Optional, TypedDict, List

from gptcli.completion import (
    CompletionEvent,
    CompletionProvider,
    Message,
)
from gptcli.providers.google import GoogleCompletionProvider
from gptcli.providers.llama import LLaMACompletionProvider
from gptcli.providers.openai import OpenAICompletionProvider
from gptcli.providers.anthropic import AnthropicCompletionProvider
from gptcli.providers.cohere import CohereCompletionProvider
from gptcli.providers.azure_openai import AzureOpenAICompletionProvider


class AssistantConfig(TypedDict, total=False):
    messages: List[Message]
    model: str
    openai_base_url_override: Optional[str]
    openai_api_key_override: Optional[str]
    temperature: float
    top_p: float
    thinking_budget: Optional[int]

    # Internal flags to track if CLI explicitly overrode sampling params
    _temperature_param_override: bool
    _top_p_param_override: bool


CONFIG_DEFAULTS = {
    "model": "gpt-3.5-turbo",
    "temperature": 0.7,
    "top_p": 1.0,
}

# List of models that require mutually exclusive sampling params (either temperature OR
# top_p, but not both). Each entry is a regular expression string evaluated against the
# model name.
#   r"^some-provider-.*$",
EXCLUSIVE_SAMPLING_MODELS: List[str] = [r"^claude-haiku-4-5-.*$"]


class ModelConfigurationError(Exception):
    """Error raised if the model conifguration is invalid."""


DEFAULT_ASSISTANTS: Dict[str, AssistantConfig] = {
    "dev": {
        "messages": [
            {
                "role": "system",
                "content": f"You are a helpful assistant who is an expert in software development. \
You are helping a user who is a software developer. Your responses are short and concise. \
You include code snippets when appropriate. Code snippets are formatted using Markdown \
with a correct language tag. User's `uname`: {platform.uname()}",
            },
            {
                "role": "user",
                "content": "Your responses must be short and concise. Do not include explanations unless asked.",
            },
            {
                "role": "assistant",
                "content": "Understood.",
            },
        ],
    },
    "general": {
        "messages": [],
    },
    "bash": {
        "messages": [
            {
                "role": "system",
                "content": f"You output only valid and correct shell commands according to the user's prompt. \
You don't provide any explanations or any other text that is not valid shell commands. \
User's `uname`: {platform.uname()}. User's `$SHELL`: {os.environ.get('SHELL')}.",
            }
        ],
    },
}


def get_completion_provider(
    model: str,
    openai_base_url_override: Optional[str] = None,
    openai_api_key_override: Optional[str] = None,
) -> CompletionProvider:
    if (
        model.startswith("gpt")
        or model.startswith("ft:gpt")
        or model.startswith("oai-compat:")
        or model.startswith("chatgpt")
        or model.startswith("o1")
        or model.startswith("o3")
        or model.startswith("o4")
    ):
        return OpenAICompletionProvider(
            openai_base_url_override, openai_api_key_override
        )
    elif model.startswith("oai-azure:"):
        return AzureOpenAICompletionProvider()
    elif model.startswith("claude"):
        return AnthropicCompletionProvider()
    elif model.startswith("llama"):
        return LLaMACompletionProvider()
    elif model.startswith("command") or model.startswith("c4ai"):
        return CohereCompletionProvider()
    elif model.startswith("gemini") or model.startswith("gemma"):
        return GoogleCompletionProvider()
    else:
        raise ValueError(f"Unknown model: {model}")


class Assistant:
    def __init__(self, config: AssistantConfig):
        self.config = config

    @classmethod
    def from_config(cls, name: str, config: AssistantConfig):
        config = config.copy()
        if name in DEFAULT_ASSISTANTS:
            # Merge the config with the default config
            # If a key is in both, use the value from the config
            default_config = DEFAULT_ASSISTANTS[name]
            for key in [*config.keys(), *default_config.keys()]:
                if config.get(key) is None:
                    config[key] = default_config[key]

        return cls(config)

    def init_messages(self) -> List[Message]:
        return self.config.get("messages", [])[:]

    def _param(self, param: str) -> Any:
        # Use the value from the config if exists
        # Otherwise, use the default value
        return self.config.get(param, CONFIG_DEFAULTS.get(param, None))

    @staticmethod
    def _requires_exclusive_sampling(model: str) -> bool:
        for pattern in EXCLUSIVE_SAMPLING_MODELS:
            if re.search(pattern, model):
                return True
        return False

    def complete_chat(self, messages, stream: bool = True) -> Iterator[CompletionEvent]:
        model = self._param("model")
        completion_provider = get_completion_provider(
            model,
            self._param("openai_base_url_override"),
            self._param("openai_api_key_override"),
        )

        args = {"model": model}

        # Determine sampling parameters honoring exclusive-model rules
        temperature_val = float(self._param("temperature"))
        top_p_val = float(self._param("top_p"))
        _temperature_override = bool(
            self.config.get("_temperature_param_override", False)
        )
        _top_p_override = bool(self.config.get("_top_p_param_override", False))

        if self._requires_exclusive_sampling(model):
            if _temperature_override and _top_p_override:
                raise ModelConfigurationError(
                    f"Model '{model}' accepts either temperature or top_p, not both. Specify only one."
                )
            if _temperature_override:
                args["temperature"] = temperature_val
            elif _top_p_override:
                args["top_p"] = top_p_val
            else:
                # Neither specified explicitly by the user; prefer temperature by default
                args["temperature"] = temperature_val
        else:
            # Non-exclusive models should include both parameters
            args["temperature"] = temperature_val
            args["top_p"] = top_p_val

        # Add thinking budget if it's specified and we're using Claude 3.7
        thinking_budget = self.config.get("thinking_budget")
        if thinking_budget is not None and "claude-3-7" in model:
            args["thinking_budget"] = thinking_budget

        return completion_provider.complete(
            messages,
            args,
            stream,
        )


@dataclass
class AssistantGlobalArgs:
    assistant_name: str
    model: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    thinking_budget: Optional[int] = None


def init_assistant(
    args: AssistantGlobalArgs, custom_assistants: Dict[str, AssistantConfig]
) -> Assistant:
    name = args.assistant_name
    if name in custom_assistants:
        assistant = Assistant.from_config(name, custom_assistants[name])
    elif name in DEFAULT_ASSISTANTS:
        assistant = Assistant.from_config(name, DEFAULT_ASSISTANTS[name])
    else:
        print(f"Unknown assistant: {name}")
        sys.exit(1)

    # Track which sampling parameters were explicitly provided
    _temperature_param_override = args.temperature is not None
    _top_p_param_override = args.top_p is not None

    # Override config with command line arguments
    if args.temperature is not None:
        assistant.config["temperature"] = args.temperature
    if args.model is not None:
        assistant.config["model"] = args.model
    if args.top_p is not None:
        assistant.config["top_p"] = args.top_p
    if args.thinking_budget is not None:
        assistant.config["thinking_budget"] = args.thinking_budget

    assistant.config["_temperature_param_override"] = _temperature_param_override
    assistant.config["_top_p_param_override"] = _top_p_param_override
    return assistant
