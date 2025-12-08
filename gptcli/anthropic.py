import os
from typing import Iterator, List, Optional
from anthropic import Anthropic

from gptcli.completion import CompletionProvider, Message

api_key = os.environ.get("ANTHROPIC_API_KEY")


def get_client():
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable not set")

    return Anthropic(api_key=api_key)


def extract_system_message(messages: List[Message]) -> tuple[Optional[str], List[Message]]:
    """
    Extract system message from messages list.
    Anthropic's Messages API requires system messages to be passed separately.

    Returns:
        tuple: (system_content, non_system_messages)
    """
    system_content = None
    non_system_messages = []

    for message in messages:
        if message["role"] == "system":
            # Concatenate multiple system messages if present
            if system_content is None:
                system_content = message["content"]
            else:
                system_content += "\n" + message["content"]
        else:
            non_system_messages.append(message)

    return system_content, non_system_messages


class AnthropicCompletionProvider(CompletionProvider):
    def __init__(self):
        self.client = get_client()

    def complete(
        self, messages: List[Message], args: dict, stream: bool = False
    ) -> Iterator[str]:
        # Extract system message if present
        system_content, chat_messages = extract_system_message(messages)

        # Build kwargs for the API call
        kwargs = {
            "model": args["model"],
            "max_tokens": 4096,  # Required parameter for Messages API
            "messages": chat_messages,
        }

        # Add system message if present
        if system_content:
            kwargs["system"] = system_content

        # Add optional parameters
        if "temperature" in args:
            kwargs["temperature"] = args["temperature"]
        if "top_p" in args:
            kwargs["top_p"] = args["top_p"]

        if stream:
            # Streaming mode
            with self.client.messages.stream(**kwargs) as stream:
                for text in stream.text_stream:
                    yield text
        else:
            # Non-streaming mode
            response = self.client.messages.create(**kwargs)
            # Extract text content from the response
            for block in response.content:
                if block.type == "text":
                    yield block.text


def num_tokens_from_messages_anthropic(messages: List[Message], model: str) -> int:
    """
    Count tokens in messages using Anthropic's token counting.
    """
    client = get_client()
    system_content, chat_messages = extract_system_message(messages)

    # Count tokens using the Messages API token counting
    # We'll make a dummy request to get token count, or use the client's count_tokens
    # For now, we'll use a simple estimation based on the count_tokens method
    total_tokens = 0

    if system_content:
        total_tokens += client.count_tokens(system_content)

    for message in chat_messages:
        total_tokens += client.count_tokens(message["content"])

    return total_tokens


def num_tokens_from_completion_anthropic(message: Message, model: str) -> int:
    """
    Count tokens in a completion message.
    """
    client = get_client()
    return client.count_tokens(message["content"])
