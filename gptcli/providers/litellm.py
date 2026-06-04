from typing import Iterator, List

from gptcli.completion import (
    CompletionEvent,
    CompletionProvider,
    Message,
    CompletionError,
    BadRequestError,
    MessageDeltaEvent,
    UsageEvent,
)


class LiteLLMCompletionProvider(CompletionProvider):
    def complete(
        self, messages: List[Message], args: dict, stream: bool = False
    ) -> Iterator[CompletionEvent]:
        import litellm

        model = args["model"]
        if model.startswith("litellm:"):
            model = model[len("litellm:"):]

        kwargs = {}
        if "temperature" in args:
            kwargs["temperature"] = args["temperature"]
        if "top_p" in args:
            kwargs["top_p"] = args["top_p"]

        try:
            response = litellm.completion(
                model=model,
                messages=messages,
                stream=stream,
                drop_params=True,
                **kwargs,
            )

            if stream:
                for chunk in response:
                    delta = chunk.choices[0].delta
                    if delta.content:
                        yield MessageDeltaEvent(delta.content)

                    if hasattr(chunk, "usage") and chunk.usage:
                        yield UsageEvent(
                            prompt_tokens=chunk.usage.prompt_tokens or 0,
                            completion_tokens=chunk.usage.completion_tokens or 0,
                            total_tokens=chunk.usage.total_tokens or 0,
                            cost=0.0,
                        )
            else:
                content = response.choices[0].message.content or ""
                yield MessageDeltaEvent(content)

                if response.usage:
                    yield UsageEvent(
                        prompt_tokens=response.usage.prompt_tokens or 0,
                        completion_tokens=response.usage.completion_tokens or 0,
                        total_tokens=response.usage.total_tokens or 0,
                        cost=0.0,
                    )

        except Exception as e:
            qualname = f"{type(e).__module__}.{type(e).__qualname__}"
            if "BadRequestError" in qualname:
                raise BadRequestError(str(e)) from e
            elif "litellm" in qualname.lower():
                raise CompletionError(str(e)) from e
            raise
