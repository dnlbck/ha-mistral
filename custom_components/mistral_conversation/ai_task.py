"""AI Task support for Mistral."""

from __future__ import annotations

import logging
import re
from html import unescape
from json import JSONDecodeError, dumps
from math import inf
from mimetypes import guess_file_type
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import aiohttp
from homeassistant.components import ai_task, conversation
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.entity_platform import (
    AddConfigEntryEntitiesCallback,
)
from homeassistant.util import slugify
from homeassistant.util.json import json_loads
from mistralai.client.models import (
    ImageURLChunk,
    MessageOutputEntry,
    TextChunk,
    ToolFileChunk,
)

from . import MistralConfigEntry
from .const import (
    BACKOFF_MAX_RETRIES,
    CONF_CHAT_MODEL,
    CONF_SAFE_PROMPT,
    DOMAIN,
    LEGACY_CHAT_MODEL,
    RECOMMENDED_IMAGE_MODEL,
    RECOMMENDED_SAFE_PROMPT,
)
from .entity import (
    MistralBaseLLMEntity,
    _split_delta_content,
    _use_json_mode,
    async_backoff,
    async_prepare_files_for_prompt,
)
from .errors import MISTRAL_CONNECTION_ERRORS, MistralAPIError
from .models import async_model_supports_reasoning, async_model_supports_vision

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry

_LOGGER = logging.getLogger(__name__)

IMAGE_GENERATION_INSTRUCTIONS = (
    "Use the image generation tool to generate the image requested by the user."
)

# Home Assistant 2026.11 added Decisions; older releases must keep loading
_FEATURE_EVALUATE = getattr(ai_task.AITaskEntityFeature, "EVALUATE", 0)

EVALUATE_INSTRUCTIONS = (
    "You answer questions about the supplied information. Answer with a JSON "
    "object that has one object per question, keyed by the question's ID. Each "
    "of those objects maps the question's possible answers to the probability "
    "that the answer is right, a number from 0 to 1. The probabilities of a "
    "question add up to 1."
)

_MARKDOWN_IMAGE = re.compile(r"(!\[[^\]]*\]\(\s*)(https://[^)\s]+)", re.IGNORECASE)
_URL = re.compile(r"https?://[^\s)]+", re.IGNORECASE)


def _markdown_image_url(text: str) -> str | None:
    """Return the first HTTPS image URL in a Markdown response."""
    match = _MARKDOWN_IMAGE.search(text)
    return unescape(match.group(2)) if match else None


def _redact_urls(text: str) -> str:
    """Remove temporary signed URLs from logs and errors."""
    return _URL.sub("<redacted-url>", text)


async def _async_download_image(hass: HomeAssistant, url: str) -> tuple[bytes, str]:
    """Download and validate an image URL returned by Mistral."""
    try:
        parsed = urlsplit(url)
    except ValueError as err:
        raise HomeAssistantError("Mistral returned an invalid image URL") from err
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise HomeAssistantError("Mistral returned an unsupported image URL")

    try:
        async with async_get_clientsession(hass).get(url, timeout=60) as response:
            response.raise_for_status()
            image_data = await response.read()
            mime_type = response.content_type.lower()
    except (aiohttp.ClientError, TimeoutError) as err:
        _LOGGER.error("Error downloading generated image: %r", err)
        raise HomeAssistantError("Error downloading generated image") from err

    if not image_data:
        raise HomeAssistantError("Mistral returned an empty image")
    if not mime_type.startswith("image/"):
        mime_type = guess_file_type(parsed.path)[0] or ""
    if not mime_type.startswith("image/"):
        raise HomeAssistantError("Mistral returned a non-image response")
    return image_data, mime_type


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: MistralConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up AI task entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != "ai_task_data":
            continue

        async_add_entities(
            [MistralTaskEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


def _evaluation_labels(
    question: ai_task.EvaluationQuestion,
) -> tuple[str, ...]:
    """Return the answers a question is decided between, in order."""
    if question["type"] == "choice":
        return tuple(question["criteria"])
    if question["type"] == "score":
        # The criteria are descriptions and would make unwieldy keys
        return tuple(str(level) for level in range(len(question["criteria"])))
    return "yes", "no"


def _label_descriptions(
    question: ai_task.EvaluationQuestion, labels: tuple[str, ...]
) -> dict[str, str]:
    """Return what each answer means, for answers with a meaning."""
    if question["type"] == "choice":
        return dict(question["criteria"])
    if question["type"] == "score":
        return dict(zip(labels, question["criteria"], strict=True))
    return {}


def _format_evaluation_request(task: ai_task.EvaluationTask) -> str:
    """Describe the information and the questions for the model."""
    lines = [f"Task: {task.name}"]
    if task.state is not None:
        state = task.state
        if not isinstance(state, str):
            state = dumps(state, indent=2, ensure_ascii=False)
        lines.extend(["", "Information:", state])
    lines.extend(["", "Questions:"])
    for question_id, question in task.questions.items():
        labels = _evaluation_labels(question)
        lines.append(f"- {question_id}: {question['instructions']}")
        if descriptions := _label_descriptions(question, labels):
            ordered = " from lowest to highest" if question["type"] == "score" else ""
            lines.append(f"  Possible answers{ordered}:")
            lines.extend(f"    {label}: {descriptions[label]}" for label in labels)
        else:
            lines.append(f"  Possible answers: {', '.join(labels)}")
    return "\n".join(lines)


def _format_evaluation_output(task: ai_task.EvaluationTask) -> dict[str, Any]:
    """Describe the expected probabilities as a strict JSON schema response format."""
    questions: dict[str, Any] = {}
    for question_id, question in task.questions.items():
        labels = _evaluation_labels(question)
        descriptions = _label_descriptions(question, labels)
        questions[question_id] = {
            "type": "object",
            "description": question["instructions"],
            "properties": {
                label: {"type": "number", "description": descriptions[label]}
                if label in descriptions
                else {"type": "number"}
                for label in labels
            },
            "required": list(labels),
            "additionalProperties": False,
        }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": slugify(task.name)[:64] or "evaluation",
            "schema": {
                "type": "object",
                "properties": questions,
                "required": list(questions),
                "additionalProperties": False,
            },
            "strict": True,
        },
    }


def _invalid_evaluation() -> HomeAssistantError:
    """Return the error for an answer without usable probabilities."""
    return HomeAssistantError(
        translation_domain=DOMAIN, translation_key="evaluation_invalid_response"
    )


def _probabilities(values: Any, labels: tuple[str, ...]) -> dict[str, float]:
    """Scale the reported weights to probabilities that add up to 1."""
    weights: dict[str, float] = {}
    for label in labels:
        value = values.get(label) if isinstance(values, dict) else None
        try:
            weight = float(value)
        except (TypeError, ValueError, OverflowError):
            # A missing or non-numeric answer counts as impossible
            weight = 0.0
        weights[label] = weight if 0 < weight < inf else 0.0
    total = sum(weights.values())
    if total <= 0:
        raise _invalid_evaluation()
    return {label: weight / total for label, weight in weights.items()}


def _answers_from_response(
    questions: dict[str, ai_task.EvaluationQuestion], data: Any
) -> dict[str, ai_task.EvaluationAnswer]:
    """Turn the probabilities the model reported into an answer per question."""
    answers: dict[str, ai_task.EvaluationAnswer] = {}
    for question_id, question in questions.items():
        reported = data.get(question_id) if isinstance(data, dict) else None
        probabilities = _probabilities(reported, _evaluation_labels(question))
        if question["type"] == "choice":
            answers[question_id] = ai_task.ChoiceAnswer(
                choice=max(probabilities, key=probabilities.__getitem__),
                probabilities=probabilities,
            )
        elif question["type"] == "score":
            levels = list(probabilities.values())
            answers[question_id] = ai_task.ScoreAnswer(
                score=sum(level * chance for level, chance in enumerate(levels)),
                probabilities=levels,
            )
        else:
            answers[question_id] = ai_task.NoulAnswer(noul=probabilities["yes"])
    return answers


class MistralTaskEntity(ai_task.AITaskEntity, MistralBaseLLMEntity):
    """Mistral AI task entity."""

    _attr_supported_features = (
        ai_task.AITaskEntityFeature.GENERATE_DATA
        | ai_task.AITaskEntityFeature.GENERATE_IMAGE
        | ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
        | _FEATURE_EVALUATE
    )

    def __init__(self, entry: MistralConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity."""
        super().__init__(entry, subentry)

    async def _async_generate_data(
        self,
        task: ai_task.GenDataTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenDataTaskResult:
        """Handle a generate data task."""
        await self._async_handle_chat_log(
            chat_log, task.name, task.structure, max_iterations=1000
        )

        if not isinstance(chat_log.content[-1], conversation.AssistantContent):
            raise HomeAssistantError(
                "Last content in chat log is not an AssistantContent"
            )

        text = chat_log.content[-1].content or ""

        if not task.structure:
            return ai_task.GenDataTaskResult(
                conversation_id=chat_log.conversation_id,
                data=text,
            )

        try:
            data = json_loads(text)
        except JSONDecodeError as err:
            _LOGGER.error(
                "Failed to parse JSON response: %s. Response: %s",
                err,
                text,
            )
            raise HomeAssistantError("Error with Mistral structured response") from err

        return ai_task.GenDataTaskResult(
            conversation_id=chat_log.conversation_id,
            data=data,
        )

    async def _async_generate_image(
        self,
        task: ai_task.GenImageTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenImageTaskResult:
        """Handle a generate image task."""
        user_message = chat_log.content[-1]
        if not isinstance(user_message, conversation.UserContent):
            raise HomeAssistantError("Last content in chat log is not a UserContent")

        model = RECOMMENDED_IMAGE_MODEL
        client = self.entry.runtime_data

        inputs: str | list[dict[str, Any]] = user_message.content
        if user_message.attachments:
            if await async_model_supports_vision(self.hass, self.entry, model) is False:
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="model_does_not_support_vision",
                    translation_placeholders={"model": model},
                )
            files = await async_prepare_files_for_prompt(
                self.hass,
                [(a.path, a.mime_type) for a in user_message.attachments],
            )
            inputs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_message.content},
                        *files,
                    ],
                }
            ]

        retries = 0
        while True:
            try:
                response = await client.beta.conversations.start_async(
                    model=model,
                    inputs=inputs,
                    instructions=IMAGE_GENERATION_INSTRUCTIONS,
                    tools=[{"type": "image_generation"}],
                    store=False,
                )
                break
            except MistralAPIError as err:
                if err.status_code == 429 and retries < BACKOFF_MAX_RETRIES:
                    await async_backoff(retries, "image generation")
                    retries += 1
                    continue
                if err.status_code == 401:
                    _LOGGER.error("Authentication error with Mistral: %s", err)
                    self.entry.async_start_reauth(self.hass)
                    raise HomeAssistantError(
                        "Authentication error with Mistral"
                    ) from err
                _LOGGER.error("Error generating image with Mistral: %s", err)
                raise HomeAssistantError(
                    f"Error generating image: {err.message}"
                ) from err
            except MISTRAL_CONNECTION_ERRORS as err:
                _LOGGER.error("Could not reach Mistral: %r", err)
                raise HomeAssistantError(
                    f"Could not reach Mistral: {str(err) or type(err).__name__}"
                ) from err

        response_text = ""
        image_chunk: ToolFileChunk | None = None
        image_url: str | None = None
        for output in response.outputs:
            if not isinstance(output, MessageOutputEntry):
                continue
            if isinstance(output.content, str):
                response_text += output.content
                continue
            for chunk in output.content:
                if isinstance(chunk, ToolFileChunk):
                    if image_chunk is None:
                        image_chunk = chunk
                    else:
                        _LOGGER.warning(
                            "Prompt generated multiple images, using the first one"
                        )
                elif isinstance(chunk, ImageURLChunk):
                    chunk_url = chunk.image_url
                    if not isinstance(chunk_url, str):
                        chunk_url = chunk_url.url
                    if image_url is None:
                        image_url = chunk_url
                    else:
                        _LOGGER.warning(
                            "Prompt generated multiple images, using the first one"
                        )
                elif isinstance(chunk, TextChunk):
                    response_text += chunk.text

        if image_chunk is None and image_url is None:
            image_url = _markdown_image_url(response_text)

        if image_chunk is None and image_url is None:
            output_types = [type(output).__name__ for output in response.outputs]
            content_types = [
                type(chunk).__name__
                for output in response.outputs
                if isinstance(output, MessageOutputEntry)
                and not isinstance(output.content, str)
                for chunk in output.content
            ]
            detail = _redact_urls(response_text.strip())[:500]
            _LOGGER.warning(
                "Mistral image response did not include an image. "
                "Text: %s Output types: %r Content types: %r",
                detail,
                output_types,
                content_types,
            )
            suffix = f": {detail}" if detail else ""
            raise HomeAssistantError(f"Response did not include an image{suffix}")

        if image_chunk is not None:
            try:
                download = await client.files.download_async(
                    file_id=image_chunk.file_id
                )
                image_data = await download.aread()
            except (MistralAPIError, *MISTRAL_CONNECTION_ERRORS) as err:
                _LOGGER.error("Error downloading generated image: %r", err)
                raise HomeAssistantError("Error downloading generated image") from err

            mime_type = None
            if image_chunk.file_type:
                mime_type = guess_file_type(f"image.{image_chunk.file_type}")[0]
            if not mime_type:
                mime_type = "image/png"
        else:
            assert image_url is not None
            image_data, mime_type = await _async_download_image(self.hass, image_url)

        if response.usage is not None:
            chat_log.async_trace(
                {
                    "stats": {
                        "input_tokens": response.usage.prompt_tokens,
                        "output_tokens": response.usage.completion_tokens,
                    }
                }
            )

        chat_log.async_add_assistant_content_without_tools(
            conversation.AssistantContent(
                agent_id=self.entity_id,
                content=response_text,
            )
        )

        return ai_task.GenImageTaskResult(
            image_data=image_data,
            conversation_id=chat_log.conversation_id,
            mime_type=mime_type,
            model=model,
        )

    async def _async_evaluate(
        self, task: ai_task.EvaluationTask
    ) -> ai_task.EvaluationTaskResult:
        """Handle an evaluate task."""
        client = self.entry.runtime_data
        # Agents saved before 1.3.0 stored no model and keep the one they used
        model = self.subentry.data.get(CONF_CHAT_MODEL, LEGACY_CHAT_MODEL)

        # Mistral has no API for decisions, the model estimates the
        # probabilities itself and has to report them in its answer
        text = _format_evaluation_request(task)
        content: str | list[dict[str, Any]] = text
        if task.attachments:
            if await async_model_supports_vision(self.hass, self.entry, model) is False:
                raise HomeAssistantError(
                    translation_domain=DOMAIN,
                    translation_key="model_does_not_support_vision",
                    translation_placeholders={"model": model},
                )
            files = await async_prepare_files_for_prompt(
                self.hass,
                [(a.path, a.mime_type) for a in task.attachments],
            )
            content = [{"type": "text", "text": text}, *files]

        reasoning = await async_model_supports_reasoning(self.hass, self.entry, model)
        model_args: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": EVALUATE_INSTRUCTIONS},
                {"role": "user", "content": content},
            ],
            "safe_prompt": self.subentry.data.get(
                CONF_SAFE_PROMPT, RECOMMENDED_SAFE_PROMPT
            ),
            **self._sampling_options(reasoning=reasoning),
            "response_format": _format_evaluation_output(task),
        }

        retries = 0
        while True:
            try:
                response = await client.chat.complete_async(**model_args)
                break
            except MistralAPIError as err:
                if err.status_code == 429 and retries < BACKOFF_MAX_RETRIES:
                    await async_backoff(retries, "evaluation")
                    retries += 1
                    continue
                if err.status_code == 401:
                    _LOGGER.error("Authentication error with Mistral: %s", err)
                    self.entry.async_start_reauth(self.hass)
                    raise HomeAssistantError(
                        "Authentication error with Mistral"
                    ) from err
                if (
                    err.status_code in (400, 422)
                    and model_args["response_format"].get("type") == "json_schema"
                ):
                    # Not every model or schema works with strict output
                    _LOGGER.warning(
                        "Mistral rejected the JSON schema for an evaluation, "
                        "retrying in JSON mode: %s",
                        err,
                    )
                    _use_json_mode(model_args)
                    continue
                _LOGGER.error("Error evaluating with Mistral: %s", err)
                raise HomeAssistantError(f"Error evaluating: {err.message}") from err
            except MISTRAL_CONNECTION_ERRORS as err:
                _LOGGER.error("Could not reach Mistral: %r", err)
                raise HomeAssistantError(
                    f"Could not reach Mistral: {str(err) or type(err).__name__}"
                ) from err

        if not response.choices:
            raise _invalid_evaluation()
        answer, _thinking = _split_delta_content(response.choices[0].message.content)
        try:
            data = json_loads(answer)
        except JSONDecodeError as err:
            _LOGGER.error(
                "Mistral returned probabilities that are not JSON: %s. Response: %s",
                err,
                answer,
            )
            raise _invalid_evaluation() from err
        return ai_task.EvaluationTaskResult(
            answers=_answers_from_response(task.questions, data)
        )
