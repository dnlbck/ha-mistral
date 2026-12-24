"""Tests for the Mistral AI task entity."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import voluptuous as vol
from homeassistant.components import ai_task, conversation
from homeassistant.components.ai_task.const import DATA_COMPONENT
from homeassistant.config_entries import SOURCE_REAUTH
from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import Context, HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import selector
from homeassistant.helpers.chat_session import async_get_chat_session
from mistralai.client import models
from pytest_homeassistant.common import MockConfigEntry

from custom_components.mistral_conversation.ai_task import (
    EVALUATE_INSTRUCTIONS,
    IMAGE_GENERATION_INSTRUCTIONS,
    _answers_from_response,
    _evaluation_labels,
    _format_evaluation_output,
    _format_evaluation_request,
    _probabilities,
)
from custom_components.mistral_conversation.const import DOMAIN, RECOMMENDED_IMAGE_MODEL
from custom_components.mistral_conversation.entity import MistralBaseLLMEntity

from .conftest import api_error, completion_response, text_stream

ENTITY_ID = "ai_task.mistral_ai_task"

STRUCTURE = vol.Schema(
    {
        vol.Required("temperature", description="Outside temperature"): (
            selector.selector({"number": {"min": -40, "max": 60}})
        ),
        vol.Optional("summary"): selector.selector({"text": {}}),
    }
)

# Home Assistant 2026.11 added Decisions with ai_task.async_evaluate
requires_evaluate = pytest.mark.skipif(
    not hasattr(ai_task, "async_evaluate"),
    reason="Home Assistant 2026.11 or newer is needed",
)

STATE = "Your package was left at the front door."

QUESTIONS: dict[str, dict[str, Any]] = {
    "delivered": {"type": "noul", "instructions": "Has the package arrived?"},
    "location": {
        "type": "choice",
        "instructions": "Where was the package left?",
        "criteria": {"door": "At the front door", "other": "Somewhere else"},
    },
    "attention": {
        "type": "score",
        "instructions": "How urgently does this delivery need attention?",
        "criteria": [
            "No action needed",
            "Action needed soon",
            "Immediate action needed",
        ],
    },
}

# What the model reports for the questions above
REPORTED = {
    "delivered": {"yes": 0.97, "no": 0.03},
    "location": {"door": 0.9, "other": 0.1},
    "attention": {"0": 0.9, "1": 0.05, "2": 0.05},
}

# A task as the entity receives it, for tests that need no Home Assistant 2026.11
TASK = SimpleNamespace(
    name="Check delivery", questions=QUESTIONS, state=STATE, attachments=None
)


async def _evaluate(hass: HomeAssistant) -> ai_task.EvaluationTaskResult:
    return await ai_task.async_evaluate(
        hass,
        task_name="Check delivery",
        entity_id=ENTITY_ID,
        state=STATE,
        questions=QUESTIONS,
    )


async def _generate_structured(hass: HomeAssistant) -> ai_task.GenDataTaskResult:
    return await ai_task.async_generate_data(
        hass,
        task_name="Weather report",
        entity_id=ENTITY_ID,
        instructions="Report the weather",
        structure=STRUCTURE,
    )


async def test_generate_text(
    hass: HomeAssistant, mock_client: MagicMock, setup_integration: MockConfigEntry
) -> None:
    """Without a structure the answer is returned as text."""
    mock_client.chat.stream_async = AsyncMock(return_value=text_stream("Sunny."))

    result = await ai_task.async_generate_data(
        hass, task_name="Weather", entity_id=ENTITY_ID, instructions="Weather?"
    )

    assert result.data == "Sunny."
    assert "response_format" not in mock_client.chat.stream_async.call_args.kwargs


async def test_structure_is_sent_as_json_schema(
    hass: HomeAssistant, mock_client: MagicMock, setup_integration: MockConfigEntry
) -> None:
    """The requested structure reaches the model as a strict JSON schema."""
    mock_client.chat.stream_async = AsyncMock(
        return_value=text_stream('{"temperature": 21.5, "summary": "Mild"}')
    )

    result = await _generate_structured(hass)

    assert result.data == {"temperature": 21.5, "summary": "Mild"}
    kwargs = mock_client.chat.stream_async.call_args.kwargs
    assert kwargs["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "weather_report",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "temperature": {
                        "type": "number",
                        "minimum": -40.0,
                        "maximum": 60.0,
                        "description": "Outside temperature",
                    },
                    "summary": {"type": "string"},
                },
                "required": ["temperature"],
                "additionalProperties": False,
            },
        },
    }
    # The SDK validates every request like this before sending it
    models.ChatCompletionStreamRequest(**kwargs)


async def test_structure_falls_back_to_json_mode(
    hass: HomeAssistant, mock_client: MagicMock, setup_integration: MockConfigEntry
) -> None:
    """A model that refuses the schema is asked again in plain JSON mode."""
    requests: list[dict[str, Any]] = []

    async def stream_async(**kwargs: Any) -> Any:
        requests.append({**kwargs, "messages": list(kwargs["messages"])})
        if len(requests) == 1:
            raise api_error(400, "json_schema is not supported by this model")
        return text_stream('{"temperature": 3}')

    mock_client.chat.stream_async = AsyncMock(side_effect=stream_async)

    result = await _generate_structured(hass)

    assert result.data == {"temperature": 3}
    assert requests[0]["response_format"]["type"] == "json_schema"
    assert requests[1]["response_format"] == {"type": "json_object"}
    system_message = requests[1]["messages"][0]
    assert system_message["role"] == "system"
    assert '"temperature"' in system_message["content"]
    assert [message["role"] for message in requests[1]["messages"]].count("system") == 1


async def test_invalid_json_is_an_error(
    hass: HomeAssistant, mock_client: MagicMock, setup_integration: MockConfigEntry
) -> None:
    """An answer that is not JSON fails the task instead of returning garbage."""
    mock_client.chat.stream_async = AsyncMock(return_value=text_stream("not json"))

    with pytest.raises(HomeAssistantError, match="structured response"):
        await _generate_structured(hass)


async def test_generate_image(
    hass: HomeAssistant, mock_client: MagicMock, setup_integration: MockConfigEntry
) -> None:
    """An image is generated with the dedicated image model and downloaded."""
    mock_client.beta.conversations.start_async = AsyncMock(
        return_value=models.ConversationResponse.model_validate(
            {
                "conversation_id": "conv-1",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
                "outputs": [
                    {
                        "type": "tool.execution",
                        "name": "image_generation",
                        "arguments": "{}",
                        "object": "entry",
                        "id": "tool-1",
                    },
                    {
                        "type": "message.output",
                        "content": [
                            {"type": "text", "text": "Here is your image."},
                            {
                                "type": "tool_file",
                                "tool": "image_generation",
                                "file_id": "file-1",
                                "file_type": "png",
                            },
                        ],
                    },
                ],
            }
        )
    )
    mock_client.files.download_async = AsyncMock(
        return_value=SimpleNamespace(aread=AsyncMock(return_value=b"PNG-DATA"))
    )

    entity = hass.data[DATA_COMPONENT].get_entity(ENTITY_ID)
    with async_get_chat_session(hass, context=Context()) as session:
        result = await entity.internal_async_generate_image(
            session,
            ai_task.GenImageTask(name="Lighthouse", instructions="A lighthouse"),
        )

    assert result.image_data == b"PNG-DATA"
    assert result.mime_type == "image/png"
    assert result.model == RECOMMENDED_IMAGE_MODEL
    kwargs = mock_client.beta.conversations.start_async.call_args.kwargs
    assert kwargs == {
        "model": RECOMMENDED_IMAGE_MODEL,
        "inputs": "A lighthouse",
        "instructions": IMAGE_GENERATION_INSTRUCTIONS,
        "tools": [{"type": "image_generation"}],
        "store": False,
    }
    models.ConversationRequest(**kwargs)
    mock_client.files.download_async.assert_awaited_once_with(file_id="file-1")


@pytest.mark.parametrize("as_chunks", [False, True], ids=["string", "text-chunk"])
async def test_generate_image_from_markdown_url(
    hass: HomeAssistant,
    mock_client: MagicMock,
    setup_integration: MockConfigEntry,
    aioclient_mock: Any,
    as_chunks: bool,
) -> None:
    """A Markdown image URL is downloaded when Mistral returns no file chunk."""
    url = "https://images.example.test/blue-circle.jpg?sig=a%3D&se=2026"
    text = f"Here is your image:\n\n![Blue circle]({url})"
    content: Any = [{"type": "text", "text": text}] if as_chunks else text
    mock_client.beta.conversations.start_async = AsyncMock(
        return_value=models.ConversationResponse.model_validate(
            {
                "conversation_id": "conv-1",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
                "outputs": [
                    {"type": "message.output", "content": content},
                ],
            }
        )
    )
    mock_client.files.download_async = AsyncMock()
    aioclient_mock.get(
        url, content=b"JPEG-DATA", headers={"Content-Type": "image/jpeg"}
    )

    entity = hass.data[DATA_COMPONENT].get_entity(ENTITY_ID)
    with async_get_chat_session(hass, context=Context()) as session:
        result = await entity.internal_async_generate_image(
            session,
            ai_task.GenImageTask(name="Lighthouse", instructions="A lighthouse"),
        )

    assert result.image_data == b"JPEG-DATA"
    assert result.mime_type == "image/jpeg"
    assert result.model == RECOMMENDED_IMAGE_MODEL
    mock_client.files.download_async.assert_not_awaited()
    assert aioclient_mock.call_count == 1


async def test_generate_image_from_image_url_chunk(
    hass: HomeAssistant,
    mock_client: MagicMock,
    setup_integration: MockConfigEntry,
    aioclient_mock: Any,
) -> None:
    """A structured image URL chunk is downloaded like a Markdown URL."""
    url = "https://images.example.test/blue-circle.png"
    mock_client.beta.conversations.start_async = AsyncMock(
        return_value=models.ConversationResponse.model_validate(
            {
                "conversation_id": "conv-1",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
                "outputs": [
                    {
                        "type": "message.output",
                        "content": [
                            {"type": "text", "text": "Here is your image."},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    }
                ],
            }
        )
    )
    mock_client.files.download_async = AsyncMock()
    aioclient_mock.get(url, content=b"PNG-DATA", headers={"Content-Type": "image/png"})

    entity = hass.data[DATA_COMPONENT].get_entity(ENTITY_ID)
    with async_get_chat_session(hass, context=Context()) as session:
        result = await entity.internal_async_generate_image(
            session,
            ai_task.GenImageTask(name="Lighthouse", instructions="A lighthouse"),
        )

    assert result.image_data == b"PNG-DATA"
    assert result.mime_type == "image/png"
    mock_client.files.download_async.assert_not_awaited()
    assert aioclient_mock.call_count == 1


async def test_generate_image_rejects_non_image_download(
    hass: HomeAssistant,
    mock_client: MagicMock,
    setup_integration: MockConfigEntry,
    aioclient_mock: Any,
) -> None:
    """A URL that does not return an image fails instead of returning its body."""
    url = "https://images.example.test/not-an-image.txt"
    mock_client.beta.conversations.start_async = AsyncMock(
        return_value=models.ConversationResponse.model_validate(
            {
                "conversation_id": "conv-1",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
                "outputs": [
                    {
                        "type": "message.output",
                        "content": f"![Not an image]({url})",
                    }
                ],
            }
        )
    )
    aioclient_mock.get(
        url, content=b"not an image", headers={"Content-Type": "text/plain"}
    )

    entity = hass.data[DATA_COMPONENT].get_entity(ENTITY_ID)
    with (
        async_get_chat_session(hass, context=Context()) as session,
        pytest.raises(HomeAssistantError, match="non-image response"),
    ):
        await entity.internal_async_generate_image(
            session,
            ai_task.GenImageTask(name="Lighthouse", instructions="A lighthouse"),
        )


async def test_generate_image_rejects_response_without_image(
    hass: HomeAssistant, mock_client: MagicMock, setup_integration: MockConfigEntry
) -> None:
    """A response without an image fails instead of returning empty data."""
    mock_client.beta.conversations.start_async = AsyncMock(
        return_value=models.ConversationResponse.model_validate(
            {
                "conversation_id": "conv-1",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
                "outputs": [
                    {
                        "type": "message.output",
                        "content": [{"type": "text", "text": "No image was made."}],
                    }
                ],
            }
        )
    )
    mock_client.files.download_async = AsyncMock()

    entity = hass.data[DATA_COMPONENT].get_entity(ENTITY_ID)
    with (
        async_get_chat_session(hass, context=Context()) as session,
        pytest.raises(HomeAssistantError, match="Response did not include an image"),
    ):
        await entity.internal_async_generate_image(
            session,
            ai_task.GenImageTask(name="Lighthouse", instructions="A lighthouse"),
        )

    mock_client.files.download_async.assert_not_awaited()


def test_evaluation_labels() -> None:
    """Each question type is decided between its own answers."""
    assert _evaluation_labels(QUESTIONS["delivered"]) == ("yes", "no")
    assert _evaluation_labels(QUESTIONS["location"]) == ("door", "other")
    assert _evaluation_labels(QUESTIONS["attention"]) == ("0", "1", "2")


def test_evaluation_output_is_a_strict_schema() -> None:
    """Every question and every answer is a required key of the JSON schema."""
    output = _format_evaluation_output(TASK)

    assert output["type"] == "json_schema"
    assert output["json_schema"]["name"] == "check_delivery"
    assert output["json_schema"]["strict"] is True
    schema = output["json_schema"]["schema"]
    assert schema["required"] == list(QUESTIONS)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["delivered"] == {
        "type": "object",
        "description": "Has the package arrived?",
        "properties": {"yes": {"type": "number"}, "no": {"type": "number"}},
        "required": ["yes", "no"],
        "additionalProperties": False,
    }
    location = schema["properties"]["location"]
    assert location["required"] == ["door", "other"]
    assert location["properties"]["door"] == {
        "type": "number",
        "description": "At the front door",
    }
    attention = schema["properties"]["attention"]
    assert attention["properties"]["2"] == {
        "type": "number",
        "description": "Immediate action needed",
    }


def test_evaluation_request_describes_the_questions() -> None:
    """The model is told what to decide and what it may answer."""
    text = _format_evaluation_request(TASK)

    assert "Task: Check delivery" in text
    assert f"Information:\n{STATE}" in text
    assert "- delivered: Has the package arrived?" in text
    assert "Possible answers: yes, no" in text
    assert "- location: Where was the package left?" in text
    assert "    door: At the front door" in text
    assert "- attention: How urgently does this delivery need attention?" in text
    assert "Possible answers from lowest to highest:" in text
    assert "    2: Immediate action needed" in text


def test_evaluation_request_prints_structured_state() -> None:
    """State that is not text is sent as JSON."""
    task = SimpleNamespace(
        name="Sensor check",
        questions=QUESTIONS,
        state={"temperature": 21.5, "alarm": False},
        attachments=None,
    )

    text = _format_evaluation_request(task)

    assert '"temperature": 21.5' in text
    assert '"alarm": false' in text


def test_evaluation_request_without_state_omits_information() -> None:
    """A task with only attachments does not describe the state as null."""
    task = SimpleNamespace(
        name="Camera check", questions=QUESTIONS, state=None, attachments=None
    )

    text = _format_evaluation_request(task)

    assert "Information" not in text
    assert "null" not in text
    assert "- delivered: Has the package arrived?" in text


def test_reported_weights_become_probabilities() -> None:
    """Weights are scaled to add up to 1, whatever does not count is 0."""
    assert _probabilities({"yes": 60, "no": 20}, ("yes", "no")) == pytest.approx(
        {"yes": 0.75, "no": 0.25}
    )
    # Negative values, unknown answers and non-numeric values carry no weight
    assert _probabilities(
        {"yes": -5, "no": "1", "maybe": 100}, ("yes", "no")
    ) == pytest.approx({"yes": 0.0, "no": 1.0})
    assert _probabilities({"door": 0.4}, ("door", "other")) == pytest.approx(
        {"door": 1.0, "other": 0.0}
    )


@pytest.mark.parametrize(
    ("data", "reasoning", "expected_temperature"),
    [
        ({"temperature": 0.2}, False, 0.2),
        ({"temperature": 0.2}, None, 0.2),
        ({"temperature": 0.2}, True, None),
        ({"temperature": 0.2, "reasoning_effort": "high"}, False, None),
    ],
)
def test_sampling_temperature_matches_model_capabilities(
    data: dict[str, Any],
    reasoning: bool | None,
    expected_temperature: float | None,
) -> None:
    """Temperature is omitted only when Mistral requires it."""
    entity = SimpleNamespace(subentry=SimpleNamespace(data=data))
    sampling = MistralBaseLLMEntity._sampling_options(entity, reasoning=reasoning)
    if expected_temperature is None:
        assert "temperature" not in sampling
    else:
        assert sampling["temperature"] == expected_temperature
    if data.get("reasoning_effort"):
        assert sampling["reasoning_effort"] == data["reasoning_effort"]


@pytest.mark.parametrize(
    "reported",
    [None, "yes", {"yes": 0, "no": 0}, {"yes": -1, "no": -1}, {"yes": "high"}],
    ids=["missing", "not an object", "all zero", "all negative", "not numbers"],
)
def test_answers_without_weight_are_an_error(reported: Any) -> None:
    """A decision is never made up from probabilities that are not there."""
    with pytest.raises(HomeAssistantError) as err:
        _probabilities(reported, ("yes", "no"))
    assert err.value.translation_key == "evaluation_invalid_response"


@requires_evaluate
def test_reported_probabilities_become_answers() -> None:
    """Each question type gets the answer Home Assistant expects."""
    answers = _answers_from_response(QUESTIONS, REPORTED)

    assert answers["delivered"].type == "noul"
    assert answers["delivered"].noul == pytest.approx(0.97)
    assert answers["location"].type == "choice"
    assert answers["location"].choice == "door"
    assert answers["location"].probabilities == pytest.approx(
        {"door": 0.9, "other": 0.1}
    )
    assert answers["attention"].type == "score"
    # The expected level: 0 x 0.9 + 1 x 0.05 + 2 x 0.05
    assert answers["attention"].score == pytest.approx(0.15)
    assert answers["attention"].probabilities == pytest.approx([0.9, 0.05, 0.05])


@requires_evaluate
async def test_entity_answers_decisions(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    """Home Assistant lists the entity under Decisions."""
    entity = hass.data[DATA_COMPONENT].get_entity(ENTITY_ID)
    features = (
        ai_task.AITaskEntityFeature.GENERATE_DATA
        | ai_task.AITaskEntityFeature.GENERATE_IMAGE
        | ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
        | ai_task.AITaskEntityFeature.EVALUATE
    )
    assert entity.supported_features == features
    assert hass.states.get(ENTITY_ID).attributes["supported_features"] == int(features)


@requires_evaluate
async def test_evaluate(
    hass: HomeAssistant, mock_client: MagicMock, setup_integration: MockConfigEntry
) -> None:
    """Each question is answered from the probabilities the model reported."""
    mock_client.chat.complete_async = AsyncMock(
        return_value=completion_response(json.dumps(REPORTED))
    )

    result = await _evaluate(hass)

    answers = result.as_dict()["answers"]
    assert list(answers) == list(QUESTIONS)
    assert answers["delivered"].keys() == {"noul", "type"}
    assert answers["delivered"]["noul"] == pytest.approx(0.97)
    assert answers["location"]["type"] == "choice"
    assert answers["location"]["choice"] == "door"
    assert answers["location"]["probabilities"] == pytest.approx(
        {"door": 0.9, "other": 0.1}
    )
    assert answers["attention"]["type"] == "score"
    assert answers["attention"]["score"] == pytest.approx(0.15)
    assert answers["attention"]["probabilities"] == pytest.approx([0.9, 0.05, 0.05])
    assert hass.states.get(ENTITY_ID).state not in (STATE_UNKNOWN, STATE_UNAVAILABLE)

    kwargs = mock_client.chat.complete_async.call_args.kwargs
    assert kwargs["model"] == "mistral-large-4"
    assert kwargs["messages"][0] == {"role": "system", "content": EVALUATE_INSTRUCTIONS}
    user_message = kwargs["messages"][1]
    assert user_message["role"] == "user"
    assert STATE in user_message["content"]
    assert "Where was the package left?" in user_message["content"]
    assert kwargs["response_format"] == _format_evaluation_output(TASK)
    # The agent's sampling settings apply, the recommended ones here
    assert kwargs["safe_prompt"] is False
    assert kwargs["max_tokens"] == 3000
    assert kwargs["top_p"] == 1.0
    assert "temperature" not in kwargs
    assert "reasoning_effort" not in kwargs
    # The SDK validates every request like this before sending it
    models.ChatCompletionRequest(**kwargs)


@requires_evaluate
async def test_evaluate_falls_back_to_json_mode(
    hass: HomeAssistant, mock_client: MagicMock, setup_integration: MockConfigEntry
) -> None:
    """A model that refuses the schema is asked again in plain JSON mode."""
    requests: list[dict[str, Any]] = []

    async def complete_async(**kwargs: Any) -> Any:
        requests.append({**kwargs, "messages": [dict(m) for m in kwargs["messages"]]})
        if len(requests) == 1:
            raise api_error(400, "json_schema is not supported by this model")
        return completion_response(json.dumps(REPORTED))

    mock_client.chat.complete_async = AsyncMock(side_effect=complete_async)

    result = await _evaluate(hass)

    assert result.answers["delivered"].noul == pytest.approx(0.97)
    assert requests[0]["response_format"]["type"] == "json_schema"
    assert requests[1]["response_format"] == {"type": "json_object"}
    system_message = requests[1]["messages"][0]
    assert system_message["role"] == "system"
    assert '"delivered"' in system_message["content"]


@requires_evaluate
async def test_evaluate_sends_image_attachments(
    hass: HomeAssistant,
    mock_client: MagicMock,
    setup_integration: MockConfigEntry,
    tmp_path: Path,
) -> None:
    """An attached image is sent to the model next to the questions."""
    image = tmp_path / "snapshot.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 16)
    mock_client.chat.complete_async = AsyncMock(
        return_value=completion_response(json.dumps(REPORTED))
    )
    entity = hass.data[DATA_COMPONENT].get_entity(ENTITY_ID)

    result = await entity.internal_async_evaluate(
        ai_task.EvaluationTask(
            name="Check delivery",
            questions=QUESTIONS,
            state=STATE,
            attachments=[
                conversation.Attachment(
                    media_content_id="media-source://camera/front_door",
                    mime_type="image/png",
                    path=image,
                )
            ],
        )
    )

    assert result.answers["delivered"].noul == pytest.approx(0.97)
    kwargs = mock_client.chat.complete_async.call_args.kwargs
    content = kwargs["messages"][1]["content"]
    assert content[0] == {"type": "text", "text": _format_evaluation_request(TASK)}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"].startswith("data:image/png;base64,")
    models.ChatCompletionRequest(**kwargs)


@requires_evaluate
async def test_evaluate_rejects_images_for_a_text_only_model(
    hass: HomeAssistant,
    mock_client: MagicMock,
    setup_integration: MockConfigEntry,
    tmp_path: Path,
) -> None:
    """A model without vision cannot look at attachments."""
    image = tmp_path / "snapshot.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 16)
    mock_client.chat.complete_async = AsyncMock(
        return_value=completion_response(json.dumps(REPORTED))
    )
    entity = hass.data[DATA_COMPONENT].get_entity(ENTITY_ID)
    task = ai_task.EvaluationTask(
        name="Check delivery",
        questions=QUESTIONS,
        state=STATE,
        attachments=[
            conversation.Attachment(
                media_content_id="media-source://camera/front_door",
                mime_type="image/png",
                path=image,
            )
        ],
    )

    with (
        patch(
            "custom_components.mistral_conversation.ai_task.async_model_supports_vision",
            new_callable=AsyncMock,
            return_value=False,
        ),
        pytest.raises(HomeAssistantError) as err,
    ):
        await entity.internal_async_evaluate(task)

    assert err.value.translation_key == "model_does_not_support_vision"
    mock_client.chat.complete_async.assert_not_awaited()


@requires_evaluate
@pytest.mark.parametrize(
    "answer",
    [
        "not json",
        json.dumps({"delivered": {"yes": 0.9, "no": 0.1}}),
        json.dumps({**REPORTED, "location": {"elsewhere": 1}}),
    ],
    ids=["not JSON", "question missing", "answer missing"],
)
async def test_evaluate_without_usable_probabilities_is_an_error(
    hass: HomeAssistant,
    mock_client: MagicMock,
    setup_integration: MockConfigEntry,
    answer: str,
) -> None:
    """The automation fails instead of acting on a made-up decision."""
    mock_client.chat.complete_async = AsyncMock(
        return_value=completion_response(answer)
    )

    with pytest.raises(HomeAssistantError) as err:
        await _evaluate(hass)

    assert err.value.translation_key == "evaluation_invalid_response"


@requires_evaluate
@pytest.mark.parametrize(
    ("error", "message"),
    [
        (api_error(500, "Internal error"), "Error evaluating"),
        (httpx.ConnectError("No route to host"), "Could not reach Mistral"),
        (api_error(401, "Unauthorized"), "Authentication error with Mistral"),
    ],
    ids=["server error", "network down", "invalid key"],
)
async def test_evaluate_reports_api_errors(
    hass: HomeAssistant,
    mock_client: MagicMock,
    setup_integration: MockConfigEntry,
    error: Exception,
    message: str,
) -> None:
    """API and network failures are raised, an invalid key starts reauth."""
    mock_client.chat.complete_async = AsyncMock(side_effect=error)

    with pytest.raises(HomeAssistantError, match=message):
        await _evaluate(hass)

    reauth_flows = [
        flow
        for flow in hass.config_entries.flow.async_progress_by_handler(DOMAIN)
        if flow["context"]["source"] == SOURCE_REAUTH
    ]
    assert bool(reauth_flows) is ("Authentication" in message)


@requires_evaluate
async def test_evaluate_retries_after_rate_limit(
    hass: HomeAssistant, mock_client: MagicMock, setup_integration: MockConfigEntry
) -> None:
    """A 429 answer is retried after a pause."""
    mock_client.chat.complete_async = AsyncMock(
        side_effect=[
            api_error(429, "Too many requests"),
            completion_response(json.dumps(REPORTED)),
        ]
    )

    with patch(
        "custom_components.mistral_conversation.entity.asyncio.sleep"
    ) as mock_sleep:
        result = await _evaluate(hass)

    assert result.answers["delivered"].noul == pytest.approx(0.97)
    assert mock_sleep.await_count == 1
    assert mock_client.chat.complete_async.await_count == 2
