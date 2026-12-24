# AGENTS.md

## Project

Home Assistant custom integration for Mistral AI providing conversation, AI
task, speech-to-text and text-to-speech entities; installed via HACS; requires
Home Assistant 2025.9+ (see hacs.json). README.md owns features, configuration,
model capabilities and troubleshooting — link to its sections instead of
duplicating their content here.

The domain `mistral_conversation` and the repo/folder names intentionally do
not match the display name "Mistral AI". Do not rename the domain, the repo,
or the folders; existing installs keep their entry/subentry titles and no
migration rewrites them.

Never hardcode version pins. The sources of truth are
`custom_components/mistral_conversation/manifest.json` (integration version,
`mistralai` requirement) and `.github/lint-requirements.txt` /
`.github/test-requirements.txt` (tooling pins).

## Architecture

Config-entry model: one parent entry per API key; each subentry is an
independently configured entity with its own model. The Mistral SDK client
lives in `entry.runtime_data`.

| File (in `custom_components/mistral_conversation/`) | Role |
| --- | --- |
| `__init__.py` | Config entry setup, subentry types `conversation` / `ai_task_data` / `stt` / `tts`, `generate_content` service, migrations; calls `ensure_sdk_importable()` at import time |
| `entity.py` | `MistralBaseLLMEntity`: chat-log handling, tool-call loop, streaming transforms, web search via the Conversations API, vision attachments, `async_backoff` |
| `ai_task.py` | Generate data/image + Decisions evaluate |
| `conversation.py` | Conversation agent entity |
| `stt.py` | Speech-to-text entity (Voxtral) |
| `tts.py` | Text-to-speech entity (Voxtral TTS) |
| `config_flow.py` | Config and subentry flows, model-first, `FALLBACK_*` model lists |
| `models.py` | Per-entry `/v1/models` cache, 1h TTL, vision capability lookup |
| `const.py` | Domain, config keys, recommended defaults, backoff settings |
| `errors.py` | `MistralAPIError`, `MISTRAL_CONNECTION_ERRORS` |
| `otel.py` + `_vendor/` | Bundled opentelemetry-api fallback for damaged installs |

Shared chat logic (tool-call loop, streaming transforms, backoff, JSON-mode
retry) lives in `entity.py` and is used by both `conversation.py` and
`ai_task.py` — change it there, not per entity. `tests/` mirrors the modules
(`test_speech.py` covers STT + TTS); `tests/requirements.py` prints the runtime
requirements the test harness does not install itself.

## Conventions

- Feature-detect any Home Assistant API newer than the hacs.json minimum
  (2025.9.0) instead of importing it unguarded: `getattr` with a default
  (e.g. `_FEATURE_EVALUATE` in ai_task.py) and lazy annotations
  (`from __future__ import annotations`). An unguarded reference crashes the
  import on older cores.
- Error handling when calling Mistral: 429 -> retry with `async_backoff`
  (entity.py) up to `BACKOFF_MAX_RETRIES`; 401 ->
  `entry.async_start_reauth(hass)` and raise `HomeAssistantError`; 400/422
  with a `json_schema` response_format -> retry once in JSON mode via
  `_use_json_mode`; network failures (`MISTRAL_CONNECTION_ERRORS` from
  errors.py) -> `HomeAssistantError`. Fail loudly rather than return a guess.
- Strings: every key in strings.json must exist in all seven
  translations/*.json with a genuine translation, never an English copy.
  tests/test_strings.py enforces identical key sets in CI, and that every
  `translation_key` used in code exists under `exceptions`.
- `_vendor/` is third-party code kept as published: never edit it, it is
  excluded from ruff (pyproject.toml), and updates follow `_vendor/README.md`.
- Tests: never install `pytest-homeassistant-custom-component` alongside
  `pytest-homeassistant`; the harness pins the Home Assistant release and
  `.github/test-requirements.txt` plus the output of `tests/requirements.py`
  must stay on the same release.

## Commands

- Lint: `pip install -r .github/lint-requirements.txt`, then `ruff check .`
  and `ruff format --check .` (CI: .github/workflows/lint.yml).
- Tests: Python 3.14 on Linux, macOS or WSL (Home Assistant does not run on
  Windows). `pip install -r .github/test-requirements.txt`, then
  `python tests/requirements.py > /tmp/requirements.txt && pip install -r /tmp/requirements.txt`,
  then `pytest` (CI: .github/workflows/test.yml). See README "Development"
  for details.
