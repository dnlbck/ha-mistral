# Bundled opentelemetry-api

A copy of the `opentelemetry` package from [opentelemetry-api][] 1.46.1 on PyPI,
kept as published. The Mistral SDK imports it unconditionally and Home Assistant
shares one install of it between all integrations, so `../otel.py` loads modules
from this copy when the installed package cannot provide them. On a healthy
install this directory is never used.

- Wheel: `opentelemetry_api-1.46.1-py3-none-any.whl`
- SHA-256: `d1250d198381c8e55dc42239e073a9c413cd4149281419971ab766f9e8e2e4b5`
- License: Apache-2.0, see [LICENSE](LICENSE)

To update, download the new wheel, check its SHA-256 against the digest PyPI
lists, and replace `opentelemetry/` with the `opentelemetry/` entries of the
wheel and `LICENSE` with the one in its `licenses/` directory. The SDK must keep
accepting the version: it lists `opentelemetry-api` in its requirements.

[opentelemetry-api]: https://pypi.org/project/opentelemetry-api/1.46.1/
