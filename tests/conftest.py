"""Shared pytest setup: let the offline tests run on machines without GCP credentials.

Several app modules build Google Cloud clients at import time -- the Cloud SQL Connector in
models/database.py, the Cloud Tasks client in app/api/line_webhook.py, the Storage client in
app/services/storage_service.py, and the Gemini model objects in app/services/llm_service.py
(which need a project ID; without a .env file GCP_PROJECT_ID is empty and the Vertex AI SDK
falls back to google.auth.default() to find one). On a machine without Application Default
Credentials -- GitHub Actions, or a teammate who never ran
`gcloud auth application-default login` -- every one of those raises during collection,
before a single test runs, even though the tests stub every call that would actually use
the credentials.

When no real credentials are found, google.auth.default is replaced with a function that
returns anonymous credentials and a placeholder project, so the imports succeed. Tests
marked `requires_gcp` genuinely call Google Cloud and are skipped in that case instead of
failing with an auth error. When real credentials are present nothing is patched and every
test runs exactly as before.

pytest imports this file before collecting any test module in this directory, which is what
makes the patch land ahead of the app imports. Running a test file directly with
`python3 tests/xxx.py` bypasses it, so that mode still needs real credentials.
"""

import google.auth
import pytest
from google.auth.credentials import AnonymousCredentials
from google.auth.exceptions import DefaultCredentialsError

_PLACEHOLDER_PROJECT = "offline-test-project"


def _has_real_credentials() -> bool:
    try:
        google.auth.default()
    except DefaultCredentialsError:
        return False
    return True


HAS_REAL_GCP_CREDENTIALS = _has_real_credentials()

if not HAS_REAL_GCP_CREDENTIALS:

    def _anonymous_default(*args, **kwargs):
        return AnonymousCredentials(), _PLACEHOLDER_PROJECT

    google.auth.default = _anonymous_default


def pytest_report_header(config):
    if HAS_REAL_GCP_CREDENTIALS:
        return "GCP credentials: found -- running every test, including requires_gcp"
    return (
        "GCP credentials: not found -- using anonymous credentials; "
        "tests marked requires_gcp will be skipped"
    )


def pytest_collection_modifyitems(config, items):
    if HAS_REAL_GCP_CREDENTIALS:
        return
    skip = pytest.mark.skip(
        reason="needs Google Cloud credentials; run locally after "
        "`gcloud auth application-default login`"
    )
    for item in items:
        if "requires_gcp" in item.keywords:
            item.add_marker(skip)
