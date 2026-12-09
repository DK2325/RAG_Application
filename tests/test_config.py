import pytest

from rag.config import DEFAULT_EMBED_MODEL, DEFAULT_LLM_MODEL, ConfigError, Settings

ENV_VARS = (
    "NVIDIA_API_KEY", "NVIDIA_BASE_URL", "EMBED_MODEL", "LLM_MODEL", "RAG_CHUNK_SIZE", "RAG_CHUNK_OVERLAP",
    "RAG_TOP_K", "LLM_EXPANSION_REASONING", "LLM_ANSWER_REASONING", "NVIDIA_TIMEOUT", "NVIDIA_MAX_RETRIES",
    "AWS_SECRET_ID", "AWS_REGION", "AWS_DEFAULT_REGION",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_missing_key_is_a_clear_error():
    with pytest.raises(ConfigError, match="NVIDIA_API_KEY is not set"):
        Settings.from_env(load_env_file=False)


def test_defaults(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "  abc  ")
    settings = Settings.from_env(load_env_file=False)
    assert settings.api_key == "abc"
    assert settings.embed_model == DEFAULT_EMBED_MODEL
    assert settings.llm_model == DEFAULT_LLM_MODEL
    assert settings.expansion_reasoning == "none"
    assert settings.answer_reasoning == "low"


def test_overrides(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "abc")
    monkeypatch.setenv("LLM_MODEL", "some/model")
    monkeypatch.setenv("RAG_TOP_K", "8")
    monkeypatch.setenv("LLM_ANSWER_REASONING", "")
    monkeypatch.setenv("NVIDIA_BASE_URL", "https://example.test/v1/")
    settings = Settings.from_env(load_env_file=False)
    assert settings.llm_model == "some/model"
    assert settings.top_k == 8
    assert settings.answer_reasoning == ""
    assert settings.base_url == "https://example.test/v1"


@pytest.mark.parametrize(
    "name, value, message",
    [
        ("RAG_TOP_K", "zero", "whole number"),
        ("RAG_TOP_K", "0", "at least 1"),
        ("RAG_CHUNK_OVERLAP", "5000", "smaller than RAG_CHUNK_SIZE"),
        ("LLM_ANSWER_REASONING", "max", "none, low, high"),
        ("NVIDIA_TIMEOUT", "-1", "greater than 0"),
    ],
)
def test_invalid_values(monkeypatch, name, value, message):
    monkeypatch.setenv("NVIDIA_API_KEY", "abc")
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(load_env_file=False)


# --- AWS Secrets Manager ------------------------------------------------------------------


class FakeSecretsManager:
    def __init__(self, secret_string=None, error=None):
        self.secret_string = secret_string
        self.error = error
        self.requested = []

    def get_secret_value(self, SecretId):
        self.requested.append(SecretId)
        if self.error:
            raise self.error
        return {"SecretString": self.secret_string}


@pytest.fixture
def fake_aws(monkeypatch):
    boto3 = pytest.importorskip("boto3")
    calls = {}

    def install(**kwargs):
        client = FakeSecretsManager(**kwargs)

        def fake_client(service, region_name=None):
            calls.update(service=service, region=region_name)
            return client

        monkeypatch.setattr(boto3, "client", fake_client)
        return client, calls

    return install


def test_reads_plain_key_from_secrets_manager(monkeypatch, fake_aws):
    client, calls = fake_aws(secret_string="nvapi-from-aws\n")
    monkeypatch.setenv("AWS_SECRET_ID", "rag/nvidia")
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    assert Settings.from_env(load_env_file=False).api_key == "nvapi-from-aws"
    assert client.requested == ["rag/nvidia"]
    assert calls == {"service": "secretsmanager", "region": "ap-south-1"}


def test_reads_key_value_secret_from_secrets_manager(monkeypatch, fake_aws):
    fake_aws(secret_string='{"NVIDIA_API_KEY": "nvapi-json"}')
    monkeypatch.setenv("AWS_SECRET_ID", "rag/nvidia")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    assert Settings.from_env(load_env_file=False).api_key == "nvapi-json"


def test_environment_key_wins_over_secrets_manager(monkeypatch, fake_aws):
    client, _ = fake_aws(secret_string="nvapi-from-aws")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-env")
    monkeypatch.setenv("AWS_SECRET_ID", "rag/nvidia")
    assert Settings.from_env(load_env_file=False).api_key == "nvapi-env"
    assert client.requested == []


def test_json_secret_without_the_field_is_an_error(monkeypatch, fake_aws):
    fake_aws(secret_string='{"OTHER": "x"}')
    monkeypatch.setenv("AWS_SECRET_ID", "rag/nvidia")
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    with pytest.raises(ConfigError, match="no NVIDIA_API_KEY field"):
        Settings.from_env(load_env_file=False)


def test_access_denied_explains_the_iam_role(monkeypatch, fake_aws):
    from botocore.exceptions import ClientError

    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "nope"}}, "GetSecretValue")
    fake_aws(error=denied)
    monkeypatch.setenv("AWS_SECRET_ID", "rag/nvidia")
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    with pytest.raises(ConfigError, match="AccessDeniedException.*secretsmanager:GetSecretValue"):
        Settings.from_env(load_env_file=False)


def test_missing_credentials_mentions_the_instance_role(monkeypatch, fake_aws):
    from botocore.exceptions import NoCredentialsError

    fake_aws(error=NoCredentialsError())
    monkeypatch.setenv("AWS_SECRET_ID", "rag/nvidia")
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    with pytest.raises(ConfigError, match="IAM role"):
        Settings.from_env(load_env_file=False)
