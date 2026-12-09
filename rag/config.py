"""Runtime settings, read from environment variables (and a local .env file)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"
DEFAULT_LLM_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"

# "" means "don't send reasoning_effort at all", for models that reject the field.
REASONING_EFFORTS = ("", "none", "low", "high")


class ConfigError(RuntimeError):
    """Raised when a setting is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    embed_model: str = DEFAULT_EMBED_MODEL
    llm_model: str = DEFAULT_LLM_MODEL
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5
    expansion_reasoning: str = "none"
    answer_reasoning: str = "low"
    request_timeout: float = 60.0
    max_retries: int = 3

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ConfigError(
                "NVIDIA_API_KEY is not set. Set it as an environment variable, put it in a .env file "
                "(see .env.example), or set AWS_SECRET_ID to read it from AWS Secrets Manager. "
                "Keys are available at https://build.nvidia.com."
            )
        if self.chunk_size <= 0:
            raise ConfigError("RAG_CHUNK_SIZE must be greater than 0.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ConfigError("RAG_CHUNK_OVERLAP must be at least 0 and smaller than RAG_CHUNK_SIZE.")
        if self.top_k < 1:
            raise ConfigError("RAG_TOP_K must be at least 1.")
        for name, value in (
            ("LLM_EXPANSION_REASONING", self.expansion_reasoning),
            ("LLM_ANSWER_REASONING", self.answer_reasoning),
        ):
            if value not in REASONING_EFFORTS:
                raise ConfigError(f"{name} must be one of none, low, high or empty; got {value!r}.")
        if self.request_timeout <= 0:
            raise ConfigError("NVIDIA_TIMEOUT must be greater than 0.")
        if self.max_retries < 0:
            raise ConfigError("NVIDIA_MAX_RETRIES must be 0 or more.")

    @classmethod
    def from_env(cls, *, load_env_file: bool = True) -> Settings:
        """Build settings from the environment. Values already in the environment win over .env."""
        if load_env_file:
            try:
                from dotenv import load_dotenv
            except ImportError:  # python-dotenv is optional at runtime
                pass
            else:
                load_dotenv(override=False)

        return cls(
            api_key=os.getenv("NVIDIA_API_KEY", "").strip() or _api_key_from_aws(),
            base_url=os.getenv("NVIDIA_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/"),
            embed_model=os.getenv("EMBED_MODEL", DEFAULT_EMBED_MODEL).strip(),
            llm_model=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip(),
            chunk_size=_int_env("RAG_CHUNK_SIZE", 1000),
            chunk_overlap=_int_env("RAG_CHUNK_OVERLAP", 150),
            top_k=_int_env("RAG_TOP_K", 5),
            expansion_reasoning=os.getenv("LLM_EXPANSION_REASONING", "none").strip().lower(),
            answer_reasoning=os.getenv("LLM_ANSWER_REASONING", "low").strip().lower(),
            request_timeout=_float_env("NVIDIA_TIMEOUT", 60.0),
            max_retries=_int_env("NVIDIA_MAX_RETRIES", 3),
        )


def _api_key_from_aws() -> str:
    """Read the API key from AWS Secrets Manager when AWS_SECRET_ID is set, otherwise return "".

    Credentials come from boto3's normal chain. On EC2 that is the instance's IAM role, so no
    AWS keys or API keys are stored on the server or in the code.
    """
    secret_id = os.getenv("AWS_SECRET_ID", "").strip()
    if not secret_id:
        return ""
    try:
        import boto3
        from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError, NoRegionError
    except ImportError:
        raise ConfigError("AWS_SECRET_ID is set but boto3 is not installed. Run: pip install boto3") from None

    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or None
    try:
        response = boto3.client("secretsmanager", region_name=region).get_secret_value(SecretId=secret_id)
    except NoRegionError:
        raise ConfigError("AWS_SECRET_ID is set but no region is. Set AWS_REGION, e.g. ap-south-1.") from None
    except NoCredentialsError:
        raise ConfigError(
            "No AWS credentials were found to read the secret. On EC2, attach an IAM role to the instance; "
            "inside Docker, also set the instance's metadata hop limit to 2."
        ) from None
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "unknown error")
        raise ConfigError(
            f"Could not read secret '{secret_id}' from AWS Secrets Manager ({code}). Check the secret name and "
            "region, and that the IAM role allows secretsmanager:GetSecretValue on it."
        ) from None
    except BotoCoreError as exc:
        raise ConfigError(f"Could not reach AWS Secrets Manager: {exc}") from None
    return _parse_secret(response.get("SecretString") or "")


def _parse_secret(secret: str) -> str:
    """Accept either the bare key or a JSON object with an NVIDIA_API_KEY field (the console's key/value form)."""
    secret = secret.strip()
    if not secret.startswith("{"):
        return secret
    try:
        data = json.loads(secret)
    except ValueError:
        raise ConfigError("The AWS secret looks like JSON but could not be parsed.") from None
    value = data.get("NVIDIA_API_KEY") if isinstance(data, dict) else None
    if not value:
        raise ConfigError("The AWS secret is JSON but has no NVIDIA_API_KEY field.")
    return str(value).strip()


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number; got {raw!r}.") from None


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number; got {raw!r}.") from None
