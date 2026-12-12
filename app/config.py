"""Application configuration via environment variables and pydantic-settings."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Time-Series Anomaly Platform"
    app_env: str = "development"
    log_level: str = "INFO"

    firebase_project_id: str = "anamoly-a830a"
    firebase_credentials_path: str = ""
    firebase_database_id: str = "(default)"
    firebase_use_in_memory: bool = False

    # Firebase Web SDK configuration for the dashboard web app
    firebase_web_api_key: str = "AIzaSyCUa6o_l64ZjKbijDZ1RxzKtAKj-qGjExo"
    firebase_web_auth_domain: str = "anamoly-a830a.firebaseapp.com"
    firebase_web_storage_bucket: str = "anamoly-a830a.firebasestorage.app"
    firebase_web_messaging_sender_id: str = "709258856806"
    firebase_web_app_id: str = "1:709258856806:web:047f37be88f1df3379a0a7"
    firebase_web_measurement_id: str = "G-1Y1H5EHLWL"

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8000", "http://localhost:3000"]
    )
    max_request_size_bytes: int = 5 * 1024 * 1024  # 5 MiB

    scheduler_enabled: bool = False
    detection_interval_minutes: int = 60
    tuner_cron_hour: int = 2

    default_seed: int = 42
    cold_start_min_days: int = 14

    llm_enabled: bool = False
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str = ""
    llm_timeout_seconds: float = 10.0

    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    def firebase_web_config(self) -> dict[str, str]:
        """Return Firebase Web SDK configuration dictionary for frontend initialization."""
        return {
            "apiKey": self.firebase_web_api_key,
            "authDomain": self.firebase_web_auth_domain,
            "projectId": self.firebase_project_id,
            "storageBucket": self.firebase_web_storage_bucket,
            "messagingSenderId": self.firebase_web_messaging_sender_id,
            "appId": self.firebase_web_app_id,
            "measurementId": self.firebase_web_measurement_id,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
