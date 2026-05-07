from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NF_", env_file=".env", extra="ignore")

    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 30
    jpeg_quality: int = 80
    default_mode: str = "hands"
    host: str = "127.0.0.1"
    port: int = 8000


settings = Settings()
