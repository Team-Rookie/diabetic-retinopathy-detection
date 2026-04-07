import os
from pathlib import Path
from typing import Any, Optional
from dotenv import load_dotenv, set_key
from .logging import setup_logging

# ASCII COLORS
RESET = "\033[0m"
BOLD = "\033[1m"
FG_RED = "\033[31m"
FG_WHITE = "\033[97m"
FG_GREEN = "\033[32m"
FG_YELLOW = "\033[33m"

ENV_PATH = str(Path(__file__).resolve().parents[2] / ".env")
logger = setup_logging(name="core.utils", level="INFO")


_logger = setup_logging(name="core.model_loader", level="INFO")


class EnvManager:
    path: Path = Path(ENV_PATH).resolve()
    _loaded = False

    @classmethod
    def _ensure_loaded(cls, force: bool = True):
        if not cls._loaded or force:
            if cls.path.exists():
                load_dotenv(cls.path, override=False)
            cls._loaded = True

    @classmethod
    def get(
        cls, key: str, default: str | None = None, *, force_reload: bool = True
    ) -> str | None:
        cls._ensure_loaded(force=force_reload)
        return os.getenv(key, default)

    @classmethod
    def set(cls, key: str, value: str) -> None:
        try:
            if not cls.path.exists():
                cls.path.touch()
            set_key(str(cls.path), key, value)
            cls._loaded = False  # force reload next time
        except Exception as e:
            raise RuntimeError(f"Failed to set environment variable '{key}': {e}")

    @classmethod
    def unset(cls, key: str) -> None:
        if cls.path.exists():
            lines = cls.path.read_text().splitlines()
            new_lines = [line for line in lines if not line.startswith(f"{key}=")]
            cls.path.write_text("\n".join(new_lines))
        os.environ.pop(key, None)
        cls._loaded = False


def standard_response(
    success: bool,
    error: Optional[str] = None,
    data: Optional[Any] = None,
    status_code: int | None = None,
) -> dict[str, Any]:
    return {
        "success": bool(success),
        "error": error if not success else None,
        "data": data if success else None,
        "status_code": status_code,
    }
