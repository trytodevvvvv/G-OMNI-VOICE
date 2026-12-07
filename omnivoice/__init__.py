import warnings
from importlib.metadata import PackageNotFoundError, version

warnings.filterwarnings("ignore", module="torchaudio")
warnings.filterwarnings(
    "ignore",
    category=SyntaxWarning,
    message="invalid escape sequence",
    module="pydub.utils",
)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module="torch.distributed.algorithms.ddp_comm_hooks",
)

try:
    __version__ = version("omnivoice")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = ["OmniVoice", "OmniVoiceConfig", "OmniVoiceGenerationConfig"]

def __getattr__(name):
    if name == "OmniVoiceGenerationConfig":
        from omnivoice.models.config import OmniVoiceGenerationConfig
        globals()["OmniVoiceGenerationConfig"] = OmniVoiceGenerationConfig
        return OmniVoiceGenerationConfig
    if name in __all__:
        from omnivoice.models.omnivoice import (
            OmniVoice,
            OmniVoiceConfig,
            OmniVoiceGenerationConfig,
        )
        globals()["OmniVoice"] = OmniVoice
        globals()["OmniVoiceConfig"] = OmniVoiceConfig
        globals()["OmniVoiceGenerationConfig"] = OmniVoiceGenerationConfig
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
