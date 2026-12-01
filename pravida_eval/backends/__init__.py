from .base import (  # noqa: F401
    Backend,
    EndpointNotAllowed,
    FatalBackendError,
    GenRequest,
    GenResponse,
    NonRetryableFailure,
    TransportError,
)
from .mock import MockBackend  # noqa: F401
from .openai_compat import LlamaCppServerBackend, MLXLMServerBackend, OpenAICompatBackend  # noqa: F401
from .pravida_gateway import PravidaEngineV03DirectBackend, PravidaGatewayV02Backend  # noqa: F401


def make_backend(cfg: dict) -> Backend:
    # keys starting with "_" are comments (and keep test-only constructor args out of config files)
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    kind = cfg["kind"]
    if kind == "mock":
        return MockBackend(**{k: v for k, v in cfg.items() if k != "kind"})
    cls = {
        "openai_compatible": OpenAICompatBackend,
        "mlx_lm_server": MLXLMServerBackend,
        "llama_cpp_server": LlamaCppServerBackend,
        "pravida_gateway_v02": PravidaGatewayV02Backend,
        "pravida_engine_v03_direct": PravidaEngineV03DirectBackend,
    }[kind]
    return cls(**{k: v for k, v in cfg.items() if k != "kind"})
