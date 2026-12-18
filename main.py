# -*- coding: utf-8 -*-
"""
Kiro Gateway — ACP-compliant entrypoint.

All AI completions route through `kiro-cli` via ACP (Agent Client Protocol),
the officially approved integration path. This gateway never touches Kiro
credentials or internal APIs directly.

Architecture:
    Cursor / Cline / Claude Code / Zed / JetBrains
            ↓  OpenAI / Anthropic / ACP native
        kiro-gateway  (this file)
            ↓  ACP JSON-RPC over stdio
        kiro-cli  (official Kiro client)
            ↓
        Kiro Backend

See COMPLIANCE.md for details.
"""

from contextlib import asynccontextmanager
import argparse
import shlex
import sys

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

# Load .env before importing kiro.config so Option-A (bare metal) deployments
# that configure the gateway via a .env file are honoured. Existing environment
# variables always take precedence over .env values. KIRO_GATEWAY_ENV_FILE
# points at an explicit file (used by the macOS menu bar app).
from kiro.env_loading import load_env_file, log_colorize

load_env_file()

# These read the environment at import time, so they must follow load_env_file().
from kiro.acp_client import ACPClient  # noqa: E402
from kiro.config import settings, APP_VERSION  # noqa: E402
from kiro.routes_acp import router as acp_router  # noqa: E402
from kiro.routes_openai_shim import router as openai_shim_router  # noqa: E402
from kiro.routes_anthropic_shim import router as anthropic_shim_router  # noqa: E402
from kiro.routes_stats import router as stats_router  # noqa: E402
from kiro.shim_service import ShimService  # noqa: E402


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    colorize=log_colorize(),
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
           "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
)


# ---------------------------------------------------------------------------
# Application lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting Kiro Gateway v{APP_VERSION} (ACP mode)...")
    logger.info(f"kiro-cli path: {settings.KIRO_CLI_PATH}")
    logger.info(f"tool auto-approval: {'on' if settings.ACP_TRUST_TOOLS else 'off'}")
    if settings.ACP_MODE:
        logger.info(f"ACP mode (agent): {settings.ACP_MODE}")

    # Parse the optional raw-args escape hatch with shell-style quoting.
    try:
        extra_args = shlex.split(settings.ACP_EXTRA_ARGS) if settings.ACP_EXTRA_ARGS else []
    except ValueError as exc:
        logger.warning(
            f"KIRO_ACP_EXTRA_ARGS could not be parsed ({exc}); ignoring it."
        )
        extra_args = []

    logger.info(f"ACP engine: {settings.ACP_ENGINE}")
    if settings.ACP_ENGINE == "v3":
        logger.warning(
            "KIRO_ACP_ENGINE=v3 selected: the v3 engine requires host-mediated "
            "auth (_kiro/auth/getAccessToken) that the gateway does not "
            "implement, so generation will fail. See issue #52. Use v2."
        )
    if settings.ACP_AGENT:
        logger.info(f"ACP spawn agent: {settings.ACP_AGENT}")
    if settings.ACP_MODEL:
        logger.info(f"ACP initial model: {settings.ACP_MODEL}")
    if settings.ACP_EFFORT:
        logger.info(f"ACP initial effort: {settings.ACP_EFFORT}")
    if extra_args:
        logger.info(f"ACP extra args: {extra_args}")
    if settings.MCP_SERVERS:
        logger.info(
            f"MCP servers configured for every session: "
            f"{[s.get('name') for s in settings.MCP_SERVERS]}"
        )

    acp_client = ACPClient(
        command=settings.KIRO_CLI_PATH,
        trust_tools=settings.ACP_TRUST_TOOLS,
        mode=settings.ACP_MODE or None,
        agent=settings.ACP_AGENT or None,
        initial_model=settings.ACP_MODEL or None,
        effort=settings.ACP_EFFORT or None,
        engine=settings.ACP_ENGINE,
        extra_args=extra_args,
        mcp_servers=settings.MCP_SERVERS,
        mcp_init_timeout=settings.MCP_INIT_TIMEOUT,
    )
    await acp_client.start()
    await acp_client.initialize()

    # Warm-up: open and immediately close a session so the live model catalogue
    # is populated before the first real request. This makes KIRO_MODELS a pure
    # fallback (only needed if kiro-cli fails to start) rather than a required
    # static list.
    try:
        # Skip MCP registration for the warm-up (mcp_servers=[]): it exists only
        # to discover the model catalogue, and a misconfigured/unreachable MCP
        # server would otherwise block startup up to ACP_TIMEOUT.
        warmup_session_id = await acp_client.new_session(mcp_servers=[])
        # Never prompted: keep it out of the recycle accounting so it neither
        # counts towards a threshold nor delays the first recycle.
        discount = getattr(acp_client, "discount_session", None)
        if callable(discount):
            discount(warmup_session_id)
        logger.info(
            f"Model catalogue populated from kiro-cli: "
            f"{[m['id'] for m in acp_client.available_models]}"
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            f"Warm-up session failed ({exc}); model list falls back to KIRO_MODELS. "
            "The gateway will still serve requests."
        )

    app.state.acp_client = acp_client
    app.state.shim_service = ShimService(acp_client)

    logger.info("ACP session manager ready. Gateway is serving requests.")
    yield

    logger.info("Shutting down gateway...")
    await acp_client.stop()
    logger.info("kiro-cli subprocess stopped.")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Kiro Gateway",
    description=(
        "ACP-compliant gateway for Kiro CLI.\n\n"
        "Routes all completions through `kiro-cli` via the Agent Client Protocol (ACP). "
        "Optional OpenAI and Anthropic shims allow tools that cannot speak ACP natively "
        "to use their familiar APIs."
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if settings.ACP_ENABLED:
    app.include_router(acp_router)
app.include_router(stats_router)
if settings.OPENAI_SHIM_ENABLED:
    app.include_router(openai_shim_router)
if settings.ANTHROPIC_SHIM_ENABLED:
    # Mount the Anthropic shim under every common base-URL convention so a
    # client works whether it treats the gateway root, "/v1", "/anthropic" or
    # "/anthropic/v1" as its base URL (and whether it appends "/messages" or
    # "/v1/messages"). The router itself declares relative paths.
    # Included after the OpenAI shim so the OpenAI "/v1/models" handler keeps
    # precedence on that shared path.
    for _anthropic_prefix in ("/v1", "", "/anthropic/v1", "/anthropic"):
        app.include_router(anthropic_shim_router, prefix=_anthropic_prefix)


@app.get("/health", tags=["Health"])
async def health(request: Request):
    """Report gateway health, including the kiro-cli subprocess state.

    Returns HTTP 200 with ``status: "ok"`` when kiro-cli is running and
    initialised, otherwise HTTP 503 with ``status: "degraded"`` (e.g. while it
    is being restarted after a crash). The ``kiro_cli`` object is
    :meth:`kiro.acp_client.ACPClient.status`.

    Args:
        request: The incoming request (used to reach ``app.state``).

    Returns:
        The health payload (a ``JSONResponse`` with 503 when degraded).
    """
    body: dict = {"status": "ok", "mode": "acp-cli-bridge", "version": APP_VERSION}
    acp_client = getattr(request.app.state, "acp_client", None)
    if acp_client is None:
        return body
    kiro_status = acp_client.status()
    body["kiro_cli"] = kiro_status
    if not (kiro_status.get("alive") and kiro_status.get("initialized")):
        body["status"] = "degraded"
        return JSONResponse(status_code=503, content=body)
    return body


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kiro Gateway — ACP-compliant proxy for kiro-cli")
    parser.add_argument(
        "-H", "--host", default=None, metavar="HOST",
        help=f"Bind address (default: SERVER_HOST env or {settings.SERVER_HOST})",
    )
    parser.add_argument(
        "-p", "--port", type=int, default=None, metavar="PORT",
        help=f"Bind port (default: SERVER_PORT env or {settings.SERVER_PORT})",
    )
    parser.add_argument("-v", "--version", action="version", version=f"%(prog)s {APP_VERSION}")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    host = args.host or settings.SERVER_HOST
    port = args.port or settings.SERVER_PORT
    uvicorn.run("main:app", host=host, port=port, reload=False)
