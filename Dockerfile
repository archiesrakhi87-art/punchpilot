# PunchPilot: one image for the wfm-mcp server, the agent, the manager CLI and the Jira agent.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PUNCHPILOT_APPROVALS_DB=/state/approvals.db \
    PUNCHPILOT_USAGE_DB=/state/usage.db

WORKDIR /app

# Install dependencies first so code changes rebuild fast.
COPY pyproject.toml README.md ./
COPY src ./src
# Editable install: the code finds config/ and data/ next to src/, so keep the repo layout.
RUN pip install -e . && pip install uvicorn

COPY config ./config
COPY data ./data

# Run as a normal user, never root. /state holds the approval queue and usage counts.
RUN useradd --create-home --uid 10001 punch \
 && mkdir -p /state && chown punch:punch /state
USER punch
VOLUME ["/state"]

EXPOSE 8000

# Default: serve wfm-mcp over HTTP. PUNCHPILOT_MCP_TOKEN must be set at run time (never baked in).
CMD ["wfm-mcp", "--transport", "streamable-http", "--host", "0.0.0.0", "--port", "8000", \
     "--allowed-hosts", "wfm-mcp,localhost,127.0.0.1,host.docker.internal"]
