"""Protection for wfm-mcp when it runs over HTTP (phase 4).

stdio (the default, used by the agent, Claude Desktop and the Inspector) has
no network port, so none of this applies there. Over HTTP the server:

  - needs a bearer token on every request (Authorization: Bearer <token>),
    read from the SHIFTSENSE_MCP_TOKEN environment variable and compared in
    constant time. Without a token it refuses to start, unless you pass
    --no-auth AND it only listens on this computer (127.0.0.1 / localhost).
  - listens on 127.0.0.1 unless told otherwise,
  - checks the Host and Origin headers (the MCP SDK's DNS-rebinding check), so a
    web page in a browser can't reach it; extra hosts are allowed only by name
    (--allowed-hosts, for example host.docker.internal for n8n in Docker),
  - limits each client address to a number of requests per minute, and
  - limits a request body to 256 KB (tool calls are small).

Replies to refused requests say only what was wrong, never what was sent.
"""
from __future__ import annotations

import hmac
import json
import time
from collections import defaultdict, deque

from mcp.server.transport_security import TransportSecuritySettings

TOKEN_ENV_VAR = "SHIFTSENSE_MCP_TOKEN"
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
MAX_BODY_BYTES = 256 * 1024
MIN_TOKEN_CHARS = 24


def is_loopback(host: str) -> bool:
    return host in LOOPBACK_HOSTS


def transport_security(extra_hosts: list[str] | None = None) -> TransportSecuritySettings:
    """Host and Origin checks: this computer plus any hosts named on purpose."""
    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    for h in extra_hosts or []:
        hosts += [h, f"{h}:*"] if ":" not in h else [h]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=hosts,
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"],
    )


async def _reply(send, status: int, message: str, headers: list[tuple[bytes, bytes]] | None = None) -> None:
    body = json.dumps({"error": message}).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode())] + (headers or [])})
    await send({"type": "http.response.body", "body": body})


class GuardMiddleware:
    """Bearer token, per-client rate limit and body size limit, in front of the MCP app."""

    def __init__(self, app, *, token: str | None, per_minute: int = 120, max_body: int = MAX_BODY_BYTES,
                 clock=time.monotonic):
        self.app = app
        self.expected = f"Bearer {token}".encode() if token else None
        self.per_minute = per_minute
        self.max_body = max_body
        self.clock = clock
        self.hits: dict[str, deque] = defaultdict(deque)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":  # lifespan events pass straight through
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope.get("headers", [])}

        if self.expected is not None:
            given = headers.get(b"authorization", b"")
            if not hmac.compare_digest(given, self.expected):
                await _reply(send, 401, "missing or wrong bearer token", [(b"www-authenticate", b"Bearer")])
                return

        client = (scope.get("client") or ("unknown", 0))[0]
        now, window = self.clock(), self.hits[client]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= self.per_minute:
            await _reply(send, 429, "too many requests; try again in a minute", [(b"retry-after", b"60")])
            return
        window.append(now)

        length = headers.get(b"content-length")
        if length is not None and (not length.isdigit() or int(length) > self.max_body):
            await _reply(send, 413, f"request body over {self.max_body} bytes")
            return

        seen = 0

        async def limited_receive():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_body:
                    raise ValueError("request body too large")
            return message

        await self.app(scope, limited_receive, send)


def build_http_app(server, *, host: str = "127.0.0.1", token: str | None, allowed_hosts: list[str] | None = None,
                   per_minute: int = 120):
    """The streamable HTTP app with every check above in front of it."""
    if token is not None and len(token) < MIN_TOKEN_CHARS:
        raise ValueError(f"the token must be at least {MIN_TOKEN_CHARS} characters; "
                         "make one with: python -c \"import secrets; print(secrets.token_urlsafe(32))\"")
    if token is None and not is_loopback(host):
        raise ValueError(f"set {TOKEN_ENV_VAR} before listening on {host}: without a token anyone who can "
                         "reach this address could call the tools")
    app = server.streamable_http_app(transport_security=transport_security(allowed_hosts),
                                     max_request_body_size=MAX_BODY_BYTES, host=host)
    return GuardMiddleware(app, token=token, per_minute=per_minute)
