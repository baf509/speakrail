#!/usr/bin/env python3
"""llm/remote: no model. GET /health mirrors the remote endpoint's health (--health-url); every other request gets a 501 that says
the harness should call the endpoint itself (REPLY_CHAT_URL)."""
import argparse

import aiohttp
from aiohttp import web

ARGS = None


async def health(_):
    if not ARGS.health_url:
        return web.json_response({"ok": True, "remote": None})
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as s:
            async with s.get(ARGS.health_url) as r:
                ok = r.status == 200
    except Exception as e:                       # noqa: BLE001
        return web.json_response({"ok": False, "remote": ARGS.health_url, "error": repr(e)}, status=503)
    return web.json_response({"ok": ok, "remote": ARGS.health_url}, status=200 if ok else 503)


async def other(_):
    return web.json_response({"error": {"message": "llm/remote serves no model: the harness calls REPLY_CHAT_URL"}}, status=501)


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--health-url", default="")
    ARGS = ap.parse_args()
    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_route("*", "/{tail:.*}", other)
    web.run_app(app, host="127.0.0.1", port=ARGS.port, print=None)


if __name__ == "__main__":
    main()
