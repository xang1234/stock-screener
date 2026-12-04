"""Serve a pre-serialized JSON body with an ETag, answering 304 when it matches."""

from __future__ import annotations

from fastapi import Request, Response


def if_none_match_matches(header_value: str | None, etag: str) -> bool:
    """RFC 7232 weak comparison against a (possibly comma-separated) If-None-Match."""
    if not header_value:
        return False

    target = etag.removeprefix("W/")
    for token in header_value.split(","):
        token = token.strip()
        if token and (token == "*" or token.removeprefix("W/") == target):
            return True
    return False


def etag_json_response(
    request: Request,
    body: bytes | str,
    etag: str,
    *,
    cache_control: str,
) -> Response:
    if if_none_match_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers={"ETag": etag})
    return Response(
        content=body,
        media_type="application/json",
        headers={"ETag": etag, "Cache-Control": cache_control},
    )
