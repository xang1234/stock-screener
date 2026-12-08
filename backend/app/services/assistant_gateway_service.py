"""Backend-owned Hermes assistant gateway and transcript persistence."""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import desc, func
from sqlalchemy.orm import Session, joinedload, sessionmaker

from ..config import settings
from ..database import SessionLocal
from ..models.chatbot import Conversation, Message
from ..models.stock_universe import StockUniverse
from ..models.user_watchlist import UserWatchlist, WatchlistItem
from ..services.errors import ServiceError
from ..services.watchlist_import_service import ImportToken, split_import_results

logger = logging.getLogger(__name__)

_ASSISTANT_SYSTEM_PROMPT = """You are the StockScreenClaude Assistant.

Use StockScreenClaude's internal market data tools first when the user asks about scans, themes, breadth,
group rankings, watchlists, or symbol-specific setup context. Use broader web research only when internal
data is missing, stale, or insufficient. Clearly separate internal platform signals from external web/news
context. Mention freshness caveats whenever internal data appears stale or incomplete.

Stay in research-assistant mode. Do not imply certainty, guaranteed outcomes, or personalized investment
advice. Prefer concise, evidence-based responses with citations where possible.
"""

_CONTENT_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)(?:\s+\"([^\"]+)\")?\)")
_RAW_URL_PATTERN = re.compile(r"(?<!\()(?P<url>https?://[^\s)]+)")
_HEALTH_PROBE_TIMEOUT_SECONDS = 5.0
_HISTORY_LIMIT = 20
_TOOL_PROGRESS_EVENT = "hermes.tool.progress"


class AssistantGatewayError(ServiceError):
    """Base class for assistant gateway failures."""

    error_code = "assistant_gateway_error"


class AssistantConversationNotFoundError(AssistantGatewayError):
    """Raised when the requested conversation does not exist."""

    error_code = "assistant_conversation_not_found"


class AssistantWatchlistNotFoundError(AssistantGatewayError):
    """Raised when a watchlist preview request targets an unknown watchlist."""

    error_code = "assistant_watchlist_not_found"


class AssistantUpstreamUnavailableError(AssistantGatewayError):
    """Raised when the Hermes API cannot be reached."""

    error_code = "assistant_upstream_unavailable"


class AssistantUpstreamAuthError(AssistantGatewayError):
    """Raised when the Hermes API rejects credentials."""

    error_code = "assistant_upstream_auth_failed"


class AssistantGatewayService:
    """Application-facing assistant gateway backed by Hermes."""

    def __init__(
        self,
        *,
        app_settings: Any = settings,
        session_factory: sessionmaker = SessionLocal,
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ) -> None:
        self._settings = app_settings
        self._session_factory = session_factory
        self._client_factory = client_factory

    def create_conversation(self, db: Session, title: str | None = None) -> Conversation:
        conversation = Conversation(
            conversation_id=str(uuid.uuid4()),
            title=(title or "New Conversation").strip()[:200] or "New Conversation",
            is_active=True,
            message_count=0,
        )
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
        return conversation

    def list_conversations(self, db: Session, *, limit: int, offset: int) -> tuple[list[Conversation], int]:
        total = db.query(Conversation).filter(Conversation.is_active.is_(True)).count()
        conversations = (
            db.query(Conversation)
            .filter(Conversation.is_active.is_(True))
            .order_by(desc(Conversation.updated_at))
            .offset(offset)
            .limit(limit)
            .all()
        )
        return conversations, total

    def conversation_is_active(self, db: Session, conversation_id: str) -> bool:
        row = (
            db.query(Conversation.id)
            .filter(Conversation.conversation_id == conversation_id, Conversation.is_active.is_(True))
            .first()
        )
        return row is not None

    def get_conversation(self, db: Session, conversation_id: str) -> Conversation | None:
        conversation = (
            db.query(Conversation)
            .options(joinedload(Conversation.messages))
            .filter(Conversation.conversation_id == conversation_id)
            .first()
        )
        if conversation is None:
            return None
        conversation.messages = sorted(
            conversation.messages,
            key=lambda row: (row.created_at, row.id),
        )
        return conversation

    async def health(self) -> dict[str, Any]:
        configured_api_base = self._configured_hermes_api_base()
        if not configured_api_base:
            return {
                "status": "misconfigured",
                "available": False,
                "streaming": True,
                "popup_enabled": False,
                "model": getattr(self._settings, "hermes_model", None),
                "detail": "HERMES_API_BASE is not configured.",
            }

        last_network_error: Exception | None = None
        timed_out = False
        timeout_seconds = self._health_probe_timeout_seconds()
        try:
            async with self._open_client(timeout_seconds=timeout_seconds) as client:
                for api_base in self._candidate_api_bases():
                    try:
                        response = await client.get(self._models_url(api_base), headers=self._request_headers())
                    except (httpx.ConnectError, httpx.NetworkError) as exc:
                        last_network_error = exc
                        continue
                    except httpx.TimeoutException:
                        timed_out = True
                        continue

                    if response.status_code in {401, 403}:
                        return {
                            "status": "auth_error",
                            "available": False,
                            "streaming": True,
                            "popup_enabled": False,
                            "model": getattr(self._settings, "hermes_model", None),
                            "detail": "Hermes rejected the configured API key.",
                        }

                    if response.is_success:
                        return {
                            "status": "healthy",
                            "available": True,
                            "streaming": True,
                            "popup_enabled": True,
                            "model": getattr(self._settings, "hermes_model", None),
                            "detail": None,
                        }

                    return {
                        "status": "error",
                        "available": False,
                        "streaming": True,
                        "popup_enabled": False,
                        "model": getattr(self._settings, "hermes_model", None),
                        "detail": f"Hermes returned HTTP {response.status_code}.",
                    }
        except AssistantUpstreamAuthError:
            return {
                "status": "auth_error",
                "available": False,
                "streaming": True,
                "popup_enabled": False,
                "model": getattr(self._settings, "hermes_model", None),
                "detail": "Hermes rejected the configured API key.",
            }

        if timed_out:
            logger.warning(
                "Hermes health check timed out for %s after %s second(s).",
                configured_api_base,
                timeout_seconds,
            )
            return {
                "status": "timeout",
                "available": False,
                "streaming": True,
                "popup_enabled": False,
                "model": getattr(self._settings, "hermes_model", None),
                "detail": "Hermes health check timed out.",
            }
        if last_network_error is not None:
            detail = self._unreachable_hermes_detail(last_network_error)
            logger.warning(
                "Hermes health check failed for %s: %s",
                configured_api_base,
                detail,
            )
            return {
                "status": "unavailable",
                "available": False,
                "streaming": True,
                "popup_enabled": False,
                "model": getattr(self._settings, "hermes_model", None),
                "detail": detail,
            }

        return {
            "status": "error",
            "available": False,
            "streaming": True,
            "popup_enabled": False,
            "model": getattr(self._settings, "hermes_model", None),
            "detail": "Hermes health check failed before receiving a usable response.",
        }

    def preview_watchlist_add(
        self,
        db: Session,
        *,
        watchlist: str,
        symbols: list[str],
        reason: str | None = None,
    ) -> dict[str, Any]:
        resolved_watchlist = self._resolve_watchlist(db, watchlist)
        if resolved_watchlist is None:
            raise AssistantWatchlistNotFoundError(f"Watchlist {watchlist!r} was not found.")

        requested_symbols = self._normalize_symbols(symbols)
        if not requested_symbols:
            raise AssistantGatewayError("At least one non-empty symbol is required.", error_code="assistant_invalid_symbols")
        known_symbols = {
            row[0]
            for row in (
                db.query(StockUniverse.symbol)
                .filter(
                    StockUniverse.symbol.in_(requested_symbols),
                    StockUniverse.is_active.is_(True),
                )
                .all()
            )
        }
        existing_symbols = {
            row[0]
            for row in (
                db.query(WatchlistItem.symbol)
                .filter(WatchlistItem.watchlist_id == resolved_watchlist.id)
                .all()
            )
        }
        addable_symbols, existing_items, invalid_symbols = split_import_results(
            [ImportToken(symbol, (symbol,)) for symbol in requested_symbols],
            known_symbols,
            existing_symbols,
        )

        return {
            "watchlist": {"id": resolved_watchlist.id, "name": resolved_watchlist.name},
            "requested_symbols": requested_symbols,
            "addable_symbols": addable_symbols,
            "existing_symbols": existing_items,
            "invalid_symbols": invalid_symbols,
            "reason": reason,
            "summary": (
                f"{len(addable_symbols)} symbol(s) can be added to {resolved_watchlist.name}; "
                f"{len(existing_items)} already exist and {len(invalid_symbols)} are invalid."
            ),
        }

    async def stream_message(
        self,
        *,
        conversation_id: str,
        content: str,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream one Hermes turn, persisting the transcript in short-lived sessions.

        No session stays open while Hermes streams, and all DB work runs off the event loop.
        """
        history = await run_in_threadpool(self._record_user_message, conversation_id, content)
        content_parts: list[str] = []
        tool_calls: dict[str, dict[str, Any]] = {}

        try:
            async with self._open_client() as client:
                api_base = await self._resolve_chat_api_base(client)
                async with client.stream(
                    "POST",
                    self._chat_url(api_base),
                    json=self._build_chat_payload(history),
                    headers=self._request_headers(),
                ) as response:
                    await self._ensure_upstream_success(response)

                    event_name: str | None = None
                    async for line in response.aiter_lines():
                        if not line:
                            event_name = None
                            continue
                        if line.startswith("event:"):
                            event_name = line[6:].strip()
                            continue
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        chunk = self._parse_stream_chunk(data)
                        if chunk is None:
                            continue
                        event = self._normalize_stream_chunk(event_name, chunk, tool_calls)
                        if event is None:
                            continue
                        if event["type"] == "content":
                            content_parts.append(event["content"])
                        yield event
        except AssistantGatewayError:
            raise
        except httpx.TimeoutException as exc:
            logger.warning(
                "Hermes request timed out for %s after %s second(s).",
                self._configured_hermes_api_base(),
                self._settings.hermes_request_timeout_seconds,
            )
            raise AssistantUpstreamUnavailableError("Hermes response timed out.") from exc
        except httpx.TransportError as exc:
            detail = self._unreachable_hermes_detail(exc)
            logger.warning(
                "Hermes request failed for %s during assistant stream: %s",
                self._configured_hermes_api_base(),
                detail,
            )
            raise AssistantUpstreamUnavailableError(detail) from exc

        final_content = "".join(content_parts)
        source_references = self._dedupe_references(self._extract_content_references(final_content))
        tool_call_summaries = list(tool_calls.values())
        message = await run_in_threadpool(
            self._record_assistant_message,
            conversation_id,
            final_content,
            tool_call_summaries,
            source_references,
        )
        yield {
            "type": "done",
            "message_id": message["id"],
            "message": message,
            "references": source_references,
            "tool_calls": tool_call_summaries,
        }

    def _record_user_message(self, conversation_id: str, content: str) -> list[dict[str, Any]]:
        """Persist the user turn and return the history Hermes should see."""
        with self._session_factory() as db:
            conversation = (
                db.query(Conversation)
                .filter(Conversation.conversation_id == conversation_id, Conversation.is_active.is_(True))
                .first()
            )
            if conversation is None:
                raise AssistantConversationNotFoundError("Conversation not found")

            db.add(Message(conversation_id=conversation_id, role="user", content=content.strip()))
            updates: dict[Any, Any] = {
                Conversation.message_count: func.coalesce(Conversation.message_count, 0) + 1
            }
            if not conversation.title or conversation.title == "New Conversation":
                updates[Conversation.title] = self._summarize_title(content)
            db.query(Conversation).filter(Conversation.conversation_id == conversation_id).update(
                updates,
                synchronize_session=False,
            )
            db.flush()
            history = self._conversation_history(db, conversation_id, limit=_HISTORY_LIMIT)
            db.commit()
            return history

    def _record_assistant_message(
        self,
        conversation_id: str,
        content: str,
        tool_calls: list[dict[str, Any]],
        source_references: list[dict[str, Any]],
    ) -> dict[str, Any]:
        with self._session_factory() as db:
            message = Message(
                conversation_id=conversation_id,
                role="assistant",
                content=content.strip() or "No assistant response returned.",
                agent_type="hermes",
                tool_calls=tool_calls or None,
                source_references=source_references or None,
            )
            db.add(message)
            db.query(Conversation).filter(Conversation.conversation_id == conversation_id).update(
                {Conversation.message_count: func.coalesce(Conversation.message_count, 0) + 1},
                synchronize_session=False,
            )
            db.commit()
            db.refresh(message)
            return self._message_payload(message)

    def _build_chat_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "model": self._settings.hermes_model,
            "stream": True,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": _ASSISTANT_SYSTEM_PROMPT},
                *messages,
            ],
        }

    def _conversation_history(self, db: Session, conversation_id: str, *, limit: int) -> list[dict[str, Any]]:
        rows = (
            db.query(Message)
            .filter(
                Message.conversation_id == conversation_id,
                Message.role.in_(["user", "assistant"]),
            )
            .order_by(desc(Message.created_at), desc(Message.id))
            .limit(limit)
            .all()
        )
        return [
            {"role": row.role, "content": row.content}
            for row in reversed(rows)
        ]

    def _request_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._settings.hermes_api_key:
            headers["Authorization"] = f"Bearer {self._settings.hermes_api_key}"
        return headers

    def _health_probe_timeout_seconds(self) -> float:
        configured_timeout = float(getattr(self._settings, "hermes_request_timeout_seconds", 30) or 30)
        return min(configured_timeout, _HEALTH_PROBE_TIMEOUT_SECONDS)

    def _open_client(self, *, timeout_seconds: float | None = None) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.AsyncClient(timeout=timeout_seconds or self._settings.hermes_request_timeout_seconds)

    def _configured_hermes_api_base(self) -> str:
        return str(self._settings.hermes_api_base or "").strip()

    def _chat_url(self, api_base: str) -> str:
        return f"{api_base.rstrip('/')}/chat/completions"

    def _models_url(self, api_base: str) -> str:
        return f"{api_base.rstrip('/')}/models"

    def _is_running_in_container(self) -> bool:
        return os.path.exists("/.dockerenv")

    def _candidate_api_bases(self) -> list[str]:
        configured_api_base = self._configured_hermes_api_base()
        if not configured_api_base:
            return []

        candidates = [configured_api_base]
        parsed = urlparse(configured_api_base)
        if parsed.hostname == "hermes" and not self._is_running_in_container():
            localhost_netloc = "127.0.0.1"
            if parsed.port is not None:
                localhost_netloc = f"{localhost_netloc}:{parsed.port}"
            localhost_base = parsed._replace(netloc=localhost_netloc).geturl()
            if localhost_base not in candidates:
                candidates.append(localhost_base)
        return candidates

    def _unreachable_hermes_detail(self, exc: Exception) -> str:
        detail = f"Unable to reach Hermes: {exc}"
        parsed = urlparse(self._configured_hermes_api_base())
        if parsed.hostname == "hermes":
            if self._is_running_in_container():
                return (
                    f"{detail}. Start the Hermes sidecar with "
                    "`bash scripts/start_docker_assistant_stack.sh .env.docker`, "
                    "or point HERMES_API_BASE at a reachable host."
                )
            return (
                f"{detail}. The hostname 'hermes' only resolves inside Docker Compose. "
                "For local backend runs, set HERMES_API_BASE=http://127.0.0.1:8642/v1 "
                "or start Hermes locally on that address with `bash scripts/run_local_hermes_gateway.sh`."
            )
        if parsed.hostname in {"127.0.0.1", "localhost"} and parsed.port:
            return (
                f"{detail}. No Hermes API server is listening on {parsed.hostname}:{parsed.port}. "
                "Start Hermes with `bash scripts/run_local_hermes_gateway.sh`, "
                "or point HERMES_API_BASE at the host/port where Hermes is running."
            )
        return detail

    async def _resolve_chat_api_base(self, client: httpx.AsyncClient) -> str:
        candidate_api_bases = self._candidate_api_bases()
        if len(candidate_api_bases) <= 1:
            configured_api_base = self._configured_hermes_api_base()
            if configured_api_base:
                return configured_api_base
            raise AssistantUpstreamUnavailableError("HERMES_API_BASE is not configured.")

        last_network_error: Exception | None = None
        for api_base in candidate_api_bases:
            try:
                response = await client.get(self._models_url(api_base), headers=self._request_headers())
            except (httpx.ConnectError, httpx.NetworkError) as exc:
                last_network_error = exc
                continue
            except httpx.TimeoutException as exc:
                last_network_error = exc
                continue

            if response.status_code in {401, 403}:
                raise AssistantUpstreamAuthError("Hermes rejected the configured API key.")
            if response.is_success:
                if api_base != self._configured_hermes_api_base():
                    logger.warning(
                        "Falling back to local Hermes base %s because configured base %s is unreachable.",
                        api_base,
                        self._configured_hermes_api_base(),
                    )
                return api_base
            raise AssistantUpstreamUnavailableError(f"Hermes returned HTTP {response.status_code}.")

        if isinstance(last_network_error, httpx.TimeoutException):
            raise AssistantUpstreamUnavailableError("Hermes response timed out.") from last_network_error
        if last_network_error is not None:
            raise AssistantUpstreamUnavailableError(self._unreachable_hermes_detail(last_network_error)) from last_network_error
        raise AssistantUpstreamUnavailableError("Unable to resolve a reachable Hermes endpoint.")

    async def _ensure_upstream_success(self, response: httpx.Response) -> None:
        if response.status_code in {401, 403}:
            raise AssistantUpstreamAuthError("Hermes rejected the configured API key.")
        if response.is_success:
            return
        try:
            body = await response.aread()
            detail = body.decode("utf-8")[:500]
        except Exception:  # pragma: no cover - defensive guard
            detail = f"HTTP {response.status_code}"
        raise AssistantUpstreamUnavailableError(f"Hermes returned HTTP {response.status_code}: {detail}")

    def _parse_stream_chunk(self, payload: str) -> dict[str, Any] | None:
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            logger.debug("Skipping non-JSON assistant stream chunk: %s", payload)
            return None
        if isinstance(parsed, dict):
            return parsed
        return None

    def _normalize_stream_chunk(
        self,
        event_name: str | None,
        chunk: dict[str, Any],
        tool_calls: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        if event_name == _TOOL_PROGRESS_EVENT or chunk.get("type") in {"tool_call", "tool_result"}:
            return self._record_tool_progress(chunk, tool_calls)

        error_payload = chunk.get("error")
        if error_payload:
            if isinstance(error_payload, dict):
                detail = str(error_payload.get("message") or error_payload.get("detail") or "").strip()
            else:
                detail = str(error_payload).strip()
            raise AssistantGatewayError(detail or "Hermes returned a stream error.")

        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        first_choice = choices[0] or {}
        content = (first_choice.get("delta") or {}).get("content")
        if isinstance(content, str) and content:
            return {"type": "content", "content": content}
        if first_choice.get("finish_reason") == "error":
            raise AssistantGatewayError("Hermes failed while generating a response.")
        return None

    def _record_tool_progress(
        self,
        chunk: dict[str, Any],
        tool_calls: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Record a tool lifecycle frame; emit a ``tool_call`` event the first time a call appears.

        Hermes sends ``{tool, emoji, label, toolCallId, status: "running"}`` when a tool starts and
        ``{tool, toolCallId, status: "completed"}`` when it ends. Later frames only update the status
        of the recorded call, so the UI lists each call once.
        """
        tool = str(chunk.get("tool") or chunk.get("name") or "tool")
        status = str(chunk.get("status") or ("completed" if chunk.get("type") == "tool_result" else "running"))
        # A frame without an id is keyed by tool name, so repeat id-less calls of one
        # tool merge. Hermes always sends toolCallId.
        key = str(chunk.get("toolCallId") or chunk.get("id") or tool)
        if key in tool_calls:
            tool_calls[key]["status"] = status
            return None

        params = chunk.get("params")
        if not isinstance(params, dict):
            label = chunk.get("label")
            params = {"detail": label} if label and label != tool else {}
        tool_calls[key] = {"tool": tool, "status": status, "args": params}
        return {"type": "tool_call", "tool": tool, "status": status, "params": params}

    def _extract_content_references(self, content: str) -> list[dict[str, Any]]:
        references: list[dict[str, Any]] = []
        for match in _CONTENT_LINK_PATTERN.finditer(content or ""):
            title = match.group(1).strip() or self._domain_label(match.group(2))
            references.append(
                {
                    "type": "web",
                    "title": title,
                    "url": match.group(2),
                    "section": None,
                    "snippet": match.group(3) or None,
                    "reference_number": None,
                }
            )
        for match in _RAW_URL_PATTERN.finditer(content or ""):
            url = match.group("url")
            if any(existing.get("url") == url for existing in references):
                continue
            references.append(
                {
                    "type": "web",
                    "title": self._domain_label(url),
                    "url": url,
                    "section": None,
                    "snippet": None,
                    "reference_number": None,
                }
            )
        return references

    def _dedupe_references(self, references: list[dict[str, Any]]) -> list[dict[str, Any]]:
        deduped: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for ref in references:
            key = (str(ref.get("title") or ""), str(ref.get("url") or ""))
            if key in seen or not ref.get("url"):
                continue
            seen.add(key)
            deduped.append(ref)
        next_reference_number = 1
        for ref in deduped:
            if ref.get("reference_number") is None:
                continue
            ref["reference_number"] = next_reference_number
            next_reference_number += 1
        return deduped

    def _domain_label(self, url: str) -> str:
        parsed = urlparse(url)
        return parsed.netloc or url

    def _message_payload(self, message: Message) -> dict[str, Any]:
        return {
            "id": message.id,
            "conversation_id": message.conversation_id,
            "role": message.role,
            "content": message.content,
            "agent_type": message.agent_type,
            "tool_name": message.tool_name,
            "tool_input": message.tool_input,
            "tool_output": message.tool_output,
            "tool_calls": message.tool_calls,
            "source_references": message.source_references,
            "created_at": (
                message.created_at.isoformat()
                if getattr(message, "created_at", None) is not None
                else datetime.now(UTC).isoformat()
            ),
        }

    def _resolve_watchlist(self, db: Session, watchlist: str) -> UserWatchlist | None:
        needle = str(watchlist or "").strip()
        if not needle:
            return None

        query = db.query(UserWatchlist)
        if needle.isdigit():
            row = query.filter(UserWatchlist.id == int(needle)).first()
            if row is not None:
                return row
        exact = query.filter(func.lower(UserWatchlist.name) == needle.lower()).first()
        if exact is not None:
            return exact
        escaped = needle.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return (
            query.filter(UserWatchlist.name.ilike(f"%{escaped}%", escape="\\"))
            .order_by(UserWatchlist.position.asc())
            .first()
        )

    def _normalize_symbols(self, symbols: list[str]) -> list[str]:
        seen: set[str] = set()
        normalized: list[str] = []
        for symbol in symbols:
            clean = str(symbol or "").strip().upper()
            if not clean or clean in seen:
                continue
            seen.add(clean)
            normalized.append(clean)
        return normalized

    def _summarize_title(self, content: str) -> str:
        cleaned = " ".join(content.strip().split())
        if len(cleaned) <= 60:
            return cleaned
        return f"{cleaned[:57].rstrip()}..."
