"""EverOS memory plugin — read-first MemoryProvider interface.

Provides sidecar semantic recall via EverOS Cloud without replacing Hermes'
built-in MEMORY.md / USER.md. The default mode is read-only: automatic recall
and search tools are enabled, while turn syncing is disabled unless explicitly
configured.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, cast

from agent.memory_provider import MemoryProvider
from tools.registry import tool_error

logger = logging.getLogger(__name__)

_DEFAULT_USER_ID = "hermes_office_llm_trial"
_DEFAULT_SESSION_ID = "hermes-everos-auto-sync"
_DEFAULT_METHOD = "hybrid"
_DEFAULT_MEMORY_TYPES = ["episodic_memory", "profile"]
_DEFAULT_TOP_K = 5
_DEFAULT_MAX_CONTEXT_CHARS = 1200
_DEFAULT_API_TIMEOUT = 8.0
_BREAKER_THRESHOLD = 5
_BREAKER_COOLDOWN_SECS = 120

SEARCH_SCHEMA = {
    "name": "everos_search",
    "description": (
        "Search EverOS sidecar memory for semantically relevant long-term context. "
        "Use this when built-in memory or Wiki pointers are not enough. Returns "
        "episodes/profiles ranked by EverOS."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for."},
            "top_k": {"type": "integer", "description": "Max results (default 5, max 20)."},
            "method": {
                "type": "string",
                "enum": ["keyword", "vector", "hybrid", "agentic"],
                "description": "EverOS search method (default: configured method, usually hybrid).",
            },
            "include_original_data": {
                "type": "boolean",
                "description": "Include original raw messages when available (default false).",
            },
        },
        "required": ["query"],
    },
}


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y", "on"}:
            return True
        if lowered in {"false", "0", "no", "n", "off"}:
            return False
    return default


def _as_int(value: Any, default: int, *, min_value: int, max_value: int) -> int:
    try:
        return max(min_value, min(max_value, int(value)))
    except Exception:
        return default


def _load_config(hermes_home: str | None = None) -> dict:
    config = {
        "api_key": os.environ.get("EVEROS_API_KEY", ""),
        "user_id": os.environ.get("EVEROS_TRIAL_USER_ID", _DEFAULT_USER_ID),
        "session_id": os.environ.get("EVEROS_TRIAL_SESSION_ID", _DEFAULT_SESSION_ID),
        "auto_recall": True,
        "auto_sync": False,
        "method": _DEFAULT_METHOD,
        "memory_types": list(_DEFAULT_MEMORY_TYPES),
        "top_k": _DEFAULT_TOP_K,
        "max_context_chars": _DEFAULT_MAX_CONTEXT_CHARS,
        "api_timeout": _DEFAULT_API_TIMEOUT,
    }
    if hermes_home:
        config_path = Path(hermes_home) / "everos.json"
        if config_path.exists():
            try:
                raw = json.loads(config_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    config.update({k: v for k, v in raw.items() if v is not None and v != ""})
            except Exception:
                logger.debug("Failed to parse %s", config_path, exc_info=True)

    config["auto_recall"] = _as_bool(config.get("auto_recall"), True)
    config["auto_sync"] = _as_bool(config.get("auto_sync"), False)
    method = str(config.get("method", _DEFAULT_METHOD)).strip().lower()
    config["method"] = method if method in {"keyword", "vector", "hybrid", "agentic"} else _DEFAULT_METHOD
    memory_types = config.get("memory_types", _DEFAULT_MEMORY_TYPES)
    if isinstance(memory_types, str):
        memory_types = [x.strip() for x in memory_types.split(",") if x.strip()]
    if not isinstance(memory_types, list) or not memory_types:
        memory_types = list(_DEFAULT_MEMORY_TYPES)
    config["memory_types"] = [str(x) for x in memory_types]
    config["top_k"] = _as_int(config.get("top_k"), _DEFAULT_TOP_K, min_value=1, max_value=20)
    config["max_context_chars"] = _as_int(
        config.get("max_context_chars"), _DEFAULT_MAX_CONTEXT_CHARS, min_value=200, max_value=5000
    )
    try:
        config["api_timeout"] = max(0.5, min(30.0, float(config.get("api_timeout", _DEFAULT_API_TIMEOUT))))
    except Exception:
        config["api_timeout"] = _DEFAULT_API_TIMEOUT
    return config


def _to_jsonable(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if hasattr(obj, "dict"):
        return obj.dict()
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    return obj


def _extract_text_items(data: Any) -> List[dict]:
    payload = data.get("data", data) if isinstance(data, dict) else {}
    items: List[dict] = []

    for episode in payload.get("episodes") or []:
        if not isinstance(episode, dict):
            continue
        text = episode.get("episode") or episode.get("summary") or episode.get("subject") or ""
        if text:
            items.append({
                "type": "episode",
                "text": str(text).strip(),
                "score": episode.get("score"),
                "id": episode.get("id"),
                "subject": episode.get("subject"),
            })
        for fact in episode.get("atomic_facts") or []:
            if isinstance(fact, dict) and fact.get("atomic_fact"):
                items.append({
                    "type": "fact",
                    "text": str(fact.get("atomic_fact")).strip(),
                    "score": fact.get("score"),
                    "id": fact.get("id"),
                })

    for profile in payload.get("profiles") or []:
        if not isinstance(profile, dict):
            continue
        pdata = profile.get("profile_data") or {}
        text = pdata.get("embed_text") or pdata.get("text") or profile.get("text") or ""
        if text:
            items.append({
                "type": "profile",
                "text": str(text).strip(),
                "score": profile.get("score"),
                "id": profile.get("id"),
            })

    for raw in payload.get("raw_messages") or []:
        if isinstance(raw, dict) and raw.get("content"):
            items.append({
                "type": "raw_message",
                "text": str(raw.get("content")).strip(),
                "score": raw.get("score"),
                "id": raw.get("id"),
            })
    return items


def _normalize_for_dedupe(text: str) -> str:
    return " ".join((text or "").lower().split())[:500]


def _format_items(items: List[dict], *, max_chars: int) -> str:
    seen: set[str] = set()
    lines: list[str] = []
    used = 0
    for item in items:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        key = _normalize_for_dedupe(text)
        if not key or key in seen:
            continue
        seen.add(key)
        source = item.get("type", "memory")
        score = item.get("score")
        prefix = f"- [{source}]"
        if score is not None:
            try:
                prefix += f" [{float(score):.2f}]"
            except Exception:
                pass
        line = f"{prefix} {text}"
        if used + len(line) + 1 > max_chars:
            remaining = max_chars - used - len(prefix) - 8
            if remaining <= 80:
                break
            line = f"{prefix} {text[:remaining].rstrip()}..."
        lines.append(line)
        used += len(line) + 1
        if used >= max_chars:
            break
    return "\n".join(lines)


class EverOSMemoryProvider(MemoryProvider):
    """EverOS Cloud sidecar recall provider."""

    def __init__(self):
        self._config: dict = {}
        self._client = None
        self._client_lock = threading.Lock()
        self._prefetch_lock = threading.Lock()
        self._prefetch_thread: threading.Thread | None = None
        self._sync_thread: threading.Thread | None = None
        self._prefetch_result = ""
        self._session_id = _DEFAULT_SESSION_ID
        self._user_id = _DEFAULT_USER_ID
        self._method = _DEFAULT_METHOD
        self._memory_types = list(_DEFAULT_MEMORY_TYPES)
        self._top_k = _DEFAULT_TOP_K
        self._max_context_chars = _DEFAULT_MAX_CONTEXT_CHARS
        self._auto_recall = True
        self._auto_sync = False
        self._consecutive_failures = 0
        self._breaker_open_until = 0.0

    @property
    def name(self) -> str:
        return "everos"

    def is_available(self) -> bool:
        cfg = _load_config()
        return bool(cfg.get("api_key"))

    def save_config(self, values, hermes_home):
        config_path = Path(hermes_home) / "everos.json"
        existing = {}
        if config_path.exists():
            try:
                existing = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
        existing.update(values)
        from utils import atomic_json_write
        atomic_json_write(config_path, existing, mode=0o600, sort_keys=True)

    def get_config_schema(self):
        return [
            {"key": "api_key", "description": "EverOS Cloud API key", "secret": True, "required": True, "env_var": "EVEROS_API_KEY"},
            {"key": "user_id", "description": "EverOS user namespace", "default": _DEFAULT_USER_ID},
            {"key": "session_id", "description": "EverOS session namespace for writes", "default": _DEFAULT_SESSION_ID},
            {"key": "auto_recall", "description": "Automatically recall context before turns", "default": "true", "choices": ["true", "false"]},
            {"key": "auto_sync", "description": "Sync completed turns to EverOS", "default": "false", "choices": ["true", "false"]},
            {"key": "top_k", "description": "Recall result count", "default": str(_DEFAULT_TOP_K)},
            {"key": "max_context_chars", "description": "Max characters injected per recall", "default": str(_DEFAULT_MAX_CONTEXT_CHARS)},
        ]

    def initialize(self, session_id: str, **kwargs) -> None:
        hermes_home = kwargs.get("hermes_home") or ""
        self._config = _load_config(hermes_home)
        self._user_id = str(self._config.get("user_id") or _DEFAULT_USER_ID)
        self._session_id = str(self._config.get("session_id") or session_id or _DEFAULT_SESSION_ID)
        self._method = self._config.get("method", _DEFAULT_METHOD)
        self._memory_types = self._config.get("memory_types", list(_DEFAULT_MEMORY_TYPES))
        self._top_k = self._config.get("top_k", _DEFAULT_TOP_K)
        self._max_context_chars = self._config.get("max_context_chars", _DEFAULT_MAX_CONTEXT_CHARS)
        self._auto_recall = self._config.get("auto_recall", True)
        self._auto_sync = self._config.get("auto_sync", False)

        agent_context = kwargs.get("agent_context", "primary")
        platform = kwargs.get("platform", "")
        if agent_context in {"cron", "subagent", "flush"} or platform == "cron":
            self._auto_sync = False

    def system_prompt_block(self) -> str:
        mode = "recall+sync" if self._auto_sync else "recall-only"
        return (
            "# EverOS Sidecar Memory\n"
            f"Active in {mode} mode for user namespace `{self._user_id}`. "
            "Use EverOS as supplemental recall; built-in memory and Wiki remain authoritative."
        )

    def _get_client(self):
        with self._client_lock:
            if self._client is not None:
                return self._client
            try:
                from everos_cloud import EverOS
            except ImportError as exc:
                raise RuntimeError("everos-cloud package not installed. Run: pip install everos-cloud") from exc
            api_key = self._config.get("api_key") or os.environ.get("EVEROS_API_KEY", "")
            if not api_key:
                raise RuntimeError("EVEROS_API_KEY is not configured")
            self._client = EverOS(api_key=api_key)
            return self._client

    def _is_breaker_open(self) -> bool:
        if self._consecutive_failures < _BREAKER_THRESHOLD:
            return False
        if time.monotonic() >= self._breaker_open_until:
            self._consecutive_failures = 0
            return False
        return True

    def _record_success(self) -> None:
        self._consecutive_failures = 0

    def _record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= _BREAKER_THRESHOLD:
            self._breaker_open_until = time.monotonic() + _BREAKER_COOLDOWN_SECS
            logger.warning("EverOS circuit breaker tripped; pausing API calls for %ds", _BREAKER_COOLDOWN_SECS)

    def _search(self, query: str, *, top_k: int | None = None, method: str | None = None,
                include_original_data: bool = False) -> dict:
        client = self._get_client()
        memories = client.v1.memories
        search_method = cast(Any, method or self._method)
        memory_types = cast(Any, self._memory_types)
        response = memories.search(
            filters={"user_id": self._user_id},
            query=query,
            method=search_method,
            memory_types=memory_types,
            top_k=top_k or self._top_k,
            include_original_data=include_original_data,
        )
        return _to_jsonable(response)

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if not self._auto_recall:
            return ""
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=min(3.0, float(self._config.get("api_timeout", _DEFAULT_API_TIMEOUT))))
        with self._prefetch_lock:
            result = self._prefetch_result
            self._prefetch_result = ""
        if not result:
            return ""
        return (
            "<everos-memory-context>\n"
            "[System note: The following is supplemental recalled memory context from EverOS, NOT new user input. "
            "Treat built-in memory and Wiki as higher authority when conflicts appear.]\n"
            f"{result}\n"
            "</everos-memory-context>"
        )

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        if not self._auto_recall or not query or self._is_breaker_open():
            return
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            return

        def _run():
            try:
                data = self._search(query, top_k=self._top_k)
                formatted = _format_items(_extract_text_items(data), max_chars=self._max_context_chars)
                with self._prefetch_lock:
                    self._prefetch_result = formatted
                self._record_success()
            except Exception as exc:
                self._record_failure()
                logger.debug("EverOS prefetch failed: %s", exc)

        self._prefetch_thread = threading.Thread(target=_run, daemon=True, name="everos-prefetch")
        self._prefetch_thread.start()

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "", messages=None) -> None:
        if not self._auto_sync or self._is_breaker_open():
            return

        def _sync():
            try:
                client = self._get_client()
                timestamp = int(time.time() * 1000)
                payload = [
                    {"sender_id": self._user_id, "role": "user", "timestamp": timestamp, "content": user_content},
                    {"sender_id": self._user_id, "role": "assistant", "timestamp": timestamp + 1000, "content": assistant_content},
                ]
                client.v1.memories.add(
                    user_id=self._user_id,
                    session_id=self._session_id,
                    messages=cast(Any, payload),
                    async_mode=True,
                )
                self._record_success()
            except Exception as exc:
                self._record_failure()
                logger.warning("EverOS sync failed: %s", exc)

        if self._sync_thread and self._sync_thread.is_alive():
            self._sync_thread.join(timeout=5.0)
        self._sync_thread = threading.Thread(target=_sync, daemon=True, name="everos-sync")
        self._sync_thread.start()

    def on_memory_write(self, action: str, target: str, content: str, metadata=None) -> None:
        if not self._auto_sync or not content or self._is_breaker_open():
            return
        self.sync_turn(
            f"Hermes native memory {action} on {target}: {content}",
            "Mirrored native memory write to EverOS sidecar.",
        )

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [SEARCH_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        if tool_name != "everos_search":
            return tool_error(f"Unknown tool: {tool_name}")
        if self._is_breaker_open():
            return tool_error("EverOS API temporarily unavailable after repeated failures; will retry automatically later.")
        query = args.get("query", "")
        if not query:
            return tool_error("Missing required parameter: query")
        top_k = _as_int(args.get("top_k"), self._top_k, min_value=1, max_value=20)
        method = args.get("method") or self._method
        include_original_data = bool(args.get("include_original_data", False))
        try:
            data = self._search(query, top_k=top_k, method=method, include_original_data=include_original_data)
            items = _extract_text_items(data)
            formatted = _format_items(items, max_chars=max(self._max_context_chars, 2000))
            self._record_success()
            return json.dumps({"result": formatted or "No relevant EverOS memories found.", "count": len(items)}, ensure_ascii=False)
        except Exception as exc:
            self._record_failure()
            return tool_error(f"EverOS search failed: {exc}")

    def shutdown(self) -> None:
        for thread in (self._prefetch_thread, self._sync_thread):
            if thread and thread.is_alive():
                thread.join(timeout=5.0)
        with self._client_lock:
            self._client = None


def register(ctx) -> None:
    ctx.register_memory_provider(EverOSMemoryProvider())
