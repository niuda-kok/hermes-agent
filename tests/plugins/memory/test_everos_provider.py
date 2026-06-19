"""Tests for the EverOS memory provider."""

from __future__ import annotations

import json
import os
import stat

import pytest

from plugins.memory.everos import (
    EverOSMemoryProvider,
    _extract_text_items,
    _format_items,
    _load_config,
)


class FakeMemoriesAPI:
    def __init__(self, search_response=None):
        self.search_response = search_response or {"data": {"episodes": [], "profiles": [], "raw_messages": []}}
        self.search_calls = []
        self.add_calls = []

    def search(self, **kwargs):
        self.search_calls.append(kwargs)
        return self.search_response

    def add(self, **kwargs):
        self.add_calls.append(kwargs)
        return {"status": "ok"}


class FakeClient:
    def __init__(self, memories):
        self.v1 = type("V1", (), {"memories": memories})()


@pytest.fixture(autouse=True)
def clear_everos_env(monkeypatch):
    for key in ["EVEROS_API_KEY", "EVEROS_TRIAL_USER_ID", "EVEROS_TRIAL_SESSION_ID"]:
        monkeypatch.delenv(key, raising=False)


def _sample_response():
    return {
        "data": {
            "episodes": [
                {
                    "id": "ep1",
                    "episode": "User prefers delegated coding work with opencode and mimo.",
                    "atomic_facts": [
                        {"id": "f1", "atomic_fact": "Use opencode for complex multi-file work.", "score": 0.9},
                        {"id": "f2", "atomic_fact": "Use opencode for complex multi-file work.", "score": 0.8},
                    ],
                }
            ],
            "profiles": [
                {
                    "id": "p1",
                    "profile_data": {"embed_text": "tool_policy: manager delegates and verifies results."},
                    "score": 0.7,
                }
            ],
            "raw_messages": [{"id": "r1", "content": "Raw note should be extractable."}],
        }
    }


def test_extract_text_items_from_everos_response():
    items = _extract_text_items(_sample_response())
    texts = [item["text"] for item in items]
    assert "User prefers delegated coding work with opencode and mimo." in texts
    assert "Use opencode for complex multi-file work." in texts
    assert "tool_policy: manager delegates and verifies results." in texts
    assert "Raw note should be extractable." in texts


def test_format_items_deduplicates_and_respects_budget():
    items = _extract_text_items(_sample_response())
    formatted = _format_items(items, max_chars=220)
    assert formatted.count("Use opencode for complex multi-file work.") == 1
    assert formatted.startswith("- [episode]")
    assert len(formatted) <= 260


def test_load_config_env_and_json(tmp_path, monkeypatch):
    monkeypatch.setenv("EVEROS_API_KEY", "env-key")
    (tmp_path / "everos.json").write_text(
        json.dumps({"user_id": "lan", "top_k": 9, "auto_sync": True}),
        encoding="utf-8",
    )
    cfg = _load_config(str(tmp_path))
    assert cfg["api_key"] == "env-key"
    assert cfg["user_id"] == "lan"
    assert cfg["top_k"] == 9
    assert cfg["auto_sync"] is True


def test_is_available_requires_api_key(monkeypatch):
    provider = EverOSMemoryProvider()
    assert provider.is_available() is False
    monkeypatch.setenv("EVEROS_API_KEY", "test-key")
    assert provider.is_available() is True


def test_search_tool_calls_everos_and_formats_results(monkeypatch):
    memories = FakeMemoriesAPI(_sample_response())
    provider = EverOSMemoryProvider()
    provider.initialize("session", hermes_home="")
    provider._user_id = "lan-user"
    monkeypatch.setattr(provider, "_get_client", lambda: FakeClient(memories))

    payload = json.loads(provider.handle_tool_call("everos_search", {"query": "opencode", "top_k": 3}))

    assert payload["count"] >= 3
    assert "opencode" in payload["result"]
    call = memories.search_calls[0]
    assert call["filters"] == {"user_id": "lan-user"}
    assert call["query"] == "opencode"
    assert call["top_k"] == 3
    assert call["method"] == "hybrid"


def test_prefetch_queues_and_returns_fenced_context(monkeypatch):
    memories = FakeMemoriesAPI(_sample_response())
    provider = EverOSMemoryProvider()
    provider.initialize("session", hermes_home="")
    monkeypatch.setattr(provider, "_get_client", lambda: FakeClient(memories))

    provider.queue_prefetch("tool workers")
    assert provider._prefetch_thread is not None
    provider._prefetch_thread.join(timeout=2)
    result = provider.prefetch("tool workers")

    assert "<everos-memory-context>" in result
    assert "supplemental recalled memory context" in result
    assert "opencode" in result


def test_auto_sync_disabled_by_default(monkeypatch):
    memories = FakeMemoriesAPI()
    provider = EverOSMemoryProvider()
    provider.initialize("session", hermes_home="")
    monkeypatch.setattr(provider, "_get_client", lambda: FakeClient(memories))

    provider.sync_turn("hello", "hi")

    assert provider._sync_thread is None
    assert memories.add_calls == []


def test_auto_sync_can_write_turns(tmp_path, monkeypatch):
    (tmp_path / "everos.json").write_text(json.dumps({"auto_sync": True, "user_id": "lan"}), encoding="utf-8")
    memories = FakeMemoriesAPI()
    provider = EverOSMemoryProvider()
    provider.initialize("session", hermes_home=str(tmp_path))
    monkeypatch.setattr(provider, "_get_client", lambda: FakeClient(memories))

    provider.sync_turn("hello", "hi")
    assert provider._sync_thread is not None
    provider._sync_thread.join(timeout=2)

    assert len(memories.add_calls) == 1
    call = memories.add_calls[0]
    assert call["user_id"] == "lan"
    assert call["session_id"] == "hermes-everos-auto-sync"
    assert call["messages"][0]["sender_id"] == "lan"
    assert call["messages"][0]["role"] == "user"
    assert call["messages"][1]["role"] == "assistant"


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits not enforced on Windows")
def test_save_config_sets_owner_only_permissions(tmp_path):
    provider = EverOSMemoryProvider()
    provider.save_config({"api_key": "test-key"}, str(tmp_path))
    config_file = tmp_path / "everos.json"
    assert config_file.exists()
    mode = stat.S_IMODE(config_file.stat().st_mode)
    assert mode == 0o600
