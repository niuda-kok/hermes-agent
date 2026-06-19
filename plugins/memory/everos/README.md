# EverOS Memory Provider

EverOS Cloud sidecar memory provider for Hermes Agent.

This provider supplements the built-in `MEMORY.md` / `USER.md` snapshot with semantic recall from EverOS Cloud. It is designed as a sidecar: native memory and Wiki remain authoritative, while EverOS provides additional recall when relevant.

## Default behavior

- `auto_recall: true` — queue a background EverOS search after each turn and inject the result on the next turn.
- `auto_sync: false` — completed turns are **not** written to EverOS unless explicitly enabled.
- Tool exposed: `everos_search`.

## Setup

```bash
hermes memory setup
# choose everos
```

Or configure manually:

```yaml
memory:
  provider: everos
```

Secrets go in `.env`:

```bash
EVEROS_API_KEY=...
```

Optional profile-local config lives at `$HERMES_HOME/everos.json`:

```json
{
  "user_id": "hermes_office_llm_trial",
  "session_id": "hermes-everos-auto-sync",
  "auto_recall": true,
  "auto_sync": false,
  "method": "hybrid",
  "memory_types": ["episodic_memory", "profile"],
  "top_k": 5,
  "max_context_chars": 1200
}
```

## Safety model

- Use EverOS as supplemental recall only.
- Keep detailed operational knowledge in Wiki.
- Keep hard safety rules in native memory.
- Leave `auto_sync` disabled until the user explicitly wants live turn capture.
- Do not sync secrets, credentials, private keys, or raw sensitive material.

## Tools

### `everos_search`

Searches EverOS memory and returns formatted result snippets.

Parameters:

- `query` — search text.
- `top_k` — max results, default 5, max 20.
- `method` — `keyword`, `vector`, `hybrid`, or `agentic`.
- `include_original_data` — include raw messages when available; default false.
