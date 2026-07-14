# hermes-memory-brainbox

Brainbox as Hermes Agent's external memory provider. Port of
[openclaw-memory-brainbox](../openclaw-brainbox) onto the Hermes
`MemoryProvider` ABC (verified against hermes-agent v0.18.2).

What you get over the built-in MEMORY.md layer:

- **Graph recall** — salience-ranked, confidence-graded, evidence-tagged
  results from your Brainbox tenant (memories, lessons, documents, past
  sessions), with honest abstention (`abstain: true` instead of noise).
- **Wake brief** — session context auto-injected on the first turn
  (recent sessions, top lessons, scar tissue), decided by hooks, not the model.
- **Server-side dreaming** — every turn feeds a local digest buffer; at
  session end the digest is filed via `end_session` and distilled into
  lesson proposals by the Brainbox dream cycle.
- **Write mirroring** — built-in MEMORY.md adds are mirrored to the graph.
- **One brain, many agents** — the same tenant serves Claude Code,
  Claude Desktop, OpenClaw and Hermes.

## Install

```bash
hermes plugins install CIF-AI/hermes-brainbox
hermes memory setup        # pick: brainbox
# or manually in ~/.hermes/config.yaml:
#   memory:
#     provider: brainbox
```

Working on the plugin itself? Symlink your checkout instead:

```bash
ln -s ~/hermes-brainbox ~/.hermes/plugins/brainbox
```

## Auth — never put the key in plaintext config

Resolution order at runtime:

1. Env: `BRAINBOX_BBK` (also accepts `BRAINBOX_API_KEY`, `BRAINBOX_KEY`)
2. macOS Keychain: `security find-generic-password -s brainbox-api-key -w`

```bash
security add-generic-password -a "$USER" -s brainbox-api-key -w 'bbk_...' -U
```

## Transport

- `brainbox_search` + automatic prefetch → REST `POST /ask` (recall hot path)
- `brainbox_get` / `brainbox_store` / choreography → `POST /mcp`
  (hand-rolled JSON-RPC streamable-HTTP client, no SDK) — these need
  server-side embeddings and R2.

No call ever raises. On backend failure tools return
`{disabled: true, unavailable: true, error}` and a cooldown window opens
(default 60s), so a dead backend costs one timeout — not one per turn.
Missed session closes degrade, never corrupt (server lazy-closes + TTL sweep).

## Config (`~/.hermes/brainbox.json`, all optional)

| key                    | default                          |                                    |
| ---------------------- | -------------------------------- | ---------------------------------- |
| `base_url`             | `https://brainbox-mcp.thexi.dev` |                                    |
| `request_timeout_s`    | `8.0`                            | per-request timeout                |
| `failure_cooldown_s`   | `60.0`                           | backoff after a backend failure    |
| `auto_recall`          | `true`                           | per-turn prefetch injection        |
| `recall_limit`         | `6`                              | results per automatic recall       |
| `session_choreography` | `true`                           | wake brief + end-of-session digest |
| `mirror_memory_writes` | `true`                           | mirror MEMORY.md adds to the graph |

Non-primary agent contexts (cron, subagents, flush turns) never open
sessions or mirror writes — their prompts would corrupt the tenant's
session history.
