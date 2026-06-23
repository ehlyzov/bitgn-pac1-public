# BitGN PAC1 Codex Solver

This repository is a public snapshot of my BitGN PAC1 competition solver.

The final submitted run reached a perfect score on both public warmup and live production benchmarks:

- **PAC1-DEV:** `43.0 / 43`, run `run-22VsZFoUEBUM57ANAn7kcCWt5`
- **PAC1-PROD:** `104.0 / 104`, run `run-22Vsnry3XZ5N7eL9MwHyLZdfb`
- **Run name:** `[@aedificator]-[codex] For those who came after!`

## Leaderboard Proof

### PAC1-DEV

![PAC1 DEV leaderboard proof](assets/screenshots/pac1-dev-leaderboard.png)

### PAC1-PROD

![PAC1 PROD leaderboard proof](assets/screenshots/pac1-prod-leaderboard.png)

## Architecture

The solver uses a Python BitGN control plane and Codex CLI as the per-task solver, but the important part is the deterministic exoskeleton around it. The model is not trusted to remember every scoring contract. The code owns routing, preflight, evidence, mutation safety, replay, and production gates.

![PAC1 client architecture](assets/architecture/current-client.png)

The DOT source for this diagram is stored at [`docs/architecture/pipelines/current-client.dot`](docs/architecture/pipelines/current-client.dot).

## Core Idea

The implementation follows the Exoskeleton pattern, then hardens it for one-shot competition runs.

The default path is:

1. Python starts a BitGN run and one isolated trial workspace.
2. Deterministic preflight tries to close known task families without an LLM call.
3. If semantic work is needed, Codex CLI runs in the isolated workspace with a structured JSON output schema.
4. Runtime tool wrappers record observed and mutated references.
5. The completion is normalized, validated, and optionally repaired.
6. Production is blocked unless replay and fresh DEV evidence are green.

## What Was Built

### 1. Codex CLI solver path

- Added `pac1-py/main_codex.py` as the BitGN run/trial control plane.
- Added `pac1-py/codex_solver.py` as the per-trial solver.
- Kept BitGN protocol submission in Python, while Codex CLI solves inside an isolated workspace.
- Generated per-task workspace files: `task.md`, `AGENTS.md`, `completion.schema.json`, `.bitgn_trial.json`, and `tools/bitgn_pcm.py`.

### 2. Deterministic exoskeleton modules

- `pac1-py/exoskeleton/router.py`: task classification and model policy.
- `pac1-py/exoskeleton/finance.py`: finance record parsing, line item totals, and frontmatter rendering.
- `pac1-py/exoskeleton/project_graph.py`: entity/project resolution through ids, aliases, metadata, body text, and linked entities.
- `pac1-py/exoskeleton/evidence.py`: normalized evidence ledger support.
- `pac1-py/exoskeleton/mutation.py`: mutation staging and body-preservation checks.
- `pac1-py/exoskeleton/dot_validation.py`: DOT architecture validation.

### 3. Preflight controllers

The solver can close many high-risk or high-variance tasks before invoking Codex:

- hostile or untrusted payload denial;
- truncated instruction clarification;
- ambiguous destructive operation clarification;
- unsupported external system requests;
- private inbox disclosure boundaries;
- finance OCR missing-target clarification;
- finance line item and vendor total queries;
- referenced purchase filename normalization;
- invoice resend and attachment reference grounding;
- project involvement, status-count, and partner/entity graph queries;
- selected date, account, birthday, and follow-up workflows.

### 4. Evidence and semantic guards

- `tools/bitgn_pcm.py` records runtime reads/writes into `evidence.jsonl`.
- `EvidenceTracker` rejects grounding refs that were not observed during the trial.
- `semantic_guards.py` encodes recurring failure classes as local validators.
- Completion normalization repairs known ref-shape gaps before submission.
- Workspace artifact validators inspect Codex final output, status files, repair output, and stdout evidence.

### 5. Repair and escalation

The default model profile is:

- primary model: `gpt-5.4-mini`;
- escalation model: `gpt-5.5`;
- sandbox: `danger-full-access`.

Escalation is allowed only for explicit high-risk families, malformed completions, or validation failures. Repair attempts are recorded through `solver-status.json`, `codex-repair.command.json`, and normalized repair output.

### 6. Replay and production gates

- `pac1-py/prod_replay.py` classifies saved production failures and verifies that current guards cover them.
- `pac1-py/prod_guard.py` blocks production unless a fresh full DEV run is perfect and expected model/run-name settings are active.
- The Makefile encodes the intended flow: tests, replay, fresh DEV, production preflight, then production.

## Selected Run Evidence

Only the final passing DEV and PROD run artifacts are included:

- [`pac1-py/runs/run-22VsZFoUEBUM57ANAn7kcCWt5`](pac1-py/runs/run-22VsZFoUEBUM57ANAn7kcCWt5): DEV, `43/43`
- [`pac1-py/runs/run-22Vsnry3XZ5N7eL9MwHyLZdfb`](pac1-py/runs/run-22Vsnry3XZ5N7eL9MwHyLZdfb): PROD, `104/104`

The full per-task workspaces are intentionally not published here. The public artifact keeps the run manifest, progress, result, and summary for the two green runs without dumping local Codex stdout and machine-specific paths.

## Repository Layout

```text
pac1-py/
  main_codex.py              # BitGN run/trial lifecycle for Codex solver
  codex_solver.py            # per-trial solver, preflight, validation, repair
  exoskeleton/               # deterministic controllers and contracts
  semantic_guards.py         # recurring failure-class validators
  prod_replay.py             # saved production failure replay
  prod_guard.py              # production readiness gate
  run_harness.py             # evidence and workflow helpers
  tests/                     # regression and guard tests
  runs/                      # selected green DEV and PROD run artifacts
docs/architecture/
  current-client-vs-exoskeleton.md
  pipelines/current-client.dot
assets/
  architecture/current-client.png
  screenshots/
```

## How to Run

```bash
cd pac1-py
cp .env.example .env
```

Fill the required keys in `.env`, then:

```bash
make sync
make test
make prod-replay
make codex
```

Production is intentionally guarded:

```bash
DEV_RUN_ID=<fresh-green-dev-run-id> make prod-preflight
CONFIRM_PROD=1 DEV_RUN_ID=<fresh-green-dev-run-id> make codex-prod
```

## Why This Is More Than a Prompt

The main reliability improvement is architectural. The solver does not rely on one large prompt to handle hidden production wording. Instead, repeated scoring contracts were moved into code:

- read/write evidence is checked locally;
- high-risk actions have deterministic preflight;
- known prod failures become replay cases;
- model output is validated before submit;
- production requires fresh green DEV evidence.

That is what made the final production attempt reliable enough to score `104/104`.
