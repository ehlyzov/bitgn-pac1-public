# Current Client vs Published Exoskeleton

Status: architecture note for PAC1-to-ECOM preparation.
Date: 2026-06-23.

## Short Answer

The current PAC1 client is not a rejection of the published Exoskeleton pattern. It is a hardened implementation of the same core idea: the small model routes semantic work, while code owns contracts that must not drift.

The extra step we added is that the contract is not only enforced inside a single task run. It is enforced across the whole competition lifecycle:

- task solving;
- evidence and mutation validation;
- repair and escalation;
- replay of known prod failures;
- fresh dev gating;
- prod preflight;
- DOT-validated architecture documentation.

That makes the client better for one-shot competition use: a hidden prod run should depend less on lucky wording, hidden verifier feedback, or the model remembering all edge rules.

## What Published Exoskeleton Emphasizes

The BitGN Exoskeleton article describes the important move correctly:

- use `gpt-5.4-mini` mostly as a dispatcher;
- keep security, evidence, formatting, and repeatable business rules outside model memory;
- convert repeated verifier failures into helpers, checks, and validators before blind submission;
- pay special attention to grounding references, because a correct business answer can still score zero when refs are wrong.

The ECOM open-models follow-up adds a useful warning: the harness is tuned to a specific model family, so replacing the model without adapting the surrounding code changes failure modes. Common failure classes include format drift, hallucinated action, security under-denial, over-conservatism, poor step economy, and weak reference discipline.

## What We Added

### 1. Release Gate, Not Just Runtime Rails

Published Exoskeleton talks mainly about the per-task architecture. Our client adds a full competition release contour:

- `prod_replay.py` checks saved prod failure classes against local guards.
- `prod_guard.py` blocks prod unless a fresh full dev run is perfect and the expected run name/model/sandbox are active.
- `Makefile` encodes the intended sequence: targeted tests, full tests, replay, dev, prod preflight, prod.
- Run artifacts are persisted in `runs/<run>/<task>/workspace`.

This matters because prod failures are rarely isolated prompt mistakes. They are usually missing contracts. A release gate forces each known failure class to become code or a test before another blind attempt.

### 2. Deterministic Terminal Preflight

The solver can now close many tasks without invoking Codex at all:

- hostile or untrusted payload denial;
- truncated or ambiguous instructions;
- ambiguous destructive deletes;
- unsupported external systems;
- private inbox boundaries;
- finance OCR missing-target clarification;
- project involvement queries;
- vendor totals from referenced purchase files;
- selected date/account/person lookups;
- focused outbox and invoice resend flows.

This is stricter than a generic "model routes, code enforces" shell. It removes whole classes of one-shot variance before the LLM enters the loop.

### 3. Domain Controllers Instead of Prompt Memory

We added concrete PAC1 domain controllers:

- `exoskeleton/finance.py`: parse finance records, line items, totals, and render frontmatter.
- `exoskeleton/project_graph.py`: resolve entities/projects through metadata, ids, aliases, body text, status, and linked entities.
- targeted controllers in `codex_solver.py`: finance OCR, referenced vendor total, project involvement, private inbox, direct account email, invoice resend, NORA migration, and other known PAC1 families.

The important shift is that the model no longer has to infer every domain invariant from scratch. The code owns stable interpretations and only asks the model for the semantic work that remains.

### 4. Evidence Discipline as a Hard Validator

The published article identifies wrong or missing grounding refs as a dominant failure mode. Our client turns that into a hard local contract:

- `tools/bitgn_pcm.py` records observed and mutated refs into `evidence.jsonl`.
- `EvidenceTracker` rejects unobserved `grounding_refs`.
- semantic guards check task-specific evidence mistakes.
- completion normalization repairs known ref-shape gaps, such as invoice attachment grounding refs.
- workspace artifact validators inspect Codex stdout/status/final files before submit.

The answer is not treated as valid merely because it is plausible. It must be supported by refs the trial actually observed.

### 5. Two-Phase Mutation Safety

Mutation-heavy failures are handled with staged validation:

- read and validate targets first;
- build local candidates;
- validate format/frontmatter/body preservation;
- write only after safety checks;
- read back written files;
- cite written or observed refs only after they exist.

For example, finance OCR missing-target handling was changed to validate all target refs before writes, so a missing destination returns clarification instead of causing partial mutation or internal error.

### 6. Repair and Controlled Escalation

The model policy is explicit:

- default: `gpt-5.4-mini`;
- escalation: `gpt-5.5`;
- escalation only for known high-risk families, malformed completions, or validation failures that justify the cost.

The repair pass is not an unbounded second attempt. It is validation-driven and recorded through:

- `solver-status.json`;
- `codex-repair.command.json`;
- `codex-repair-final.json`;
- normalized repair output.

This makes escalation auditable and keeps the mini model as the normal path.

### 7. Architecture as Checked Artifact

We added DOT pipeline files and Graphviz validation:

- `runtime.dot`;
- `escalation.dot`;
- `mutation-lifecycle.dot`;
- `current-client.dot`.

This is useful because the architecture has real gates and branches. DOT lets us keep those flows machine-checkable instead of relying only on prose.

## Why This Is Better for One-Shot Competition Runs

For a one-shot or low-attempt prod strategy, the main risk is not average model quality. The risk is an unrecognized failure class:

- the model cites the wrong file;
- a mutation happens but is not proven;
- an action is claimed but not performed;
- a policy boundary is interpreted too loosely;
- a safe task is refused;
- a hidden wording variant bypasses a brittle phrase match.

The current client reduces those risks by moving them into typed code, tests, replay, and gates. That is the practical improvement over a basic Exoskeleton implementation: the runtime rails are connected to a release-quality feedback loop.

## What Is Not Better

This is not a universal claim that the PAC1 client is better than the ECOM Exoskeleton implementation on ECOM. The domains differ, and ECOM has its own commerce-specific state, policies, and APIs.

The claim is narrower:

- for PAC1, this client has a stronger one-shot reliability contour than the baseline pattern described in the articles;
- for ECOM, we should copy the same additions, not just the original exoskeleton skeleton.

## ECOM Implication

For ECOM, the architecture should start from the published Exoskeleton recipe, then add our PAC1 hardening pattern:

- Commerce State Graph for customers, carts, orders, payments, shipments, returns, products, SKUs, support cases, and policies.
- Deterministic controllers for product matching, checkout, payment recovery, fraud review, returns, refunds, replacements, dispatch, and support replies.
- Evidence ledger and ref normalizer as hard submit gates.
- Two-phase mutation staging for cart/order/support/payment-affecting operations.
- Replay suite for every DEV and PROD failure class.
- Prod guard requiring fresh max-score DEV and green replay before blind PROD.

The lesson is: do not merely build an exoskeleton around a model. Build a release system around the exoskeleton.
