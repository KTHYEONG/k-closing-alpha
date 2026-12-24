# Operating Manual: K-Closing Alpha

> **Domain Identity:** KRX market-on-close (MOC) auction imbalance research & systematic execution platform.

## Goal
Priority when goals conflict: (1) no unintended live orders (2) causally valid research, net of friction.

## Domain Boundaries
- **Strict Temporal Causality:** Zero look-ahead bias. Decision-making state and execution state must be strictly causal. Never execute fills against unobservable prices or simultaneous same-bar settlement.
- **Execution Friction Integrity:** All return evaluations must deduct real-world market friction: statutory transaction taxes, exchange/broker fees, and market impact/slippage.
- **Time-Series Embargo & Leakage Prevention:** Model training and evaluation must enforce strict temporal separation and embargo periods to prevent label and feature leakage.
- **Session Concurrency & Broker Quotas:** Use robust process serialization (e.g. kernel locks) to prevent concurrent execution conflicts. Strictly respect broker API rate limits.
- **Core Quant Invariants (details: `.agents/rules/domain.md`):** Point-in-time data only, no lookahead; historical universe including delisted names; results net of friction with capacity limits; no magic numbers (typed `Spec`/`Config`); ledgers conserve exactly (integer base units/`Decimal`); on anomalies fail closed to `NO_TRADE`.

## Project Tools
- Before touching broker API code (TR ids, paths, fields, limits): query the official spec with `uv run --project ~/quant-ops api-manager-spec lookup <ls|kiwoom|kis|dbsec> <TR or path>`; narrative docs live in `~/quant-ops/docs/brokers/`; never copy broker docs into this repo
- Instruction budget: `uv run python tools/instruction_budget.py`; commit guard (once per clone): `git config core.hooksPath .githooks`

<!-- common:begin (source: ~/.agents/skills/templates/agents/common.md — edit there, then run sync.py --sync) -->
## Working Agreement
- **Goal first:** work from the goal and its done criteria and choose the method yourself. Follow an exact procedure only where this file, a rule, or a skill states one (irreversible or order-sensitive work).
- **Act on diagnostics:** run read-only queries and experiments under `scratch/` without asking. An open-ended bug or anomaly question never changes production code or commits.
- **Skills:** `probe`, `spec`, `implement`, `check`, `refactor`, `commit`, `land` live in `~/.agents/skills`. A slash invocation runs that skill only and halts for review; `/land` is the autonomy opt-in.
- **Done:** the Workflow Profile `verify` passes and the changed behavior was observed (test, run, or probe). State failures and skipped steps plainly.
- **Commits:** only through the `commit` skill.

## Common Safety
- Externalize settings and validate them at application boundaries; never hardcode or log secrets.
- Temporary files stay under `scratch/`; never commit them or raw caches.
- Preview exact targets before any `rm`.

## Rules & Language
- Each `.agents/rules/*.md` declares its scope in `paths:` frontmatter: read every matching rule before editing a file. Read `config-flags.md` before adding or changing any on/off switch.
- Converse and report in Korean (card keys stay English); write instructions, specs, code, and docstrings in English.
<!-- common:end -->

## Workflow Profile
- verify: `uv run python tools/verify.py`
- test_scoped: `uv run pytest {files}`
- spec_dir: `docs/specs` (untracked; archive finished specs to `docs/specs/_done/`)
- scratch_dir: `scratch/` (never commit)
- high_risk_paths: `src/execution/**`, `src/api/**`, `src/strategy/**`, `src/serving/**`, `src/config/**`, `src/data/**`
- hard_stops: live broker orders or order TRs; exceeding broker API rate limits; removing process-serialization locks for concurrent sessions; exposing credentials; fills against unobservable prices or same-bar settlement
- commit_style: Korean `<type>: <summary <=50 chars>` + `- **Why:** <rationale>`; types feat/fix/refactor/chore/docs; no AI or co-author trailers; every commit via `/commit`
- artifact_language: English
- report_language: Korean (card keys stay English)
- rules: `.agents/rules/*.md`
