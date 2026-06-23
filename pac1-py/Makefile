# AICODE-NOTE: Keep these wrappers aligned with the README commands so the sample
# stays trivial to run from a fresh checkout without inventing parallel workflows.
PROD_REPLAY_RUN_IDS ?= run-22VPUTEvpUdc8DvHa3BBGzNUc run-22VTyEykMEFWpsXagPWFvujAX run-22VVwFFxdKP17R1BXMEDyRE5y run-22VXqhuydYn9BCAkCfNLF6hat run-22VgdLSnejxkkhdNbQDvFJ3FE run-22VjxSYQDUjPJx4h9WNgDZ4An run-22VmdapiiMKYsvcmtbiNttdc4 run-22VqHVW6rbjX25CJ1HR1nWRo3 run-22VrcweAHXRS8gyjm7wAtU1F5

.PHONY: sync run task codex codex-task prod-check prod-preflight prod-replay codex-prod summarize dot-check test

sync:
	uv sync

run:
	uv run python main.py

task:
	@if [ -z "$(TASKS)" ]; then echo "usage: make task TASKS='t01 t03'"; exit 1; fi
	uv run python main.py $(TASKS)

codex:
	uv run python -u main_codex.py

codex-task:
	@if [ -z "$(TASKS)" ]; then echo "usage: make codex-task TASKS='t01 t03'"; exit 1; fi
	uv run python -u main_codex.py $(TASKS)

prod-check:
	uv run python prod_guard.py --dev-run-id "$${DEV_RUN_ID:-run-22VP5RX4zoavLeaN63Htw29dy}"

prod-preflight:
	uv run python prod_guard.py --codex-smoke --dev-run-id "$${DEV_RUN_ID:-run-22VP5RX4zoavLeaN63Htw29dy}"

prod-replay:
	@for run_id in $(PROD_REPLAY_RUN_IDS); do \
		uv run python prod_replay.py --run-id "$$run_id" || exit $$?; \
	done

codex-prod:
	@if [ "$${CONFIRM_PROD:-}" != "1" ]; then echo "usage: CONFIRM_PROD=1 DEV_RUN_ID=run-22VP5RX4zoavLeaN63Htw29dy make codex-prod"; exit 1; fi
	@for run_id in $(PROD_REPLAY_RUN_IDS); do \
		uv run python prod_replay.py --run-id "$$run_id" || exit $$?; \
	done
	uv run python prod_guard.py --confirm-prod --codex-smoke --dev-run-id "$${DEV_RUN_ID:-run-22VP5RX4zoavLeaN63Htw29dy}"
	BENCH_ID=bitgn/pac1-prod uv run python -u main_codex.py

summarize:
	uv run python summarize_runs.py --run-id "$${RUN_ID:-latest}"

dot-check:
	@for f in ../docs/architecture/pipelines/*.dot; do \
		dot -Tsvg "$$f" -o "/tmp/$$(basename "$$f").svg" || exit $$?; \
	done

test:
	python3 -m unittest tests.test_run_harness tests.test_codex_solver tests.test_main_codex tests.test_prod_guard tests.test_semantic_guards tests.test_prod_replay tests.test_dot_validation tests.test_exoskeleton_router tests.test_exoskeleton_evidence tests.test_exoskeleton_mutation tests.test_exoskeleton_finance tests.test_exoskeleton_project_graph -v
