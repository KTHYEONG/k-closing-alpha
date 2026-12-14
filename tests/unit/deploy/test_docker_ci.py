def test_dockerfile_installs_libgomp_and_ripgrep_and_syncs_frozen() -> None:
    from pathlib import Path

    text = Path("Dockerfile").read_text(encoding="utf-8")

    assert "libgomp1" in text
    assert "ripgrep" in text
    assert "uv sync --frozen" in text


def test_dockerignore_excludes_secrets_and_runtime_data() -> None:
    from pathlib import Path

    text = Path(".dockerignore").read_text(encoding="utf-8")

    for entry in (".env", ".git", "data/", "artifacts/"):
        assert entry in text, entry


def test_deploy_workflow_gates_build_on_tests_and_targets_arm64() -> None:
    from pathlib import Path

    text = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")

    assert "uv run pytest -q" in text
    assert "platforms: linux/arm64" in text
    build_block = text.split("build-and-push:", 1)[1].split("\n  deploy:", 1)[0]
    # Build waits only for the runtime-impact classifier, never for the test job.
    assert "needs: changes\n" in build_block
    deploy_block = text.split("\n  deploy:", 1)[1]
    assert "needs: [changes, test, build-and-push]" in deploy_block


def test_dockerfile_and_dockerignore_and_workflow_content() -> None:
    test_dockerfile_installs_libgomp_and_ripgrep_and_syncs_frozen()
    test_dockerignore_excludes_secrets_and_runtime_data()
    test_deploy_workflow_gates_build_on_tests_and_targets_arm64()



def test_image_bakes_code_commit_from_ci_build_arg() -> None:
    from pathlib import Path

    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")

    # Then: 컨테이너에는 .git이 없으므로 커밋은 빌드 인자로만 들어온다
    assert "ARG KCA_CODE_COMMIT=UNKNOWN" in dockerfile
    assert "ENV KCA_CODE_COMMIT=${KCA_CODE_COMMIT}" in dockerfile
    # 의존성 레이어 캐시를 깨지 않도록 마지막 uv sync 뒤에 선언
    assert dockerfile.rindex("uv sync --frozen --no-dev") < dockerfile.index("ARG KCA_CODE_COMMIT")
    assert "KCA_CODE_COMMIT=${{ github.sha }}" in workflow


def test_dockerfile_keeps_uv_cache_out_of_image() -> None:
    from pathlib import Path

    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")

    assert dockerfile.splitlines()[0].startswith("# syntax=docker/dockerfile:1")
    assert "UV_CACHE_DIR=/root/.cache/uv" in dockerfile
    assert dockerfile.count("--mount=type=cache,target=/root/.cache/uv,sharing=locked") == 2
    assert "UV_NO_SYNC=1" in dockerfile
    assert "libgomp1" in dockerfile
    assert "ripgrep" in dockerfile


def test_dockerfile_bakes_bytecode_after_final_sync() -> None:
    from pathlib import Path

    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")

    lines = [line for line in dockerfile.splitlines() if not line.lstrip().startswith("#")]
    code = "\n".join(lines)

    assert code.index("UV_COMPILE_BYTECODE=1") < code.index("uv sync --frozen")
    assert "RUN python -m compileall -q src" in lines
    final_sync = code.rindex("uv sync --frozen --no-dev")
    compile_step = code.index("RUN python -m compileall -q src")
    assert final_sync < compile_step < code.index("ARG KCA_CODE_COMMIT")


def test_deploy_validates_commit_image_before_moving_latest() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")

    pull = "vps_pull_verified ghcr.io/kthyeong/k-closing-alpha $COMMIT_SHA"
    run = "docker run --rm -v ~/k-closing-alpha/artifacts:/app/artifacts:ro -v ~/quant-strategy-store:/run/strategy-store:ro -e KCA_STRATEGY_STORE=/run/strategy-store/current ghcr.io/kthyeong/k-closing-alpha:sha-$COMMIT_SHA uv run python -m src.tools.deploy_preflight"
    tag = "vps_promote_latest ghcr.io/kthyeong/k-closing-alpha $COMMIT_SHA"
    reset = "git reset --hard $COMMIT_SHA"

    positions = [workflow.index(line) for line in (pull, run, tag, reset)]
    assert positions == sorted(positions)
    assert "docker pull ghcr.io/kthyeong/k-closing-alpha:latest" not in workflow


def test_deploy_waits_for_blackout_before_moving_latest() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")

    preflight = "src.tools.deploy_preflight"
    wait = "src.tools.deploy_window --wait"
    tag = "vps_promote_latest ghcr.io/kthyeong/k-closing-alpha $COMMIT_SHA"
    reset = "git reset --hard $COMMIT_SHA"

    positions = [workflow.index(line) for line in (preflight, wait, tag, reset)]
    assert positions == sorted(positions)


def test_deploy_job_serialized_and_bounded() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")
    deploy_job = workflow.split("build-and-push", 1)[1]

    assert "concurrency:" in deploy_job
    assert "cancel-in-progress: false" in deploy_job
    assert "timeout-minutes:" in deploy_job


def test_deploy_waits_for_host_units_before_converge() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")

    superseded = "SKIP: superseded by"
    wait = "wait-host-units-idle-$COMMIT_SHA.sh ~/k-closing-alpha 4200 30"
    promote = "vps_stage promote"
    reset = "git reset --hard $COMMIT_SHA"

    positions = [workflow.index(line) for line in (superseded, wait, promote, reset)]
    assert positions == sorted(positions)
    assert "vps_fail host_units_busy" in workflow


def test_deploy_skips_superseded_commit() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")
    tag = "vps_promote_latest ghcr.io/kthyeong/k-closing-alpha $COMMIT_SHA"

    assert "LATEST_MAIN_SHA" in workflow
    assert "git ls-remote" in workflow
    assert workflow.index("LATEST_MAIN_SHA") < workflow.index(tag)
    assert "SKIP: superseded by" in workflow


def test_watchdog_workflow_schedule_and_probe() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/watchdog.yml").read_text(encoding="utf-8")

    assert 'cron: "40 22 * * *"' in workflow
    # The ops key is forced through krx-alpha deploy/host/ci-ops-gate.sh, which maps this name to
    # `uv run --no-sync python -m src.tools.watchdog_probe` in ~/k-closing-alpha.
    assert 'ssh $SSH_OPTS "$REMOTE_USER@$HOST" kca-watchdog-probe' in workflow
    assert "secrets.SSH_OPS_KEY" in workflow
    assert "secrets.SSH_PRIVATE_KEY" not in workflow
    assert "StrictHostKeyChecking=yes" in workflow
    assert Path("src/tools/watchdog_probe.py").is_file()
    assert "tailscale/github-action" in workflow
    assert "timeout-minutes:" in workflow


def _kst_fire_slots_of_cron(expr: str) -> set[tuple[int, str]]:
    """(KST weekday with Monday=0, KST HH:MM) of every UTC fire of a cron with integer minute and hour."""
    from datetime import UTC, date, datetime, time, timedelta, timezone

    minute, hour, _dom, _month, dow = expr.split()
    assert minute.isdigit() and hour.isdigit()
    cron_days: set[int] = set()
    for part in dow.split(","):
        if part == "*":
            cron_days.update(range(7))
        elif "-" in part:
            low, high = (int(bound) for bound in part.split("-"))
            cron_days.update(range(low, high + 1))
        else:
            cron_days.add(int(part))
    monday_utc = date(2026, 11, 2)
    kst = timezone(timedelta(hours=9))
    slots: set[tuple[int, str]] = set()
    for cron_day in cron_days:
        # Cron 0 and 7 are Sunday; monday_utc anchors the UTC weekday of each cron day.
        utc_day = monday_utc + timedelta(days=(cron_day - 1) % 7)
        fire = datetime.combine(utc_day, time(int(hour), int(minute)), tzinfo=UTC)
        local = fire.astimezone(kst)
        slots.add((local.weekday(), local.strftime("%H:%M")))
    return slots


def test_watchdog_cron_covers_every_kst_weekday() -> None:
    import re
    from pathlib import Path

    workflow = Path(".github/workflows/watchdog.yml").read_text(encoding="utf-8")
    expr = re.search(r'cron:\s*"([^"]+)"', workflow).group(1)
    slots = _kst_fire_slots_of_cron(expr)

    assert {weekday for weekday, _ in slots} == set(range(7))
    assert {clock for _, clock in slots} == {"07:40"}


def test_watchdog_cron_expansion_detects_old_weekday_gap() -> None:
    assert {weekday for weekday, _ in _kst_fire_slots_of_cron("40 22 * * 1-5")} == {1, 2, 3, 4, 5}


def test_watchdog_checks_ghcr_pat_expiry() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/watchdog.yml").read_text(encoding="utf-8")

    assert "github-authentication-token-expiration" in workflow


def test_deploy_workflow_builds_native_arm64_and_tags_commit_sha() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")

    assert "runs-on: ubuntu-24.04-arm" in workflow
    assert "platforms: linux/arm64" in workflow
    assert "linux/amd64" not in workflow
    assert "setup-qemu-action" not in workflow
    assert "sha-${{ github.sha }}" in workflow
    assert "${{ env.IMAGE }}:latest" in workflow
    build_block = workflow.split("build-and-push:", 1)[1].split("\n  deploy:", 1)[0]
    # Build waits only for the runtime-impact classifier, never for the test job.
    assert "needs: changes\n" in build_block
    deploy_block = workflow.split("\n  deploy:", 1)[1]
    assert "needs: [changes, test, build-and-push]" in deploy_block
    assert "uv run pytest -q" in workflow
    assert "KCA_CODE_COMMIT=${{ github.sha }}" in workflow


def test_build_runs_in_parallel_with_tests() -> None:
    from pathlib import Path

    text = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")

    build_block = text.split("build-and-push:", 1)[1].split("\n  deploy:", 1)[0]
    # Build waits only for the runtime-impact classifier, never for the test job.
    assert "needs: changes\n" in build_block
    deploy_block = text.split("\n  deploy:", 1)[1]
    assert "needs: [changes, test, build-and-push]" in deploy_block


def test_deploy_verifies_commit_image_before_any_wait() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")

    markers = (
        "vps_pull_verified ghcr.io/kthyeong/k-closing-alpha $COMMIT_SHA",
        "src.tools.deploy_preflight",
        "src.tools.deploy_window --wait",
        'LATEST_MAIN_SHA" != ',
        "vps_promote_latest ghcr.io/kthyeong/k-closing-alpha $COMMIT_SHA",
        "git reset --hard $COMMIT_SHA",
    )
    positions = [workflow.index(marker) for marker in markers]
    assert positions == sorted(positions)


def test_deploy_never_prunes_images() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")

    assert "image prune" not in workflow


def test_build_stamps_revision_label() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")

    assert "org.opencontainers.image.revision=${{ github.sha }}" in workflow


def test_every_job_is_time_bounded_and_pinned() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")

    test_block = workflow.split("\n  test:", 1)[1].split("\n  build-and-push:", 1)[0]
    build_block = workflow.split("\n  build-and-push:", 1)[1].split("\n  deploy:", 1)[0]
    deploy_block = workflow.split("\n  deploy:", 1)[1]
    for name, block in (("test", test_block), ("build-and-push", build_block), ("deploy", deploy_block)):
        assert "timeout-minutes" in block, name
    assert "ubuntu-latest" not in workflow
    assert "actions/checkout@v4" not in workflow


def test_vendored_kit_matches_contract() -> None:
    from pathlib import Path

    text = Path("deploy/vps-deploy-lib.sh").read_text(encoding="utf-8")

    assert "VPS_DEPLOY_CONTRACT_VERSION=1" in text
    assert ".local/state/vps-deploy" in text
    assert "image.lock" in text


def test_deploy_creates_lib_staging_dir_before_upload() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")

    # scp does not create missing parent directories on the host.
    mkdir = 'mkdir -p ~/k-closing-alpha/.deploy"'
    upload = "scp $SSH_OPTS deploy/vps-deploy-lib.sh"
    assert mkdir in workflow
    assert workflow.index(mkdir) < workflow.index(upload)


def test_deploy_workflow_runs_static_checks_before_pytest() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")

    test_block = workflow.split("\n  test:", 1)[1].split("\n  build-and-push:", 1)[0]
    assert "uv run ruff check src tests tools" in test_block
    assert "uv run mypy src" in test_block
    assert test_block.index("uv sync --frozen") < test_block.index("uv run ruff check")
    assert test_block.index("uv run ruff check") < test_block.index("uv run mypy src")
    assert test_block.index("uv run mypy src") < test_block.index("uv run pytest -q")
    assert "continue-on-error" not in test_block


def test_deploy_runs_the_cross_project_window_gate_after_own_gates_and_publishes_windows() -> None:
    from pathlib import Path

    workflow = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")
    gate = (
        "if [ -x ~/.local/lib/vps-host/vps_window_gate.py ] || [ -f ~/.local/lib/vps-host/vps_window_gate.py ]; "
        "then python3 ~/.local/lib/vps-host/vps_window_gate.py --exclude-project k-closing-alpha --wait --max-wait-s 5400; fi"
    )
    assert workflow.count(gate) == 1
    own_blackout = workflow.index("vps_stage blackout_wait")
    own_units = workflow.index("vps_stage host_units_wait")
    gate_at = workflow.index(gate)
    converge = workflow.index("vps_stage converge")
    assert own_blackout < own_units < gate_at < converge
    recheck = workflow.index("src.tools.deploy_window --wait", gate_at)
    assert gate_at < recheck < converge
    publish = workflow.index("src.tools.deploy_window --publish ~/.config/vps-windows/k-closing-alpha.json")
    assert workflow.index("src.tools.code_sync --sha") < publish
