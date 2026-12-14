# syntax=docker/dockerfile:1.7
FROM python:3.11.18-slim-trixie AS base

COPY --from=ghcr.io/astral-sh/uv:0.12.20 /uv /uvx /bin/

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Seoul \
    UV_LINK_MODE=copy \
    UV_CACHE_DIR=/root/.cache/uv \
    UV_NO_SYNC=1 \
    UV_COMPILE_BYTECODE=1
# UV_NO_SYNC: 빌드시 --no-dev --frozen 으로 굳힌 venv를 uv run 이 런타임에
# 다시 동기화(=dev 의존성까지 재설치)하지 않도록 막는다. 실측: 이 변수 없이
# 컨테이너에서 uv run 을 실행하면 매번 mypy/ruff 등 14개 dev 패키지를
# 네트워크로 재설치했다.
# UV_COMPILE_BYTECODE: every job is a fresh `docker run --rm`, so bytecode must be baked into the image
# or each start recompiles. PYTHONDONTWRITEBYTECODE=1 stays: the non-root --user cannot write at runtime.

# lightgbm 은 OpenMP 런타임(libgomp)을 요구한다 (VPS 실측: 누락 시 ImportError).
# ripgrep 은 test_kis_client_facade_removed.py 등 코드베이스 스캔 테스트가 요구한다.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ripgrep \
    && rm -rf /var/lib/apt/lists/*

# 의존성 레이어: pyproject/uv.lock 변경 시에만 재설치된다.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked uv sync --frozen --no-dev --no-install-project

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked uv sync --frozen --no-dev
# The project is installed in place, so uv does not compile src.
RUN python -m compileall -q src
# 컨테이너에는 .git이 없어 재학습 레지스트리의 코드 커밋을 빌드 인자로 주입한다
ARG KCA_CODE_COMMIT=UNKNOWN
ENV KCA_CODE_COMMIT=${KCA_CODE_COMMIT}
