"""Trading-operation settings domain (TradingSettings): API concurrency limit and paper-trading sizing."""

from __future__ import annotations

from src.config._env import EnvSettings


class TradingSettings(EnvSettings):
    """당일 운영 API 동시성 한도 및 모의 운용 사이징 설정."""

    # API 요청 제한
    API_SEMAPHORE_LIMIT: int = 8

    # 모의 운용 시드(원). 정수 주식수 산정의 분자.
    PAPER_SEED_CAPITAL: int = 10_000_000
