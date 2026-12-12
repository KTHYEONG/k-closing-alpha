#!/usr/bin/env bash
# Install KCA systemd user units and enable timers (WSL boot persistence).
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/systemd" && pwd)"
HOST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/host" && pwd)"
LIB_DIR="${HOME}/.local/lib/kca"
DEST_DIR="${HOME}/.config/systemd/user"

mkdir -p "${DEST_DIR}"
mkdir -p "${HOME}/.cache/kis"
chmod 700 "${HOME}/.cache/kis"
touch "${HOME}/.cache/kis/.host-admission"
install -d -m 700 "${LIB_DIR}"
for wrapper in kca-run kca-heavy-io; do
  WRAPPER_TMP="$(mktemp "${LIB_DIR}/.${wrapper}.XXXXXX")"
  install -m 0755 "${HOST_DIR}/${wrapper}" "${WRAPPER_TMP}"
  mv -f "${WRAPPER_TMP}" "${LIB_DIR}/${wrapper}"
done
cp "${SRC_DIR}"/kca-*.timer "${SRC_DIR}"/kca-*.service "${DEST_DIR}/"

systemctl --user daemon-reload

systemctl --user enable --now \
  kca-collect.timer \
  kca-predict.timer \
  kca-paper-exit.timer \
  kca-finalize-close.timer \
  kca-paper-entry.timer \
  kca-archive-intraday.timer \
  kca-archive-intraday-regular.timer \
  kca-auction-path.timer \
  kca-research-roster.timer \
  kca-postclose-snapshot.timer \
  kca-broker-panel.timer \
  kca-broker-volume.timer \
  kca-broker-validation.timer \
  kca-broker-classification.timer \
  kca-market-context.timer \
  kca-sector-minute.timer \
  kca-decision-extras.timer \
  kca-tape-sweep.timer \
  kca-price-ingest.timer \
  kca-aftermarket-book.timer \
  kca-premarket-book.timer \
  kca-daily-audit.timer \
  kca-audit-reconcile.timer \
  kca-backup.timer \
  kca-backup-prune.timer \
  kca-core-snapshot.timer \
  kca-offsite-verify.timer \
  kca-retrain.timer \
  kca-kis-token-warmup.timer \
  kca-kiwoom-token-rotate.timer \
  kca-extended-backfill.timer \
  kca-order-exit.timer \
  kca-order-reconcile-exit.timer \
  kca-order-entry.timer \
  kca-order-reconcile-entry.timer

# Keep user timers alive without an active login session (WSL).
loginctl enable-linger "${USER}"
