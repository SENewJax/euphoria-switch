#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
docker build -t euphoria-switch-devkit "$ROOT/switch"

docker_args=(
  --rm
  --user "$(id -u):$(id -g)"
  -e CARGO_HOME=/work/target/cargo-home
  -e "EUPHORIA_BUNDLE_GAME=${EUPHORIA_BUNDLE_GAME:-auto}"
  -e "YU_SWITCH_GPU_TEXT=${YU_SWITCH_GPU_TEXT:-0}"
  -v "$ROOT:/work"
  -w /work
)

KEYSET=${SWITCH_KEYSET:-"$HOME/.switch/prod.keys"}
if [[ ! -r "$KEYSET" ]]; then
  printf '缺少 NSP 打包密钥。请设置 SWITCH_KEYSET 为自己主机导出的 prod.keys。\n' >&2
  exit 2
fi
docker_args+=(
  -e SWITCH_KEYSET=/run/euphoria-switch/prod.keys
  -v "$KEYSET:/run/euphoria-switch/prod.keys:ro"
)

docker run "${docker_args[@]}" euphoria-switch-devkit ./switch/build.sh "$@"
