#!/usr/bin/env bash
#

#     （所用账号须已获 paige-ai/Virchow2 门控批准，2026-10-21 已获批）
#   - 权重只落本机 models/（.gitignore 已排除），永不入 git/发布物（CC-BY-NC-ND）
#
# Tested 2026-10-21: hub 2.x CLI = hf (huggingface-cli removed); the main host was reachable
# through the proxy but the LFS/Xet channel stalled at 0 bytes -> the mirror endpoint worked (28 s).
#
# 用法（仓库根目录，~/.venvs/amf-mel 环境）：
#   source .env && bash scripts/download_virchow2.sh
#
# 只下 timm hf-hub 加载所需文件：config.json + model.safetensors（与 pytorch_model.bin
# 内容等价，二选一省 2.35GB；若你的 timm 加载报缺 .bin，放开下方 EXCLUDE 注释重跑补齐）
set -euo pipefail

# ---- 网络二选一（实测首选 hf-mirror 直连；代理直连 LFS 卡死，留作备选）----
unset https_proxy http_proxy
export HF_ENDPOINT=https://hf-mirror.com
# 备选（代理可用时）：注释上两行，改开：
# export https_proxy=http://127.0.0.1:10801 http_proxy=http://127.0.0.1:10801
#   并在该模式下若 LFS 卡死可试 HF_HUB_DISABLE_XET=1

HF=~/.venvs/amf-mel/bin/hf
REPO=paige-ai/Virchow2
DEST=models/virchow2
EXPECT_SAFETENSORS_SIZE=2525001112   # 2026-10-21 实测 repo 内 model.safetensors 字节数

mkdir -p "$DEST"

"$HF" download "$REPO" \
  config.json \
  model.safetensors \
  --local-dir "$DEST" \
  --token "$HF_TOKEN"
# pytorch_model.bin \

# ---- 尺寸断言：防止截断/半成品 ----
ACTUAL=$(stat -c%s "$DEST/model.safetensors")
if [ "$ACTUAL" -ne "$EXPECT_SAFETENSORS_SIZE" ]; then
  echo "FAIL: model.safetensors size $ACTUAL != expected $EXPECT_SAFETENSORS_SIZE（重跑本脚本断点续传）" >&2
  exit 1
fi

mkdir -p logs
# ---- SHA256 record (hash log may be committed;it；权重本体不入）----
sha256sum "$DEST/model.safetensors" | tee logs/virchow2_sha256.txt
echo "OK: Virchow2 就位（T1 时并入 configs/backbone_registry.json 快照）"
