# MiniMax H3 (10Eros Max v1.0) 用 RunPod Serverless 機械のレシピ
# 今の Wan 用機械とは別物。モデルは組み立て時に焼き込む。
#
# 2026-12-25 高速化:
# - SageAttention 2.2.0 を土台（torch 2.11.0+cu128 / Python 3.12）に合わせて
#   組み立て時にソースから作る（Linux 用の公式配布物がないため）。
#   5090（sm120）だけでなく旧48GB機械（sm86/sm89）でも動くよう3種分を作る。
# - KJNodes（Patch Sage Attention KJ）と ComfyUI-H3-Multishot
#   （H3FreeTextEncoder＝指示を読む部品をメモリから追い出す）を入れる。
# - 疎注意（BlockSparseAttention、SLA 13%）は ComfyUI 標準部品なので追加不要。

# ---- SageAttention を作る段階（最終イメージには残らない） ----
# 2026-12-25 組み立て#6・#7 の失敗修正:
# 土台は実行用（runtime）イメージで、部品作りに必要な開発用ファイルが無い
# （#6: Python.h と cusparse.h が無くて停止）。
# apt で CUDA の開発用パッケージを足す方法は、版の組み合わせが合わず失敗した
# （#7: cuda-nvcc-12-8 が cuda-nvvm-12-8 (= 12.8.93-1) を入れられない）。
# そのため apt の CUDA パッケージは使わず、同じ CUDA 12.8.1 / Ubuntu 24.04 の
# 公式開発用イメージから、部品作りに必要なものだけをこの段階へ持ってくる。
# 土台（worker-comfyui 5.10.0-base）は nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
# 系なので、開発用も同じ版・同じOSに合わせる（出来た部品の互換性を保つ）。
# 最終イメージにはこの段階のものは残らない（出来た部品だけコピーする）。
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04 AS cuda-devel

FROM runpod/worker-comfyui:5.10.0-base AS sage-builder

# 開発用イメージから、作るのに必要なものだけを写す。
# - bin: nvcc 等の道具一式
# - include: cusparse.h / cublas 等の見出しファイル一式（thrust / cub 含む）
# - nvvm: nvcc が内部で使うもの
# - lib64/stubs と libcudart: 部品を繋ぐときに必要なもの
# - cudnn の見出しファイル（あれば）
# 大きい計算ライブラリ本体は実行用土台に既にあるので写さない（容量節約）。
RUN --mount=type=bind,from=cuda-devel,source=/usr/local/cuda-12.8,target=/tmp/cuda-devel \
    --mount=type=bind,from=cuda-devel,source=/usr/include,target=/tmp/devel-include \
    set -e && \
    mkdir -p /usr/local/cuda-12.8/lib64/stubs && \
    cp -a /tmp/cuda-devel/bin /tmp/cuda-devel/include /tmp/cuda-devel/nvvm \
        /usr/local/cuda-12.8/ && \
    cp -a /tmp/cuda-devel/lib64/stubs/. /usr/local/cuda-12.8/lib64/stubs/ && \
    cp -a /tmp/cuda-devel/lib64/libcudart.so* /usr/local/cuda-12.8/lib64/ && \
    for f in /tmp/devel-include/cudnn*.h; do \
        if [ -e "$f" ]; then cp -a "$f" /usr/local/cuda-12.8/include/; fi; \
    done && \
    if [ -d /tmp/devel-include/x86_64-linux-gnu/cudnn_v9 ]; then \
        mkdir -p /usr/include/x86_64-linux-gnu && \
        cp -a /tmp/devel-include/x86_64-linux-gnu/cudnn_v9 \
            /usr/include/x86_64-linux-gnu/; \
    fi && \
    echo "cuda devel files copied"

ENV CUDA_HOME=/usr/local/cuda-12.8

# Python.h と C++ コンパイラは Ubuntu 標準のものだけ apt で入れる
# （CUDA のパッケージは apt で触らない。土台の Python 3.12 に合わせる）。
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3.12-dev build-essential && \
    rm -rf /var/lib/apt/lists/*

# 足りないファイルがあれば、長い部品作りの前にここで止める（原因を早く出す）。
# Python の置き場（venv）側の見出し置き場に Python.h が無い場合は、
# 同じ版（3.12）の開発用ファイルをそこへ写しておく。作る段階だけの処置。
RUN test -f /usr/include/python3.12/Python.h && \
    PYINC="$(python -c "import sysconfig; print(sysconfig.get_paths()['include'])")" && \
    echo "python include: $PYINC" && \
    mkdir -p "$PYINC" && \
    if [ ! -f "$PYINC/Python.h" ]; then cp -r /usr/include/python3.12/. "$PYINC"/; fi && \
    test -f "$PYINC/Python.h" && \
    test -f /usr/local/cuda-12.8/include/cusparse.h && \
    test -f /usr/local/cuda-12.8/include/cublas.h && \
    test -e /usr/local/cuda-12.8/lib64/libcudart.so && \
    test -e /usr/local/cuda-12.8/lib64/stubs/libcuda.so && \
    ls /usr/local/cuda-12.8/include/cudnn*.h 2>/dev/null || echo "cudnn headers: none copied" && \
    /usr/local/cuda-12.8/bin/nvcc --version && \
    echo "build headers OK"

RUN python -c "import torch, sys; print(sys.version); print(torch.__version__, torch.version.cuda)" && \
    git clone --depth 1 --branch v2.2.0 https://github.com/thu-ml/SageAttention.git /tmp/SageAttention && \
    cd /tmp/SageAttention && \
    TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0" \
    CUDA_HOME=/usr/local/cuda-12.8 \
    MAX_JOBS=4 \
    pip wheel . --no-build-isolation --no-deps -w /wheels && \
    ls -lh /wheels

# ---- 本体 ----
FROM runpod/worker-comfyui:5.10.0-base

# 2026-12-24 に Docker Hub API で確認：実在する最新タグは 5.10.0-base
# （5.11.0 は GitHub リリースのみで Docker Hub に 5.11.0-base は無い）。
# 5.10.0-base 同梱の ComfyUI は 0.34.0 で、MiniMax H3 対応条件（0.30.0以降）を満たす。
# それでも疎注意（0.35.0以降）等を使うため H3 対応版へ更新し、
# H3 用ノードと疎注意ノードがあることを組み立て時に確認する。
# 更新に失敗したら組み立て自体を失敗させる（壊れた機械を作らない）。
ARG COMFYUI_VERSION=v0.43.1
RUN cd /comfyui && \
    git fetch --tags --depth 1 origin "refs/tags/${COMFYUI_VERSION}:refs/tags/${COMFYUI_VERSION}" && \
    git checkout "${COMFYUI_VERSION}" && \
    pip install --no-cache-dir -r requirements.txt && \
    test -f comfy_extras/nodes_minimax_h3.py && \
    test -f comfy_extras/nodes_sparse_attention.py && \
    rm -rf .git && \
    find /comfyui -type d -name __pycache__ -prune -exec rm -rf {} + && \
    rm -rf /root/.cache /var/lib/apt/lists/* /tmp/* && \
    echo "ComfyUI ${COMFYUI_VERSION} / MiniMax H3 nodes / sparse attention OK"

# SageAttention（上の段階で作ったもの）を入れて、読み込めることを確認する。
COPY --from=sage-builder /wheels/*.whl /tmp/
RUN pip install --no-cache-dir --no-deps /tmp/*.whl && \
    rm -f /tmp/*.whl && \
    python -c "import sageattention; print('sageattention', sageattention.__version__)"

# 追加の部品2つ。版は固定する（新しい版が古い ComfyUI で壊れるのを避ける）。
# - KJNodes 6edfa76（2026-08-05、H3 用 SageAttention 部品の実績がある版）
# - ComfyUI-H3-Multishot d7d1977（2026-08-27、H3FreeTextEncoder を含む版）
# 部品の名前が実在することを組み立て時に確認し、無ければ失敗させる。
RUN cd /comfyui/custom_nodes && \
    git clone https://github.com/kijai/ComfyUI-KJNodes.git && \
    cd ComfyUI-KJNodes && git checkout 6edfa76 && \
    pip install --no-cache-dir -r requirements.txt && \
    grep -rq "class PathchSageAttentionKJ" . && \
    rm -rf .git && \
    cd /comfyui/custom_nodes && \
    git clone https://github.com/jlucasmcrell/ComfyUI-H3-Multishot.git && \
    cd ComfyUI-H3-Multishot && git checkout d7d197709fc93c1afb125e3db1dfd4ac0ae28c60 && \
    if [ -f requirements.txt ]; then pip install --no-cache-dir -r requirements.txt; fi && \
    grep -rq "class H3FreeTextEncoder" . && \
    rm -rf .git && \
    find /comfyui/custom_nodes -type d -name __pycache__ -prune -exec rm -rf {} + && \
    rm -rf /root/.cache && \
    echo "KJNodes / H3-Multishot OK"

# モデル一式（合計約42GB）。ダウンロード先はリビジョン固定。
# 匿名ダウンロードできることを 2026-12-24 に HEAD で確認済み（トークン不要）。
RUN mkdir -p /comfyui/models/diffusion_models /comfyui/models/text_encoders /comfyui/models/vae && \
    cd /comfyui/models && \
    ( wget -q -O diffusion_models/10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors \
        https://huggingface.co/TenStrip/10Eros-Max/resolve/e2411fbe43e7a4629e271aba9aad68fe3a5c0137/10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors & \
      wget -q -O text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
        https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors & \
      wget -q -O vae/minimax_h3_video_vae_int8_convrot.safetensors \
        https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/vae/minimax_h3_video_vae_int8_convrot.safetensors & \
      wget -q -O vae/minimax_h3_audio_vae_fp32.safetensors \
        https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/vae/minimax_h3_audio_vae_fp32.safetensors & \
      wait ) && \
    check() { actual=$(stat -c%s "$1"); if [ "$actual" != "$2" ]; then echo "SIZE MISMATCH: $1 expected $2 got $actual"; exit 1; fi; echo "OK $1 $actual"; } && \
    check diffusion_models/10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors 22893198448 && \
    check text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors 15687142551 && \
    check vae/minimax_h3_video_vae_int8_convrot.safetensors 2811065184 && \
    check vae/minimax_h3_audio_vae_fp32.safetensors 605254808 && \
    ls -lh diffusion_models text_encoders vae
