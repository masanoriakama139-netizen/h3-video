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
# 2026-12-25 組み立て#6〜#9 の失敗を踏まえ、最初から見直した形:
# - #6: 実行用土台に開発用ファイルが無く Python.h / cusparse.h で停止
# - #7: apt で CUDA 開発用パッケージを足すと版が噛み合わず停止
# - #8: 開発用イメージから必要なファイルだけ写すと cuda_runtime.h で停止
# - #9: 開発用土台に替えたら、今度は Python 側の材料（packaging）が
#       無くて停止。土台を替えたことで、前の土台に偶然入っていた
#       Python の材料まで一緒に無くなっていた。
# 教訓: 「土台に最初から入っているはず」で済ませず、部品作りに要る
# 材料を全部このレシピで明示して入れ、作り始める前に全部そろっているか
# 確認してから進む。材料の一覧:
#   [土台] 公式開発用イメージ（nvcc・CUDA 見出しファイル・ライブラリ一式）
#          版は最終イメージの土台と同じ CUDA 12.8.1 / Ubuntu 24.04
#   [apt]  Python 3.12 本体＋開発用ファイル、pip、コンパイラ一式、
#          ninja（道具）、git、OpenMP の実行用ライブラリ
#   [pip]  packaging / setuptools / wheel / ninja（Python 側の材料。
#          --no-build-isolation で作るため、作る側に全部要る）
#   [pip]  torch（最終イメージと全く同じ版を実物から読み取って入れる。
#          版を手で書かない＝ずれようがない）
# 出来た部品だけを最終イメージへコピーするので、開発用一式は残らない。

# 最終イメージの torch / Python / CUDA の版を実物から読み取る段階
FROM runpod/worker-comfyui:5.10.0-base AS torch-info
RUN python -c "import sys, torch; \
        assert sys.version_info[:2] == (3, 12), sys.version; \
        assert torch.version.cuda.startswith('12.8'), torch.version.cuda; \
        open('/tmp/torch-version.txt', 'w').write(torch.__version__)" && \
    cat /tmp/torch-version.txt

FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04 AS sage-builder

# [apt] Python 3.12（開発用ファイル込み）とコンパイラ・git 等。
# Ubuntu 標準のものだけ。CUDA のパッケージは apt で触らない
# （開発用イメージに最初から入っている。#7 の失敗の再発防止）。
# setuptools 等の Python 側の材料は apt ではなく次の pip で入れる
# （apt 版と pip 版が混ざると pip が入れ替えに失敗することがあるため）。
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3.12 python3.12-dev python3-pip \
        build-essential ninja-build git libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# [pip] Python 側の材料を全部入れる（#9 の packaging 不足の再発防止）。
# --no-build-isolation で作る以上、作る側の環境に全部そろえる必要がある。
# 配布先は通常の PyPI（torch 用の配布先にはこれらが無いので分ける）。
# --ignore-installed: apt 版の setuptools 等が偶然入っていても、
# pip がそれを取り除こうとして失敗しないよう、無視して上書きする。
RUN python3.12 -m pip install --break-system-packages --no-cache-dir \
        --ignore-installed \
        "packaging>=24" "setuptools>=75" "wheel>=0.44" "ninja>=1.11"

# [pip] 最終イメージと全く同じ版の torch を入れる（CUDA 12.8 用の配布先から）。
COPY --from=torch-info /tmp/torch-version.txt /tmp/torch-version.txt
RUN python3.12 -m pip install --break-system-packages --no-cache-dir \
        "torch==$(cat /tmp/torch-version.txt)" \
        --index-url https://download.pytorch.org/whl/cu128

# 作り始める前に、材料が全部そろっているか一つずつ確認する。
# 足りなければ、長い作業に入る前にここで止まる（原因がすぐ分かる）。
RUN test -f /usr/include/python3.12/Python.h && \
    test -f /usr/local/cuda/include/cuda_runtime.h && \
    test -f /usr/local/cuda/include/cusparse.h && \
    test -x /usr/local/cuda/bin/nvcc && \
    command -v gcc && command -v g++ && command -v git && command -v ninja && \
    gcc --version | head -1 && \
    /usr/local/cuda/bin/nvcc --version | tail -1 && \
    python3.12 -c "import sys; \
        assert sys.version_info[:2] == (3, 12), sys.version; \
        import packaging, setuptools, wheel, ninja, torch; \
        print('python', sys.version.split()[0]); \
        print('packaging', packaging.__version__); \
        print('setuptools', setuptools.__version__); \
        print('wheel', wheel.__version__); \
        print('ninja', ninja.__version__); \
        print('torch', torch.__version__, 'cuda', torch.version.cuda); \
        assert torch.version.cuda.startswith('12.8')" && \
    df -h / && \
    echo "SageAttention build prerequisites OK"

# SageAttention 2.2.0 をソースから作る。
# 5090（sm120）だけでなく旧48GB機械（sm86/sm89）でも動くよう3種分を作る。
# 並行数は控えめにする: 組み立て機はメモリが限られ、部品の並行作成と
# ファイル単位の並行作成を両方強くすると、メモリ不足で止まる恐れがある。
# 部品は1つずつ、ファイルは2並行まで（時間はかかるが確実に通す）。
ENV CUDA_HOME=/usr/local/cuda
RUN git clone --depth 1 --branch v2.2.0 https://github.com/thu-ml/SageAttention.git /tmp/SageAttention && \
    cd /tmp/SageAttention && \
    TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0" \
    CUDA_HOME=/usr/local/cuda \
    EXT_PARALLEL=1 \
    MAX_JOBS=2 \
    python3.12 -m pip wheel . --no-build-isolation --no-deps -w /wheels && \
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
