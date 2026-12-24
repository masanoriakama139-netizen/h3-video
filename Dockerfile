# MiniMax H3 (10Eros Max v1.0) 用 RunPod Serverless 機械のレシピ
# 今の Wan 用機械とは別物。モデルは組み立て時に焼き込む。
FROM runpod/worker-comfyui:5.10.0-base

# 2026-12-24 に Docker Hub API で確認：実在する最新タグは 5.10.0-base
# （5.11.0 は GitHub リリースのみで Docker Hub に 5.11.0-base は無い）。
# 5.10.0-base 同梱の ComfyUI は 0.34.0 で、MiniMax H3 対応条件（0.30.0以降）を満たす。
# それでも疎注意（0.35.0以降）等を使うため H3 対応版へ更新し、
# H3 用ノードがあることを組み立て時に確認する。
# 更新に失敗したら組み立て自体を失敗させる（壊れた機械を作らない）。
ARG COMFYUI_VERSION=v0.43.1
RUN cd /comfyui && \
    git fetch --tags --depth 1 origin "refs/tags/${COMFYUI_VERSION}:refs/tags/${COMFYUI_VERSION}" && \
    git checkout "${COMFYUI_VERSION}" && \
    pip install --no-cache-dir -r requirements.txt && \
    test -f comfy_extras/nodes_minimax_h3.py && \
    rm -rf .git && \
    find /comfyui -type d -name __pycache__ -prune -exec rm -rf {} + && \
    rm -rf /root/.cache /var/lib/apt/lists/* /tmp/* && \
    echo "ComfyUI ${COMFYUI_VERSION} / MiniMax H3 nodes OK"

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
