# h3-video

MiniMax H3（10Eros Max v1.0）で画像から動画（音声付き）を作るための、
RunPod Serverless 用の機械のレシピ。今の Wan 用とは別の機械。

## 中身

土台は `runpod/worker-comfyui:5.11.0-base`。同梱の ComfyUI が
MiniMax H3 対応（0.30.0以降）より古い可能性があるため、組み立て時に
ComfyUI `v0.43.1` へ更新し、H3 用ノード
（`comfy_extras/nodes_minimax_h3.py`）があることを確認する。

モデルは組み立て時に焼き込む（合計約42GB、匿名ダウンロード可・トークン不要を
2026-12-24 に確認済み）。各ファイルは正確なバイト数で確認し、
合わなければ組み立てを失敗させる。

| 置き場所 | ファイル | サイズ (bytes) | SHA-256 |
|---|---|---:|---|
| `diffusion_models/` | `10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors` | 22,893,198,448 | `776194990379ecaf81f8c56925164894f78f3ab27d905c23d85c1164f20ec5bc` |
| `text_encoders/` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15,687,142,551 | `35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6` |
| `vae/` | `minimax_h3_video_vae_int8_convrot.safetensors` | 2,811,065,184 | `52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e` |
| `vae/` | `minimax_h3_audio_vae_fp32.safetensors` | 605,254,808 | `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` |

入手元（リビジョン固定）:

- 本体: `TenStrip/10Eros-Max` @ `e2411fbe43e7a4629e271aba9aad68fe3a5c0137`
- 部品: `Comfy-Org/MiniMax-H3` @ `7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e`

速くする部品（Turbo 8ステップ）は本体に焼き込み済み。追加の Turbo LoRA は重ねない。

## 作り方の目安（作者推奨）

- 8ステップ（8〜12の範囲）、LCM/simple または Euler/simple
- shift 12 / audio_shift 3
- 24fps。フレーム数は `17k+5` に切り上げ（5秒=124、10秒=243、15秒=362）
- 解像度は32の倍数。短辺768・最大768×1344 が学習域の目安
- 指示文は長く具体的に、動きと音を書く（画像の説明ではない）
- 出力は音声付き MP4

## 機械の設定の目安（次段階で作成）

- GPU: まず 48GB 級を標準に（5090 32GBは短辺768・10秒までなら収まる見込みだが未実測）
- コンテナディスク 80GB、ネットワークボリュームなし
- Idle timeout 120秒、FlashBoot 有効、Active 0 / Max 1
- 実行タイムアウトは長め（30分）に
- 起動コマンドは既定のまま。Wan 用の `--use-ck-attention` は
  int8 系チェックポイントでは使えないので持ってこない

## 未確認のこと

- 疎な注意計算（作者は 10% VSA / 13% SLA を推奨）なしで背景のちらつきが
  どれくらい出るか。まずはなしで1本試して実測する
- ComfyUI 更新（v0.43.1）で土台のハンドラと相性問題が出ないか（組み立て時に確認）
- 5090 での時間・金額・メモリ
- 標準ハンドラで音声付き MP4 がどう返るか

## ライセンス

MiniMax H3 Community License ほか、各配布元の条件に従う。
