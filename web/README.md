# BFFM-XGB Web Assessment

20-item Big Five personality assessment scored with the Imago study export or a historical BFFM-XGB model. React frontend, Hono API server, deployed as a HuggingFace Docker Space.

## Local Development

Requires Node 22.12+ and an ONNX bundle. The client reads the [Mini-IPIP mapping](../artifacts/mini_ipip_mapping.json). For the [Imago study](../docs/imago.md), run the commands below from `web/` after acceptance. To use the historical model, point MODEL_DIR to a populated `../output/reference/` instead.

```bash
# Install dependencies
npm ci

# Start dev server (Vite on :5173, Hono API on :7860)
MODEL_DIR="$PWD/../reports/accepted" npm run dev
```

The server can also load the [standalone Imago release](../docs/imago-release.md) with `MODEL_DIR="$PWD/../output/imago" npm run dev` from `web/`. It reads the interval adjustments for the selected form from the release configuration. With Imago, the prediction endpoint accepts exactly the 20 Mini-IPIP items or all 50 items. Send original integer responses from 1 to 5. The server handles reverse scoring.

Vite proxies `/api/*` requests to the Hono server. Hot-reload works for both client and server code.

Or from the repo root:

```bash
make web-setup   # npm ci
MODEL_DIR="$PWD/reports/accepted" make web-dev
```

## Model Resolution

The server resolves the ONNX model in order:

1. **`MODEL_DIR`** env var — local directory containing `config.json` + `model.onnx`
2. **`HF_REPO_ID`** env var — downloads from the HF model repo at startup (cached in `/tmp`). Uses `HF_VARIANT` to pick the subdirectory (default: `reference`). **Fails closed:** the download requires `HF_REVISION` (an immutable commit sha — never the mutable `main` branch) plus `HF_SHA256_CONFIG` and `HF_SHA256_MODEL` (the sha256 of the published `config.json` / `model.onnx`); the server throws at startup if any is missing and re-verifies the cached files on every load.
3. **Fallback** — `output/reference` relative to the package root

For local dev the fallback resolves to `output/reference/` automatically. In production, `HF_REPO_ID` **plus the three integrity pins** are set so the Docker image stays small and downloads (and verifies) the model at startup.

## Production Build

```bash
npm run build    # Vite client → dist/client, tsc server → dist/server
npm run start    # node dist/server/index.js on :7860
```

## Docker

```bash
docker build -t bffm-web .
# HF_REPO_ID requires the three integrity pins (fails closed without them):
docker run -p 7860:7860 \
  -e HF_REPO_ID=your-org/bffm-xgb \
  -e HF_REVISION=<commit-sha> \
  -e HF_SHA256_CONFIG=<sha256-of-config.json> \
  -e HF_SHA256_MODEL=<sha256-of-model.onnx> \
  bffm-web
# …or mount a local model and skip the pins:
#   docker run -p 7860:7860 -e MODEL_DIR=/model -v $PWD/output/reference:/model bffm-web
```

## Deploy to HuggingFace Space

Set `HF_TOKEN`, `HF_REPO_ID`, `HF_SPACE_ID`, **and the three model pins**
(`HF_REVISION`, `HF_SHA256_CONFIG`, `HF_SHA256_MODEL`) in the repo root `.env`
(see `.env.example`), then:

```bash
make deploy-web
```

`deploy-web` fails fast if the pins are missing and propagates them to the Space
as secrets, so the deployed container can verify the model it downloads.

This builds the app then uploads `Dockerfile`, `package.json`, `package-lock.json`, and `dist/` to the Space (stale files from previous deploys are removed automatically). Dependencies are installed inside the Docker build via `npm ci --omit=dev`. `HF_REPO_ID` is set as a Space secret so the container can download the model at startup — it is not bundled in the image. HF builds the Docker image and exposes it at `https://{user}-{space-name}.hf.space`.

## Architecture

```
Browser → HF proxy → Hono (:7860)
  GET /*            → static files (Vite-built React app)
  POST /api/predict → reverse-score → ONNX inference → percentiles
```

The server reverse-scores the 24 reverse-keyed items (`6 - value`) before inference, matching the preprocessing applied during model training. This preprocessing happens in the web server; the standalone Python and TypeScript inference packages do not apply it automatically.
