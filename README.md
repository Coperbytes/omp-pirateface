<p align="center">
  <img src="./assets/intro.gif" alt="omp-pirateface intro" width="100%" />
</p>

# `omp-pirateface`

OMP plugin for searching, downloading open-weight AI models over BitTorrent + BEP-19 Hugging Face web seeds (or Real-Debrid HTTPS) from [pirateface.co](https://pirateface.co), and loading them locally for both **full coding-agent chat** and **auxiliary roles** (`smol`, `tiny`, `memory`, `judge`).

## Disclaimer & License

> **Important:** `omp-pirateface` is a general-purpose software tool for interfacing with third-party model indexes (`pirateface.co`), BitTorrent clients (`pf`), Real-Debrid, and local inference engines.
>
> - **No Hosting or Distribution:** The author does **not** host, store, mirror, distribute, endorse, or control any model weights, torrents, magnet links, or third-party services.
> - **Sole User Responsibility:** You are solely responsible for verifying the legality, licensing terms, and permissions of any model or file you download, seed, or use, as well as complying with all applicable local laws, copyright regulations, and the terms of service of your ISP, VPN, or Real-Debrid.
> - **No Warranty / No Liability:** This software is provided **"AS IS"** under the [MIT License](./LICENSE), without warranty of any kind, express or implied. In no event shall the author or copyright holders be liable for any claim, damages, or other liability arising from, out of, or in connection with the software or its use.

## Features

- **Pirate Face BitTorrent Search & Download:** Queries `pirateface.co` (`search`) and downloads SHA-256-verified repositories, magnet links, or infohashes via `pirateface` (`pf`), auto-provisioning `pirateface` into a private Python virtual environment (`~/.omp/pirateface/venv/`) when `pf` is not already on `PATH`.
- **Dual Runtime Loader:**
  - **GGUF models (`.gguf`):** Managed `llama-server` (`llama.cpp`) loopback server with native `--jinja` tool-calling templates, GPU offloading (`-ngl`), multi-quantization switching, and automatic on-demand startup.
  - **ONNX & MLX models (`.onnx`, `config.json` + `.safetensors`):** Runs directly inside OMP's built-in daemon-managed ONNX (`transformers.js` / `onnxruntime-node`) and MLX (`mlx-lm` on Apple Silicon) workers.
- **Auto-seed after download (opt-out):** successful direct BitTorrent downloads start a detached background `pf seed` process, so your copy keeps contributing to the swarm after the command returns. Opt out per download with `--no-seed` (CLI) or `/pf download --no-seed` (TUI), or disable globally with the `autoSeed` setting. Real-Debrid pulls are never auto-seeded.
- **Dynamic Provider (`pirateface/<model-id>`):** Downloaded models immediately appear in `/model`, `--model pirateface/<id>`, and `modelRoles` (`default`, `smol`, `tiny`, `memory`, `judge`).
- **TUI (`/pf` / `/pirateface`) and CLI (`omp local` / `omp-local`):** Identical actions inside interactive sessions and from the terminal.

## Setup

Install the plugin directly from GitHub into OMP:

```bash
omp plugin install github:Coperbytes/omp-pirateface
```

Or link a local clone:

```bash
omp plugin link .
```

For GGUF models, ensure `llama-server` (`llama.cpp`) is on `PATH` (or set `OMP_LLAMA_SERVER_BIN` / plugin setting `llamaServerBin`).

## Usage

### Terminal CLI (`omp local`)

```bash
# List popular & well-seeded models from pirateface.co (gguf, spotlights, mlx-onnx, all)
omp local popular gguf --min-seeders 5

# Search pirateface.co torrents (with optional minimum-seeder filter)
omp local search "qwen2.5-coder gguf" --min-seeders 3

# Download a repository (or specific quantization file) and load it
omp local download bartowski/Qwen2.5-Coder-7B-Instruct-GGUF --file Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf --load

# Auto-seeding is on by default; skip the background seed for one download
omp local download LiquidAI/LFM2-1.2B-ONNX --no-seed

# Download a tiny ONNX or MLX model and assign it to an auxiliary role
omp local download LiquidAI/LFM2-1.2B-ONNX
omp local role memory liquidai--lfm2-1.2b-onnx
omp local role tiny liquidai--lfm2-1.2b-onnx

# List downloaded models and running server states
omp local list
omp local status

# Load, unload, seed, or remove models
omp local load bartowski--qwen2.5-coder-7b-instruct-gguf --ctx 32768
omp local unload --all
omp local seed bartowski--qwen2.5-coder-7b-instruct-gguf
omp local remove bartowski--qwen2.5-coder-7b-instruct-gguf
```

### TUI Slash Commands (`/pf`, alias `/pirateface`)

Inside an interactive `omp` session:

- `/pf` or `/pf browse` — Open the interactive **Popular Models TUI browser** (tabs for `Popular GGUF`, `Spotlights`, `MLX & ONNX`, and `Installed`, plus live `/` search)
- `/pf popular [gguf|spotlights|mlx-onnx|all]` — Open the Popular Models TUI browser on a specific category
- `/pf search <query>` — Interactive picker to search, download, and load models from `pirateface.co`
- `/pf download <org/model> [--file <name>] [--load] [--no-seed]` — Download in the background with live progress in the status bar (auto-seeds afterwards unless `--no-seed`)
- `/pf cancel [model|--all]` — Cancel active background download(s) and clean up partial files
- `/pf list` / `/pf status` — Show installed models and running local runtimes
- `/pf load [model-id] [--use]` — Start local server (and optionally switch active chat model)
- `/pf role <default|smol|tiny|memory|judge> [model-id]` — Assign a downloaded model to chat or an auxiliary role
- `/pf file <model-id> [filename]` — Switch active `.gguf` quantization file
- `/pf unload [model-id|--all]` — Stop running model server(s)
- `/pf seed <model-id>` — Seed a downloaded model back to the Pirate Face swarm
- `/pf remove <model-id>` — Unload and delete a downloaded model from disk

## Plugin Settings

Configure via `omp plugin config` or environment variables:

| Setting | Env Fallback | Default | Description |
| --- | --- | --- | --- |
| `apiBase` | `PF_API` | `https://pirateface.co` | Pirate Face index base URL |
| `dataDir` | `OMP_PIRATEFACE_DIR` | `~/.omp/pirateface` | Storage root for `models/`, `run/`, and `venv/` |
| `pfBin` | `OMP_PF_BIN` | *(auto venv)* | Path to `pirateface` (`pf`) CLI binary |
| `llamaServerBin` | `OMP_LLAMA_SERVER_BIN` | `llama-server` on `PATH` | Path to `llama-server` (`llama.cpp`) binary |
| `contextSize` | `OMP_PIRATEFACE_CTX` | `32768` | Default context window (`-c`) for GGUF models |
| `gpuLayers` | `OMP_PIRATEFACE_NGL` | `-1` | GPU layers (`-ngl`) for `llama-server` (`-1` = all) |
| `hfFirst` | `PF_HF_FIRST` | `false` | Prefer Hugging Face web seeds before BitTorrent peers |
| `downloadVia` | `OMP_PIRATEFACE_DOWNLOAD_VIA` | `ask` | Default download transport (`ask`, `torrent`, or `real-debrid`) |
| `realDebridApiKey` | `REAL_DEBRID_API_KEY` | *(unset)* | Real-Debrid API token for HTTPS torrent downloads without P2P |
| `requireVpn` | `OMP_PIRATEFACE_REQUIRE_VPN` | `false` | Require an active VPN interface before direct BitTorrent downloads |
| `autoSeed` | `OMP_PIRATEFACE_AUTO_SEED` | `true` | Start a detached background seed after direct BitTorrent downloads (Real-Debrid pulls are never auto-seeded) |
