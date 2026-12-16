export type LocalModelFormat = "gguf" | "mlx" | "onnx";

export type DownloadTransport = "ask" | "torrent" | "real-debrid";

export type PopularCategory = "gguf" | "spotlights" | "mlx-onnx" | "all";

export interface PirateFaceSearchResult {
	/** Repository identifier, e.g. `bartowski/Qwen2.5-Coder-7B-Instruct-GGUF`. */
	repoId: string;
	/** Optional BitTorrent v1/v2 infohash (40 or 64 hex chars). */
	infohash?: string;
	/** Optional full magnet URI with trackers and BEP-19 web seeds. */
	magnet?: string;
	/** Total torrent size in bytes when reported. */
	sizeBytes?: number;
	/** Human-readable size label, e.g. `4.68 GB`. */
	sizeLabel?: string;
	/** Active BitTorrent seeders reported by Pirate Face. */
	seeders?: number;
	/** Active BitTorrent leechers reported by Pirate Face. */
	leechers?: number;
	/** License identifier when reported (e.g. `apache-2.0`, `mit`). */
	license?: string;
	/** File paths included in the torrent manifest when available. */
	files?: string[];
	/** Model weight format when reported (e.g. `gguf`, `safetensors`, `mlx`). */
	format?: string;
	/** Parameter count label when reported (e.g. `56.8B`, `1.2B`). */
	paramLabel?: string;
	/** Task label when reported (e.g. `text-generation`). */
	task?: string;
	/** Download count when reported. */
	downloads?: number;
	/** Discovery source where the entry originated. */
	source?: "spotlight" | "maker" | "search";
}

export interface InstalledLocalModel {
	/** Canonical model ID under the `pirateface` provider (e.g. `bartowski--qwen2.5-coder-7b-instruct-gguf`). */
	id: string;
	/** Human-readable display name. */
	name: string;
	/** Source repository ID or magnet/infohash target. */
	repoId: string;
	/** Detected model weight format on disk. */
	format: LocalModelFormat;
	/** Absolute path to the local model directory. */
	dir: string;
	/** Relative path inside `dir` of the active weight entrypoint (e.g. selected `.gguf` file, or `.` for MLX/ONNX). */
	entrypointFile: string;
	/** All selectable entrypoint files discovered in `dir` (e.g. multiple GGUF quantizations). */
	availableFiles: string[];
	/** Total disk footprint of the active entrypoint (or directory for MLX/ONNX) in bytes. */
	sizeBytes: number;
	/** Context window tokens discovered from metadata or plugin defaults. */
	contextWindow: number;
	/** Max output tokens exposed to OMP. */
	maxTokens: number;
	/** ISO-8601 timestamp when registered/downloaded. */
	downloadedAt: string;
	/** Optional infohash recorded at download time. */
	infohash?: string;
}

export interface LoadedModelProcessState {
	/** Model ID matching `InstalledLocalModel.id`. */
	modelId: string;
	/** Source repository ID. */
	repoId: string;
	/** Runtime format (`gguf`, `mlx`, or `onnx`). */
	format: LocalModelFormat;
	/** OS process ID of the running local server. */
	pid: number;
	/** Bound loopback TCP port. */
	port: number;
	/** OpenAI-compatible `/v1` base URL (`http://127.0.0.1:<port>/v1`). */
	baseUrl: string;
	/** Active entrypoint file used to start the process. */
	entrypointFile: string;
	/** Context window size configured on the running process. */
	contextSize: number;
	/** Absolute path to the server stdout/stderr log file. */
	logPath: string;
	/** Epoch milliseconds when the server became ready. */
	startedAt: number;
}

export interface PirateFacePluginConfig {
	/** Pirate Face base URL (`https://pirateface.co`). */
	apiBase: string;
	/** Root storage directory (`~/.omp/pirateface` by default). */
	dataDir: string;
	/** Directory holding downloaded model repositories (`<dataDir>/models`). */
	modelsDir: string;
	/** Directory holding active server PID/port state and logs (`<dataDir>/run`). */
	runDir: string;
	/** Directory holding managed Python virtual environments (`<dataDir>/venv`). */
	venvDir: string;
	/** Optional explicit `pf` CLI path. */
	pfBin?: string;
	/** Optional explicit `llama-server` binary path. */
	llamaServerBin?: string;
	/** Default GGUF context window size. */
	contextSize: number;
	/** Default GPU layers (`-ngl`) for `llama-server`. */
	gpuLayers: number;
	/** Prefer Hugging Face web seeds before P2P swarm (`PF_HF_FIRST=1`). */
	hfFirst: boolean;
	/** Default download transport (`ask`, `torrent`, or `real-debrid`). */
	downloadVia: DownloadTransport;
	/** Real-Debrid API token for HTTPS torrent downloads. */
	realDebridApiKey?: string;
	/** Require an active VPN network interface before direct BitTorrent downloads. */
	requireVpn: boolean;
	/** Start a detached background seed after successful direct BitTorrent downloads (opt-out per download). */
	autoSeed: boolean;
}
