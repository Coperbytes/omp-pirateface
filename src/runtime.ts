import * as fs from "node:fs/promises";
import * as net from "node:net";
import * as path from "node:path";
import { $which, isEnoent, isPidAlive, logger, withFileLock } from "@oh-my-pi/pi-utils";
import type { InstalledLocalModel, LoadedModelProcessState, PirateFacePluginConfig } from "./types";

const READY_TIMEOUT_MS = 90_000;
const READY_POLL_INTERVAL_MS = 250;
const HEALTH_PROBE_TIMEOUT_MS = 1_500;
const STOP_TIMEOUT_MS = 4_000;

export interface TinyWorkerBridge {
	loadDirectory(params: {
		modelKey: string;
		dir: string;
		backend: "onnx" | "mlx";
		signal?: AbortSignal;
		onProgress?: (line: string) => void;
	}): Promise<void>;
	chatDirectory(params: {
		modelKey: string;
		dir: string;
		backend: "onnx" | "mlx";
		messages: Array<{ role: "system" | "user"; content: string }>;
		maxTokens?: number;
		signal?: AbortSignal;
	}): Promise<string | null>;
}

export interface LoadModelOptions {
	port?: number;
	contextSize?: number;
	gpuLayers?: number;
	signal?: AbortSignal;
	onProgress?: (line: string) => void;
}

export interface LocalModelRuntimeDeps {
	fetchImpl?: typeof fetch;
	tinyBridge?: TinyWorkerBridge;
	resolveLlamaServerBin?: () => string | undefined;
	spawnServerProcess?: (params: {
		cmd: string[];
		logPath: string;
		env?: Record<string, string | undefined>;
	}) => Promise<{ pid: number }>;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function sanitizeFileStem(id: string): string {
	return id.replace(/[^A-Za-z0-9._-]+/g, "_");
}

async function allocateLoopbackPort(): Promise<number> {
	const { promise, resolve, reject } = Promise.withResolvers<number>();
	const server = net.createServer();
	server.unref();
	server.once("error", reject);
	server.listen(0, "127.0.0.1", () => {
		const address = server.address();
		if (!address || typeof address === "string") {
			server.close(() => reject(new Error("Failed to allocate ephemeral loopback port")));
			return;
		}
		const assignedPort = address.port;
		server.close(err => (err ? reject(err) : resolve(assignedPort)));
	});
	return promise;
}

async function readTailLines(filePath: string, maxLines = 20): Promise<string> {
	try {
		const text = await Bun.file(filePath).text();
		const lines = text
			.split(/\r?\n/)
			.map(line => line.trim())
			.filter(Boolean);
		return lines.slice(-maxLines).join("\n");
	} catch {
		return "";
	}
}

async function defaultSpawnServerProcess(params: {
	cmd: string[];
	logPath: string;
	env?: Record<string, string | undefined>;
}): Promise<{ pid: number }> {
	await fs.mkdir(path.dirname(params.logPath), { recursive: true });
	const logFile = Bun.file(params.logPath);
	const child = Bun.spawn(params.cmd, {
		stdin: "ignore",
		stdout: logFile,
		stderr: logFile,
		env: { ...Bun.env, ...params.env },
	});
	child.unref();
	return { pid: child.pid };
}

/**
 * Manages local model inference runtimes across CLI and TUI sessions:
 * - GGUF models -> detached `llama-server` (`llama.cpp`) OpenAI-compatible process
 * - ONNX / MLX models -> OMP's built-in daemon-managed ONNX / MLX worker (`TinyWorkerBridge`)
 */
export class LocalModelRuntime {
	#config: PirateFacePluginConfig;
	#deps: LocalModelRuntimeDeps;

	constructor(config: PirateFacePluginConfig, deps: LocalModelRuntimeDeps = {}) {
		this.#config = config;
		this.#deps = deps;
	}

	setTinyBridge(bridge: TinyWorkerBridge | undefined): void {
		this.#deps.tinyBridge = bridge;
	}

	get tinyBridge(): TinyWorkerBridge | undefined {
		return this.#deps.tinyBridge;
	}

	#stateFilePath(modelId: string): string {
		return path.join(this.#config.runDir, `${sanitizeFileStem(modelId)}.json`);
	}

	#logFilePath(modelId: string): string {
		return path.join(this.#config.runDir, `${sanitizeFileStem(modelId)}.log`);
	}

	resolveLlamaServerBinary(): string {
		const custom = this.#deps.resolveLlamaServerBin
			? this.#deps.resolveLlamaServerBin()
			: this.#config.llamaServerBin;
		if (custom) return custom;
		const found = $which("llama-server");
		if (found) return found;
		throw new Error(
			"`llama-server` (llama.cpp) was not found on PATH. Install llama.cpp or set `OMP_LLAMA_SERVER_BIN` / plugin setting `llamaServerBin`.",
		);
	}

	async #probeHttpReady(port: number): Promise<boolean> {
		const fetchFn = this.#deps.fetchImpl ?? fetch;
		for (const route of ["/health", "/v1/models"]) {
			try {
				const res = await fetchFn(`http://127.0.0.1:${port}${route}`, {
					signal: AbortSignal.timeout(HEALTH_PROBE_TIMEOUT_MS),
				});
				if (res.ok) return true;
			} catch {
				// Keep polling while server boots.
			}
		}
		return false;
	}

	async #readStateFile(filePath: string): Promise<LoadedModelProcessState | null> {
		try {
			const parsed: unknown = await Bun.file(filePath).json();
			if (!isRecord(parsed) || typeof parsed.modelId !== "string" || typeof parsed.pid !== "number") {
				return null;
			}
			return parsed as unknown as LoadedModelProcessState;
		} catch (err) {
			if (isEnoent(err)) return null;
			return null;
		}
	}

	/**
	 * Return the active running state for `modelId` if still alive and healthy; cleans up stale state files automatically.
	 */
	async getLoadedState(modelId: string): Promise<LoadedModelProcessState | null> {
		const statePath = this.#stateFilePath(modelId);
		const state = await this.#readStateFile(statePath);
		if (!state) return null;

		// Built-in OMP ONNX/MLX worker units are supervised by the omp daemon (`port === 0`).
		if (state.format === "onnx" || state.format === "mlx") {
			if (isPidAlive(state.pid) || state.pid === 0) {
				return state;
			}
			await fs.rm(statePath, { force: true });
			return null;
		}

		if (!isPidAlive(state.pid)) {
			await fs.rm(statePath, { force: true });
			return null;
		}

		if (await this.#probeHttpReady(state.port)) {
			return state;
		}
		return null;
	}

	/**
	 * List all currently loaded local models with live processes.
	 */
	async listLoaded(): Promise<LoadedModelProcessState[]> {
		let entries: string[];
		try {
			entries = await fs.readdir(this.#config.runDir);
		} catch (err) {
			if (isEnoent(err)) return [];
			throw err;
		}

		const active: LoadedModelProcessState[] = [];
		for (const entry of entries) {
			if (!entry.endsWith(".json")) continue;
			const raw = await this.#readStateFile(path.join(this.#config.runDir, entry));
			if (!raw) continue;
			const verified = await this.getLoadedState(raw.modelId);
			if (verified) active.push(verified);
		}
		active.sort((a, b) => a.modelId.localeCompare(b.modelId));
		return active;
	}

	/**
	 * Load a downloaded model into memory (or reuse an already-loaded healthy instance).
	 */
	async load(model: InstalledLocalModel, options: LoadModelOptions = {}): Promise<LoadedModelProcessState> {
		await fs.mkdir(this.#config.runDir, { recursive: true });
		const statePath = this.#stateFilePath(model.id);

		return withFileLock(
			`${statePath}.lock`,
			async () => {
				const existing = await this.getLoadedState(model.id);
				if (existing && existing.entrypointFile === model.entrypointFile) {
					return existing;
				}
				if (existing) {
					await this.#stopProcessState(existing, statePath);
				}

				if (model.format === "onnx" || model.format === "mlx") {
					if (!this.#deps.tinyBridge) {
						throw new Error(
							`Loading ${model.format.toUpperCase()} model "${model.id}" requires OMP's built-in tiny/local inference runtime (run via \`omp local\` or inside an \`omp\` session).`,
						);
					}
					options.onProgress?.(
						`Loading ${model.format.toUpperCase()} model "${model.id}" in OMP's built-in ${model.format.toUpperCase()} worker...`,
					);
					await this.#deps.tinyBridge.loadDirectory({
						modelKey: model.id,
						dir: model.dir,
						backend: model.format,
						signal: options.signal,
						onProgress: options.onProgress,
					});
					const workerState: LoadedModelProcessState = {
						modelId: model.id,
						repoId: model.repoId,
						format: model.format,
						pid: 0,
						port: 0,
						baseUrl: `omp-tiny://${model.format}/${model.id}`,
						entrypointFile: model.entrypointFile,
						contextSize: model.contextWindow,
						logPath: this.#logFilePath(model.id),
						startedAt: Date.now(),
					};
					await Bun.write(statePath, `${JSON.stringify(workerState, null, 2)}\n`);
					return workerState;
				}

				// GGUF -> managed llama-server subprocess
				const llamaBin = this.resolveLlamaServerBinary();
				const ggufPath = path.resolve(model.dir, model.entrypointFile);
				if (!(await Bun.file(ggufPath).exists())) {
					throw new Error(`GGUF weight file not found on disk: ${ggufPath}`);
				}

				const port = options.port ?? (await allocateLoopbackPort());
				const contextSize = options.contextSize ?? model.contextWindow ?? this.#config.contextSize;
				const gpuLayers = options.gpuLayers ?? this.#config.gpuLayers;
				const logPath = this.#logFilePath(model.id);

				const cmd = [
					llamaBin,
					"-m",
					ggufPath,
					"--host",
					"127.0.0.1",
					"--port",
					String(port),
					"-c",
					String(contextSize),
					"--jinja",
				];
				if (gpuLayers >= 0) {
					cmd.push("-ngl", String(gpuLayers));
				} else {
					cmd.push("-ngl", "999");
				}

				options.onProgress?.(`Starting llama-server for "${model.id}" on 127.0.0.1:${port}...`);
				logger.debug("pirateface: spawning llama-server", { modelId: model.id, cmd, logPath });

				const spawner = this.#deps.spawnServerProcess ?? defaultSpawnServerProcess;
				const { pid } = await spawner({ cmd, logPath });

				const deadline = Date.now() + READY_TIMEOUT_MS;
				while (Date.now() < deadline) {
					if (options.signal?.aborted) {
						try {
							process.kill(pid, "SIGTERM");
						} catch {
							// Ignore if already dead.
						}
						throw new Error(`Aborted while loading "${model.id}"`);
					}
					if (!isPidAlive(pid)) {
						const tail = await readTailLines(logPath);
						throw new Error(
							`llama-server exited prematurely while loading "${model.id}"${tail ? `:\n${tail}` : ""}`,
						);
					}
					if (await this.#probeHttpReady(port)) {
						const readyState: LoadedModelProcessState = {
							modelId: model.id,
							repoId: model.repoId,
							format: "gguf",
							pid,
							port,
							baseUrl: `http://127.0.0.1:${port}/v1`,
							entrypointFile: model.entrypointFile,
							contextSize,
							logPath,
							startedAt: Date.now(),
						};
						await Bun.write(statePath, `${JSON.stringify(readyState, null, 2)}\n`);
						options.onProgress?.(`Model "${model.id}" ready at ${readyState.baseUrl} (PID ${pid}).`);
						return readyState;
					}
					await Bun.sleep(READY_POLL_INTERVAL_MS);
				}

				try {
					process.kill(pid, "SIGTERM");
				} catch {
					// Ignore if already dead.
				}
				const tail = await readTailLines(logPath);
				throw new Error(
					`Timed out waiting for llama-server to become ready for "${model.id}"${tail ? `:\n${tail}` : ""}`,
				);
			},
			{ retries: 400, retryDelayMs: 250 },
		);
	}

	async #stopProcessState(state: LoadedModelProcessState, statePath: string): Promise<void> {
		if (state.pid > 0 && isPidAlive(state.pid)) {
			try {
				process.kill(state.pid, "SIGTERM");
			} catch {
				// Process may have exited concurrently.
			}
			const deadline = Date.now() + STOP_TIMEOUT_MS;
			while (Date.now() < deadline && isPidAlive(state.pid)) {
				await Bun.sleep(100);
			}
			if (isPidAlive(state.pid)) {
				try {
					process.kill(state.pid, "SIGKILL");
				} catch {
					// Process already gone.
				}
			}
		}
		await fs.rm(statePath, { force: true });
	}

	/**
	 * Unload a running model server and remove its state file.
	 */
	async unload(modelId: string): Promise<boolean> {
		const statePath = this.#stateFilePath(modelId);
		const state = await this.#readStateFile(statePath);
		if (!state) return false;
		await this.#stopProcessState(state, statePath);
		return true;
	}

	/**
	 * Unload all running Pirate Face local model servers.
	 */
	async unloadAll(): Promise<string[]> {
		const loaded = await this.listLoaded();
		const stopped: string[] = [];
		for (const item of loaded) {
			if (await this.unload(item.modelId)) {
				stopped.push(item.modelId);
			}
		}
		return stopped;
	}
}
