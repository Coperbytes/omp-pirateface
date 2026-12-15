import * as fs from "node:fs/promises";
import * as path from "node:path";
import { isEnoent, withFileLock } from "@oh-my-pi/pi-utils";
import { DEFAULT_CONTEXT_SIZE, DEFAULT_MAX_TOKENS, PROVIDER_ID } from "./config";
import { deriveModelIdFromTarget } from "./pf-runtime";
import type { InstalledLocalModel, LocalModelFormat, PirateFacePluginConfig } from "./types";

const REGISTRY_FILENAME = "registry.json";
const SPLIT_GGUF_RE = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i;
const IGNORED_DIRS = new Set([".git", ".cache", ".omp", "__pycache__", "node_modules", "pf-cache"]);

interface RegistryFile {
	version: 1;
	models: InstalledLocalModel[];
}

export interface InspectedModelArtifacts {
	format: LocalModelFormat;
	entrypointFile: string;
	availableFiles: string[];
	sizeBytes: number;
	contextWindow: number;
}

interface ScannedFile {
	relativePath: string;
	sizeBytes: number;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function toPosixRelative(baseDir: string, fullPath: string): string {
	return path.relative(baseDir, fullPath).split(path.sep).join("/");
}

async function scanDirectoryFiles(rootDir: string): Promise<ScannedFile[]> {
	const results: ScannedFile[] = [];
	const walk = async (currentDir: string): Promise<void> => {
		const entries = await fs.readdir(currentDir, { withFileTypes: true });
		for (const entry of entries) {
			if (IGNORED_DIRS.has(entry.name)) continue;
			const fullPath = path.join(currentDir, entry.name);
			if (entry.isDirectory()) {
				await walk(fullPath);
			} else if (entry.isFile()) {
				const stat = await fs.stat(fullPath);
				results.push({
					relativePath: toPosixRelative(rootDir, fullPath),
					sizeBytes: stat.size,
				});
			}
		}
	};
	await walk(rootDir);
	results.sort((a, b) => a.relativePath.localeCompare(b.relativePath));
	return results;
}

async function readContextWindowFromConfigJson(modelDir: string, fallbackContextSize: number): Promise<number> {
	try {
		const raw: unknown = await Bun.file(path.join(modelDir, "config.json")).json();
		if (!isRecord(raw)) return fallbackContextSize;
		const candidates = [
			raw.max_position_embeddings,
			raw.max_seq_len,
			raw.seq_length,
			raw.n_positions,
			raw.model_max_length,
			isRecord(raw.text_config) ? raw.text_config.max_position_embeddings : undefined,
		];
		for (const candidate of candidates) {
			if (
				typeof candidate === "number" &&
				Number.isFinite(candidate) &&
				candidate >= 512 &&
				candidate <= 2_097_152
			) {
				return Math.trunc(candidate);
			}
		}
	} catch {
		// Missing or non-JSON config.json falls back to configured default.
	}
	return fallbackContextSize;
}

function computeGgufEntrypoints(files: ScannedFile[]): Array<{ entrypoint: string; totalBytes: number }> {
	const ggufFiles = files.filter(
		file =>
			file.relativePath.toLowerCase().endsWith(".gguf") &&
			!path.posix.basename(file.relativePath).toLowerCase().startsWith("mmproj"),
	);
	if (ggufFiles.length === 0) return [];

	const splitTotals = new Map<string, { firstShard?: string; totalBytes: number }>();
	const singles: Array<{ entrypoint: string; totalBytes: number }> = [];

	for (const file of ggufFiles) {
		const splitMatch = SPLIT_GGUF_RE.exec(file.relativePath);
		if (!splitMatch) {
			singles.push({ entrypoint: file.relativePath, totalBytes: file.sizeBytes });
			continue;
		}
		const prefix = splitMatch[1]!.toLowerCase();
		const shardIndex = Number.parseInt(splitMatch[2]!, 10);
		const existing = splitTotals.get(prefix) ?? { totalBytes: 0 };
		existing.totalBytes += file.sizeBytes;
		if (shardIndex === 1) {
			existing.firstShard = file.relativePath;
		}
		splitTotals.set(prefix, existing);
	}

	for (const group of splitTotals.values()) {
		if (group.firstShard) {
			singles.push({ entrypoint: group.firstShard, totalBytes: group.totalBytes });
		}
	}

	singles.sort((a, b) => a.entrypoint.localeCompare(b.entrypoint));
	return singles;
}

/**
 * Inspect a downloaded model directory to classify its weight format (`gguf`, `onnx`, or `mlx`),
 * available quantization files, disk footprint, and context window purely from files on disk.
 */
export async function inspectModelDirectory(
	modelDir: string,
	defaultContextSize = DEFAULT_CONTEXT_SIZE,
	preferredFile?: string,
): Promise<InspectedModelArtifacts> {
	const files = await scanDirectoryFiles(modelDir);
	if (files.length === 0) {
		throw new Error(`Downloaded directory is empty: ${modelDir}`);
	}

	const contextWindow = await readContextWindowFromConfigJson(modelDir, defaultContextSize);

	// 1. GGUF weights (served via llama-server)
	const ggufGroups = computeGgufEntrypoints(files);
	if (ggufGroups.length > 0) {
		const normalizedPreferred = preferredFile?.replace(/\\/g, "/");
		const selected =
			(normalizedPreferred
				? ggufGroups.find(
						group =>
							group.entrypoint === normalizedPreferred ||
							path.posix.basename(group.entrypoint).toLowerCase() ===
								path.posix.basename(normalizedPreferred).toLowerCase(),
					)
				: undefined) ?? ggufGroups[0]!;
		return {
			format: "gguf",
			entrypointFile: selected.entrypoint,
			availableFiles: ggufGroups.map(group => group.entrypoint),
			sizeBytes: selected.totalBytes,
			contextWindow,
		};
	}

	// 2. ONNX weights (served via OMP's built-in ONNX tiny/local worker)
	const onnxFiles = files.filter(file => file.relativePath.toLowerCase().endsWith(".onnx"));
	if (onnxFiles.length > 0) {
		const totalBytes = files.reduce((sum, file) => sum + file.sizeBytes, 0);
		return {
			format: "onnx",
			entrypointFile: ".",
			availableFiles: onnxFiles.map(file => file.relativePath),
			sizeBytes: totalBytes,
			contextWindow,
		};
	}

	// 3. Safetensors + config.json (MLX / HF local weights served via OMP's built-in MLX worker)
	const hasConfigJson = files.some(file => file.relativePath === "config.json");
	const safetensorFiles = files.filter(file => file.relativePath.toLowerCase().endsWith(".safetensors"));
	if (hasConfigJson && safetensorFiles.length > 0) {
		const totalBytes = files.reduce((sum, file) => sum + file.sizeBytes, 0);
		return {
			format: "mlx",
			entrypointFile: ".",
			availableFiles: safetensorFiles.map(file => file.relativePath),
			sizeBytes: totalBytes,
			contextWindow,
		};
	}

	throw new Error(
		`No supported local model weights (.gguf, .onnx, or config.json + .safetensors) found in ${modelDir}`,
	);
}

/**
 * Persistent registry of downloaded Pirate Face models on disk.
 */
export class LocalModelStore {
	#config: PirateFacePluginConfig;

	constructor(config: PirateFacePluginConfig) {
		this.#config = config;
	}

	get modelsDir(): string {
		return this.#config.modelsDir;
	}

	get registryPath(): string {
		return path.join(this.#config.modelsDir, REGISTRY_FILENAME);
	}

	async #readRegistry(): Promise<RegistryFile> {
		try {
			const parsed: unknown = await Bun.file(this.registryPath).json();
			if (isRecord(parsed) && Array.isArray(parsed.models)) {
				return {
					version: 1,
					models: parsed.models as InstalledLocalModel[],
				};
			}
		} catch (err) {
			if (!isEnoent(err)) throw err;
		}
		return { version: 1, models: [] };
	}

	async #writeRegistry(registry: RegistryFile): Promise<void> {
		await Bun.write(this.registryPath, `${JSON.stringify(registry, null, 2)}\n`);
	}

	async list(): Promise<InstalledLocalModel[]> {
		const registry = await this.#readRegistry();
		return [...registry.models].sort((a, b) => a.id.localeCompare(b.id));
	}

	async get(idOrRepo: string): Promise<InstalledLocalModel | undefined> {
		const raw = idOrRepo.trim();
		const stripped = raw.startsWith(`${PROVIDER_ID}/`) ? raw.slice(PROVIDER_ID.length + 1) : raw;
		const needle = stripped.toLowerCase();
		const models = await this.list();
		return (
			models.find(model => model.id.toLowerCase() === needle) ??
			models.find(model => model.repoId.toLowerCase() === needle)
		);
	}

	/** Destination directory where a target repository should be downloaded. */
	targetDirectory(target: string): string {
		return path.join(this.#config.modelsDir, deriveModelIdFromTarget(target));
	}

	/**
	 * Inspect a downloaded model directory and upsert its entry in `registry.json`.
	 */
	async registerDirectory(params: {
		id?: string;
		name?: string;
		repoId: string;
		dir: string;
		preferredFile?: string;
		infohash?: string;
	}): Promise<InstalledLocalModel> {
		const resolvedDir = path.resolve(params.dir);
		const inspected = await inspectModelDirectory(resolvedDir, this.#config.contextSize, params.preferredFile);
		const id = params.id?.trim() || deriveModelIdFromTarget(params.repoId);
		const fileSuffix =
			inspected.format === "gguf" && inspected.availableFiles.length > 1
				? ` (${path.posix.basename(inspected.entrypointFile)})`
				: "";
		const name = params.name?.trim() || `${params.repoId}${fileSuffix}`;
		const maxTokens = Math.min(DEFAULT_MAX_TOKENS, Math.max(1024, Math.floor(inspected.contextWindow / 2)));

		await fs.mkdir(this.#config.modelsDir, { recursive: true });
		return withFileLock(`${this.registryPath}.lock`, async () => {
			const registry = await this.#readRegistry();
			const entry: InstalledLocalModel = {
				id,
				name,
				repoId: params.repoId,
				format: inspected.format,
				dir: resolvedDir,
				entrypointFile: inspected.entrypointFile,
				availableFiles: inspected.availableFiles,
				sizeBytes: inspected.sizeBytes,
				contextWindow: inspected.contextWindow,
				maxTokens,
				downloadedAt: new Date().toISOString(),
				infohash: params.infohash,
			};
			const existingIndex = registry.models.findIndex(item => item.id === id);
			if (existingIndex >= 0) {
				registry.models[existingIndex] = entry;
			} else {
				registry.models.push(entry);
			}
			await this.#writeRegistry(registry);
			return entry;
		});
	}

	/**
	 * Switch the active `.gguf` entrypoint file when a downloaded repository contains multiple quantizations.
	 */
	async selectEntrypointFile(idOrRepo: string, preferredFile: string): Promise<InstalledLocalModel> {
		const existing = await this.get(idOrRepo);
		if (!existing) {
			throw new Error(`Local model "${idOrRepo}" is not installed.`);
		}
		return this.registerDirectory({
			id: existing.id,
			repoId: existing.repoId,
			dir: existing.dir,
			preferredFile,
			infohash: existing.infohash,
		});
	}

	/**
	 * Remove a model from `registry.json` and delete its directory if managed under `modelsDir`.
	 */
	async remove(idOrRepo: string): Promise<InstalledLocalModel | undefined> {
		const existing = await this.get(idOrRepo);
		if (!existing) return undefined;

		await fs.mkdir(this.#config.modelsDir, { recursive: true });
		await withFileLock(`${this.registryPath}.lock`, async () => {
			const registry = await this.#readRegistry();
			registry.models = registry.models.filter(model => model.id !== existing.id);
			await this.#writeRegistry(registry);
		});

		const managedRoot = `${path.resolve(this.#config.modelsDir)}${path.sep}`;
		const modelDir = path.resolve(existing.dir);
		if (modelDir.startsWith(managedRoot)) {
			await fs.rm(modelDir, { recursive: true, force: true });
		}
		return existing;
	}
}
