import { resolvePirateFaceConfig } from "./config";
import { detectVpnStatus } from "./network";
import { type CommandRunner, downloadFromPirateFace, seedToPirateFace } from "./pf-runtime";
import { downloadViaRealDebrid } from "./real-debrid";
import { type LoadModelOptions, LocalModelRuntime, type LocalModelRuntimeDeps } from "./runtime";
import {
	type FetchPopularOptions,
	fetchPopularPirateFaceModels,
	type SearchPirateFaceOptions,
	searchPirateFace,
} from "./search";
import { LocalModelStore } from "./store";
import type {
	InstalledLocalModel,
	LoadedModelProcessState,
	PirateFacePluginConfig,
	PirateFaceSearchResult,
	PopularCategory,
} from "./types";

export interface PirateFaceDownloadAndRegisterOptions {
	files?: string[];
	preferredFile?: string;
	infohash?: string;
	magnet?: string;
	via?: "torrent" | "real-debrid";
	realDebridApiKey?: string;
	allowNoVpn?: boolean;
	load?: boolean;
	loadOptions?: LoadModelOptions;
	signal?: AbortSignal;
	onProgress?: (line: string) => void;
	pfBinOverride?: string;
	runner?: CommandRunner;
}

export interface PirateFaceServiceDeps extends LocalModelRuntimeDeps {
	runner?: CommandRunner;
}

/**
 * Unified service surface shared by the OMP TUI extension (`/local`) and CLI (`omp local` / `omp-local`).
 */
export class PirateFaceService {
	readonly config: PirateFacePluginConfig;
	readonly store: LocalModelStore;
	readonly runtime: LocalModelRuntime;
	#deps: PirateFaceServiceDeps;

	constructor(config?: PirateFacePluginConfig, deps: PirateFaceServiceDeps = {}) {
		this.config = config ?? resolvePirateFaceConfig();
		this.store = new LocalModelStore(this.config);
		this.runtime = new LocalModelRuntime(this.config, deps);
		this.#deps = deps;
	}

	async search(
		query: string,
		options: Omit<SearchPirateFaceOptions, "apiBase"> = {},
	): Promise<PirateFaceSearchResult[]> {
		return searchPirateFace(query, {
			...options,
			apiBase: this.config.apiBase,
			fetchImpl: options.fetchImpl ?? this.#deps.fetchImpl,
		});
	}

	async popular(
		category: PopularCategory = "gguf",
		options: Omit<FetchPopularOptions, "apiBase" | "category"> = {},
	): Promise<PirateFaceSearchResult[]> {
		return fetchPopularPirateFaceModels({
			...options,
			category,
			apiBase: this.config.apiBase,
			fetchImpl: options.fetchImpl ?? this.#deps.fetchImpl,
		});
	}

	async #resolveMagnetTarget(
		target: string,
		options: PirateFaceDownloadAndRegisterOptions,
	): Promise<string | undefined> {
		if (options.magnet?.startsWith("magnet:?")) return options.magnet;
		const trimmed = target.trim();
		if (trimmed.startsWith("magnet:?")) return trimmed;
		if (/^[a-fA-F0-9]{40}$/.test(trimmed)) return `magnet:?xt=urn:btih:${trimmed.toLowerCase()}`;
		if (options.infohash && /^[a-fA-F0-9]{40}$/.test(options.infohash)) {
			return `magnet:?xt=urn:btih:${options.infohash.toLowerCase()}`;
		}
		try {
			const matches = await this.search(trimmed, { limit: 5, signal: options.signal });
			const exact = matches.find(item => item.repoId.toLowerCase() === trimmed.toLowerCase());
			if (exact?.magnet) return exact.magnet;
			if (exact?.infohash && /^[a-fA-F0-9]{40}$/.test(exact.infohash)) {
				return `magnet:?xt=urn:btih:${exact.infohash.toLowerCase()}`;
			}
		} catch {
			// Best-effort magnet lookup; caller handles missing magnet if Real-Debrid was requested.
		}
		return undefined;
	}

	async download(
		target: string,
		options: PirateFaceDownloadAndRegisterOptions = {},
	): Promise<{ model: InstalledLocalModel; loaded?: LoadedModelProcessState }> {
		const destDir = this.store.targetDirectory(target);
		const transport = options.via ?? (this.config.downloadVia === "real-debrid" ? "real-debrid" : "torrent");
		const resolvedMagnet = await this.#resolveMagnetTarget(target, options);

		if (transport === "real-debrid") {
			const apiKey = options.realDebridApiKey ?? this.config.realDebridApiKey;
			if (!apiKey) {
				throw new Error(
					"Real-Debrid selected, but no API key is configured. Set REAL_DEBRID_API_KEY or plugin setting `realDebridApiKey`.",
				);
			}
			if (!resolvedMagnet) {
				throw new Error(
					`Could not resolve a Pirate Face magnet/infohash for "${target}" to submit to Real-Debrid.`,
				);
			}
			await downloadViaRealDebrid(resolvedMagnet, destDir, {
				apiKey,
				files: options.files,
				signal: options.signal,
				onProgress: options.onProgress,
				fetchImpl: this.#deps.fetchImpl,
			});
		} else {
			if (this.config.requireVpn && !options.allowNoVpn) {
				const vpn = detectVpnStatus();
				if (!vpn.connected) {
					throw new Error(
						"No active VPN interface detected (requireVpn is enabled). Connect your VPN, pass `--allow-no-vpn`, or use Real-Debrid (`--via real-debrid`).",
					);
				}
			}
			// Prefer the Pirate Face magnet when available so `pf` uses trackers + Pirate Face web seeds
			// without querying huggingface.co/api/models/...
			const pfTarget = resolvedMagnet ?? target;
			await downloadFromPirateFace(pfTarget, destDir, this.config, {
				files: options.files,
				signal: options.signal,
				onProgress: options.onProgress,
				pfBinOverride: options.pfBinOverride,
				runner: options.runner ?? this.#deps.runner,
			});
		}

		const preferredFile = options.preferredFile ?? options.files?.[0];
		const model = await this.store.registerDirectory({
			repoId: target.trim(),
			dir: destDir,
			preferredFile,
			infohash: options.infohash,
		});

		let loaded: LoadedModelProcessState | undefined;
		if (options.load) {
			loaded = await this.runtime.load(model, {
				...options.loadOptions,
				signal: options.signal,
				onProgress: options.onProgress,
			});
		}
		return { model, loaded };
	}

	async listWithStatus(): Promise<{
		models: InstalledLocalModel[];
		loadedByModelId: Map<string, LoadedModelProcessState>;
	}> {
		const [models, loadedList] = await Promise.all([this.store.list(), this.runtime.listLoaded()]);
		const loadedByModelId = new Map<string, LoadedModelProcessState>();
		for (const item of loadedList) {
			loadedByModelId.set(item.modelId, item);
		}
		return { models, loadedByModelId };
	}

	async load(
		idOrRepo: string,
		options: LoadModelOptions = {},
	): Promise<{
		model: InstalledLocalModel;
		state: LoadedModelProcessState;
	}> {
		const model = await this.store.get(idOrRepo);
		if (!model) {
			throw new Error(`Local model "${idOrRepo}" is not downloaded. Run \`download <org/model>\` first.`);
		}
		const state = await this.runtime.load(model, options);
		return { model, state };
	}

	async unload(idOrRepo: string): Promise<{ modelId: string; stopped: boolean }> {
		const model = await this.store.get(idOrRepo);
		const modelId = model?.id ?? idOrRepo.trim().replace(/^pirateface\//, "");
		const stopped = await this.runtime.unload(modelId);
		return { modelId, stopped };
	}

	async unloadAll(): Promise<string[]> {
		return this.runtime.unloadAll();
	}

	async remove(idOrRepo: string): Promise<InstalledLocalModel> {
		const model = await this.store.get(idOrRepo);
		if (!model) {
			throw new Error(`Local model "${idOrRepo}" is not installed.`);
		}
		await this.runtime.unload(model.id);
		await this.store.remove(model.id);
		return model;
	}

	async selectFile(idOrRepo: string, file: string): Promise<InstalledLocalModel> {
		const existing = await this.store.get(idOrRepo);
		if (!existing) {
			throw new Error(`Local model "${idOrRepo}" is not installed.`);
		}
		await this.runtime.unload(existing.id);
		return this.store.selectEntrypointFile(existing.id, file);
	}

	async seed(
		idOrRepo: string,
		options: { signal?: AbortSignal; onProgress?: (line: string) => void } = {},
	): Promise<InstalledLocalModel> {
		const model = await this.store.get(idOrRepo);
		if (!model) {
			throw new Error(`Local model "${idOrRepo}" is not installed.`);
		}
		await seedToPirateFace(model.repoId, model.dir, this.config, {
			signal: options.signal,
			onProgress: options.onProgress,
			runner: this.#deps.runner,
		});
		return model;
	}
}
