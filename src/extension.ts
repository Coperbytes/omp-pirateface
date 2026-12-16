import * as fs from "node:fs/promises";
import {
	type Api,
	type AssistantMessage,
	type AssistantMessageEvent,
	type Context,
	type Model,
	type SimpleStreamOptions,
	streamSimple,
	type Usage,
} from "@oh-my-pi/pi-ai";
import { AssistantMessageEventStream } from "@oh-my-pi/pi-ai/utils/event-stream";
import { buildModel } from "@oh-my-pi/pi-catalog/build";
import {
	buildLocalInferenceMessages,
	type ExtensionAPI,
	type ExtensionCommandContext,
	getPluginSettings,
	type ProviderModelConfig,
	replaceTabs,
	settings,
	shortenPath,
} from "@oh-my-pi/pi-coding-agent";
import { formatByteSize, PLUGIN_PACKAGE_NAME, PROVIDER_API_ID, PROVIDER_ID, resolvePirateFaceConfig } from "./config";
import { detectVpnStatus } from "./network";
import { PirateFaceService } from "./service";
import { createOmpTinyWorkerBridge } from "./tiny-bridge";
import { type BrowserTab, type LocalBrowserResult, openPirateFaceBrowser } from "./tui-browser";
import type { InstalledLocalModel, LoadedModelProcessState, PirateFacePluginConfig, PopularCategory } from "./types";

const SUBCOMMANDS = [
	"popular",
	"browse",
	"search",
	"download",
	"cancel",
	"list",
	"load",
	"unload",
	"remove",
	"status",
	"role",
	"file",
	"seed",
	"help",
] as const;

const STATUS_BAR_KEY = "pirateface-download";

interface ActiveDownload {
	key: string;
	repoId: string;
	transport: "torrent" | "real-debrid";
	controller: AbortController;
	lastProgress: string;
}

const POPULAR_CATEGORIES = ["gguf", "spotlights", "mlx-onnx", "all"] as const;

const ASSIGNABLE_ROLES = ["default", "smol", "tiny", "memory", "judge"] as const;

function sanitizeTuiText(text: string): string {
	return replaceTabs(text).trim();
}

function zeroUsage(): Usage {
	return {
		input: 0,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: 0,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

function createAssistantMessage(model: Model<Api>): AssistantMessage {
	return {
		role: "assistant",
		content: [],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: zeroUsage(),
		stopReason: "stop",
		timestamp: Date.now(),
	};
}

function restampMessageIdentity(target: AssistantMessage, model: Model<Api>): AssistantMessage {
	target.api = model.api;
	target.provider = model.provider;
	target.model = model.id;
	return target;
}

function restampStreamEvent(event: AssistantMessageEvent, model: Model<Api>): AssistantMessageEvent {
	if ("partial" in event && event.partial) {
		restampMessageIdentity(event.partial, model);
	}
	if (event.type === "done") {
		restampMessageIdentity(event.message, model);
	} else if (event.type === "error") {
		restampMessageIdentity(event.error, model);
	}
	return event;
}

function toProviderModelConfig(entry: InstalledLocalModel): ProviderModelConfig {
	return {
		id: entry.id,
		name: `${entry.name} [${entry.format.toUpperCase()}]`,
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: entry.contextWindow,
		maxTokens: entry.maxTokens,
	};
}

function emitStreamError(
	stream: AssistantMessageEventStream,
	model: Model<Api>,
	reason: "aborted" | "error",
	message: string,
): void {
	const output = createAssistantMessage(model);
	output.stopReason = reason;
	output.errorMessage = message;
	stream.push({ type: "start", partial: output });
	stream.push({ type: "error", reason, error: output });
}

async function forwardPirateFaceStream(
	service: PirateFaceService,
	stream: AssistantMessageEventStream,
	model: Model<Api>,
	context: Context,
	options: SimpleStreamOptions | undefined,
): Promise<void> {
	try {
		const installed = await service.store.get(model.id);
		if (!installed) {
			emitStreamError(
				stream,
				model,
				"error",
				`Local Pirate Face model "${model.id}" is not installed. Run \`/pf download <org/model>\`.`,
			);
			return;
		}

		// ONNX and MLX models execute directly on OMP's built-in daemon-managed tiny/local worker.
		if (installed.format === "onnx" || installed.format === "mlx") {
			const bridge = service.runtime.tinyBridge;
			if (!bridge) {
				emitStreamError(stream, model, "error", "OMP built-in ONNX/MLX worker bridge is unavailable.");
				return;
			}
			const output = createAssistantMessage(model);
			stream.push({ type: "start", partial: output });
			const text = await bridge.chatDirectory({
				modelKey: installed.id,
				dir: installed.dir,
				backend: installed.format,
				messages: buildLocalInferenceMessages(context),
				maxTokens: options?.maxTokens,
				signal: options?.signal,
			});
			if (!text) {
				const aborted = Boolean(options?.signal?.aborted);
				output.stopReason = aborted ? "aborted" : "error";
				output.errorMessage = aborted
					? "Local inference request aborted."
					: `Local ${installed.format.toUpperCase()} worker returned no output.`;
				stream.push({ type: "error", reason: output.stopReason, error: output });
				return;
			}
			output.content.push({ type: "text", text });
			stream.push({ type: "text_start", contentIndex: 0, partial: output });
			stream.push({ type: "text_delta", contentIndex: 0, delta: text, partial: output });
			stream.push({ type: "text_end", contentIndex: 0, content: text, partial: output });
			stream.push({ type: "done", reason: "stop", message: output });
			return;
		}

		// GGUF models auto-start (or reuse) managed llama-server and stream via OpenAI Chat Completions
		// using OMP's KDL-authored `llama.cpp` provider policy (`providerType: "llama.cpp"`).
		const state = await service.runtime.load(installed, { signal: options?.signal });
		const backendModel = buildModel({
			id: installed.id,
			name: installed.name,
			api: "openai-completions",
			provider: "pirateface-llama-server",
			providerType: "llama.cpp",
			baseUrl: state.baseUrl,
			reasoning: model.reasoning,
			input: [...model.input],
			cost: { ...model.cost },
			contextWindow: state.contextSize,
			maxTokens: model.maxTokens,
		});

		const upstream = streamSimple(backendModel, context, {
			...options,
			apiKey: "pirateface-local",
		});
		for await (const event of upstream) {
			stream.push(restampStreamEvent(event, model));
		}
	} catch (err) {
		const aborted = Boolean(options?.signal?.aborted);
		const message = err instanceof Error ? err.message : String(err);
		emitStreamError(stream, model, aborted ? "aborted" : "error", message);
	}
}

function tokenizeArgs(raw: string): string[] {
	const tokens: string[] = [];
	const re = /"([^"]*)"|'([^']*)'|(\S+)/g;
	for (const match of raw.matchAll(re)) {
		tokens.push(match[1] ?? match[2] ?? match[3] ?? "");
	}
	return tokens;
}

function formatModelSummaryLine(model: InstalledLocalModel, loaded?: LoadedModelProcessState): string {
	const status = loaded
		? loaded.port > 0
			? `LOADED (127.0.0.1:${loaded.port}, pid ${loaded.pid})`
			: `LOADED (omp ${loaded.format} worker)`
		: "stopped";
	return `${PROVIDER_ID}/${model.id} [${model.format.toUpperCase()}, ${formatByteSize(model.sizeBytes)}, ctx ${model.contextWindow}] — ${status}`;
}

const HELP_TEXT = [
	"Pirate Face Local Models (/pf, alias /pirateface):",
	"  /pf                                  Open interactive Popular Models browser",
	"  /pf popular [gguf|spotlights|mlx-onnx|all]  Browse trending/seeded models",
	"  /pf browse                           Open interactive Popular Models browser",
	"  /pf status                           Show downloaded models and running servers",
	"  /pf search <query>                   Search pirateface.co BitTorrent index",
	"  /pf download <org/model> [--file F] [--load] [--no-seed]  Download in background",
	"  /pf cancel [model|--all]             Cancel active background download(s)",
	"  /pf list                             List installed local models",
	"  /pf load [model-id] [--use]          Start local runtime (llama-server or ONNX/MLX worker)",
	"  /pf unload [model-id|--all]          Stop running local model server(s)",
	"  /pf role <default|smol|tiny|memory|judge> <model-id>  Assign model to chat or role",
	"  /pf file <model-id> [filename]       Select active .gguf quantization file",
	"  /pf seed <model-id>                  Seed downloaded model back to Pirate Face",
	"  /pf remove <model-id>                Unload and delete downloaded model",
].join("\n");

async function resolveInteractiveDownloadTransport(
	ctx: ExtensionCommandContext,
	pluginConfig: PirateFacePluginConfig,
): Promise<{ via: "torrent" | "real-debrid"; realDebridApiKey?: string } | null> {
	if (pluginConfig.downloadVia === "real-debrid" && pluginConfig.realDebridApiKey) {
		return { via: "real-debrid", realDebridApiKey: pluginConfig.realDebridApiKey };
	}

	const vpn = detectVpnStatus();
	if (pluginConfig.downloadVia === "torrent" && (vpn.connected || !pluginConfig.requireVpn)) {
		return { via: "torrent" };
	}

	if (!ctx.hasUI) {
		if (pluginConfig.realDebridApiKey && !vpn.connected) {
			return { via: "real-debrid", realDebridApiKey: pluginConfig.realDebridApiKey };
		}
		return { via: "torrent" };
	}

	const vpnLabel = vpn.connected ? `VPN active (${vpn.interfaces.join(", ")})` : "⚠ No VPN detected — P2P IP visible";
	const rdOption = {
		label: "Real-Debrid (HTTPS, no P2P)",
		description: pluginConfig.realDebridApiKey
			? "Uses configured REAL_DEBRID_API_KEY"
			: "Prompts for Real-Debrid API token",
	};
	const torrentOption = {
		label: "BitTorrent (pf)",
		description: vpnLabel,
	};
	const options = vpn.connected ? [torrentOption, rdOption, "Cancel"] : [rdOption, torrentOption, "Cancel"];
	const choice = await ctx.ui.select(
		`Download transport (${vpn.connected ? `VPN: ${vpn.interfaces.join(", ")}` : "No VPN detected"})`,
		options,
	);
	if (!choice || choice === "Cancel") return null;

	if (choice.startsWith("Real-Debrid")) {
		let apiKey = pluginConfig.realDebridApiKey;
		if (!apiKey) {
			apiKey = (
				await ctx.ui.input(
					"Enter Real-Debrid API token (from https://real-debrid.com/apitoken)",
					"Paste API token or set REAL_DEBRID_API_KEY",
				)
			)?.trim();
			if (!apiKey) return null;
		}
		return { via: "real-debrid", realDebridApiKey: apiKey };
	}

	return { via: "torrent" };
}

/**
 * OMP extension entrypoint for `@oh-my-pi/omp-pirateface`.
 */
export default async function piratefaceExtension(pi: ExtensionAPI): Promise<void> {
	const rawSettings = await getPluginSettings(PLUGIN_PACKAGE_NAME, process.cwd());
	const config = resolvePirateFaceConfig(rawSettings);
	const service = new PirateFaceService(config, {
		tinyBridge: createOmpTinyWorkerBridge(),
	});
	const activeDownloads = new Map<string, ActiveDownload>();

	const updateDownloadStatusBar = (ctx: ExtensionCommandContext): void => {
		if (activeDownloads.size === 0) {
			ctx.ui.setStatus(STATUS_BAR_KEY, undefined);
			return;
		}
		if (activeDownloads.size === 1) {
			const [dl] = activeDownloads.values();
			const rawProgress = dl?.lastProgress ? ` — ${dl.lastProgress}` : "";
			const full = sanitizeTuiText(`⬇ pf: ${dl?.repoId ?? ""}${rawProgress} (/pf cancel)`);
			const clipped = full.length > 90 ? `${full.slice(0, 89)}…` : full;
			ctx.ui.setStatus(STATUS_BAR_KEY, clipped);
			return;
		}
		ctx.ui.setStatus(STATUS_BAR_KEY, `⬇ pf: ${activeDownloads.size} downloads active (/pf cancel)`);
	};

	pi.on("session_shutdown", () => {
		for (const dl of activeDownloads.values()) {
			dl.controller.abort();
		}
		activeDownloads.clear();
	});

	const syncProviderCatalog = async (): Promise<InstalledLocalModel[]> => {
		const models = await service.store.list();
		pi.registerProvider(PROVIDER_ID, {
			baseUrl: "http://127.0.0.1:0/v1",
			apiKey: "pirateface-local",
			api: PROVIDER_API_ID as Api,
			models: models.map(toProviderModelConfig),
			streamSimple(model, context, options) {
				const stream = new AssistantMessageEventStream();
				void forwardPirateFaceStream(service, stream, model, context, options);
				return stream;
			},
		});
		return models;
	};

	await syncProviderCatalog();

	async function pickInstalledModel(
		ctx: ExtensionCommandContext,
		title: string,
	): Promise<InstalledLocalModel | undefined> {
		const { models, loadedByModelId } = await service.listWithStatus();
		if (models.length === 0) {
			ctx.ui.notify(
				"No Pirate Face models downloaded yet. Run `/pf search <query>` or `/pf download <org/model>`.",
				"warning",
			);
			return undefined;
		}
		if (!ctx.hasUI) return models[0];
		const choice = await ctx.ui.select(
			title,
			models.map(item => ({
				label: item.id,
				description: sanitizeTuiText(
					`${item.repoId} · ${item.format.toUpperCase()} · ${formatByteSize(item.sizeBytes)}${loadedByModelId.has(item.id) ? " · LOADED" : ""}`,
				),
			})),
		);
		if (!choice) return undefined;
		return models.find(item => item.id === choice);
	}

	async function activateAsChatModel(ctx: ExtensionCommandContext, modelId: string): Promise<boolean> {
		const registered = ctx.modelRegistry.find(PROVIDER_ID, modelId);
		if (!registered) return false;
		return pi.setModel(registered);
	}

	const commandOptions = {
		description: "Search, BitTorrent-download from pirateface.co, and load/unload local models",
		getArgumentCompletions(prefix: string) {
			const trimmed = prefix.trimStart();
			if (!trimmed.includes(" ")) {
				return SUBCOMMANDS.filter(sub => sub.startsWith(trimmed)).map(sub => ({
					value: sub,
					label: sub,
				}));
			}
			const [sub, rest = ""] = trimmed.split(/\s+/, 2);
			if (sub === "role" && !rest.includes(" ")) {
				return ASSIGNABLE_ROLES.filter(role => role.startsWith(rest)).map(role => ({
					value: `role ${role}`,
					label: role,
				}));
			}
			if (sub === "popular" && !rest.includes(" ")) {
				return POPULAR_CATEGORIES.filter(cat => cat.startsWith(rest)).map(cat => ({
					value: `popular ${cat}`,
					label: cat,
				}));
			}
			return null;
		},
		async handler(rawArgs: string, ctx: ExtensionCommandContext) {
			const tokens = tokenizeArgs(rawArgs.trim());
			const action = (tokens[0] ?? (ctx.hasUI ? "browse" : "status")).toLowerCase();
			const rest = tokens.slice(1);

			const startBackgroundDownload = async (params: {
				target: string;
				infohash?: string;
				magnet?: string;
				files?: string[];
				via: "torrent" | "real-debrid";
				realDebridApiKey?: string;
				load?: boolean;
				seed?: boolean;
			}): Promise<void> => {
				const key = params.target.trim().toLowerCase();
				if (activeDownloads.has(key)) {
					ctx.ui.notify(
						sanitizeTuiText(`Download already in progress for ${params.target}. Use /pf cancel to stop it.`),
						"warning",
					);
					return;
				}
				const controller = new AbortController();
				const entry: ActiveDownload = {
					key,
					repoId: params.target.trim(),
					transport: params.via,
					controller,
					lastProgress: "starting…",
				};
				activeDownloads.set(key, entry);
				updateDownloadStatusBar(ctx);
				ctx.ui.notify(
					sanitizeTuiText(
						`Started background download for ${entry.repoId} via ${params.via === "real-debrid" ? "Real-Debrid HTTPS" : "BitTorrent"}. Run \`/pf cancel\` to stop.`,
					),
					"info",
				);

				const runTask = async (): Promise<void> => {
					const hadExisting = Boolean(await service.store.get(entry.repoId));
					try {
						const { model, loaded } = await service.download(entry.repoId, {
							infohash: params.infohash,
							magnet: params.magnet,
							files: params.files,
							via: params.via,
							realDebridApiKey: params.realDebridApiKey,
							allowNoVpn: true,
							seed: params.seed,
							load: params.load,
							signal: controller.signal,
							onProgress: line => {
								entry.lastProgress = sanitizeTuiText(line);
								updateDownloadStatusBar(ctx);
							},
						});
						await syncProviderCatalog();
						if (loaded) {
							await activateAsChatModel(ctx, model.id);
							ctx.ui.notify(
								sanitizeTuiText(
									`Downloaded, loaded, and activated ${PROVIDER_ID}/${model.id} (${loaded.baseUrl}).`,
								),
								"info",
							);
						} else {
							ctx.ui.notify(
								sanitizeTuiText(
									`Downloaded ${PROVIDER_ID}/${model.id} (${model.format.toUpperCase()}, ${formatByteSize(model.sizeBytes)}).`,
								),
								"info",
							);
						}
					} catch (err) {
						if (controller.signal.aborted) {
							if (!hadExisting) {
								await fs
									.rm(service.store.targetDirectory(entry.repoId), { recursive: true, force: true })
									.catch(() => {});
							}
							ctx.ui.notify(sanitizeTuiText(`Cancelled download for ${entry.repoId}.`), "info");
						} else {
							const message = err instanceof Error ? err.message : String(err);
							ctx.ui.notify(
								sanitizeTuiText(`Pirate Face download error (${entry.repoId}): ${message}`),
								"error",
							);
						}
					} finally {
						activeDownloads.delete(key);
						updateDownloadStatusBar(ctx);
					}
				};

				if (!ctx.hasUI) {
					await runTask();
				} else {
					void runTask();
				}
			};

			const handleBrowserSelection = async (picked: LocalBrowserResult): Promise<void> => {
				if (!picked) return;
				if (picked.kind === "remote") {
					const actionChoice = await ctx.ui.select(`Pirate Face: ${picked.item.repoId}`, [
						"Download & Load",
						"Download only",
						"Cancel",
					]);
					if (!actionChoice || actionChoice === "Cancel") return;
					const transport = await resolveInteractiveDownloadTransport(ctx, service.config);
					if (!transport) return;
					await startBackgroundDownload({
						target: picked.item.repoId,
						infohash: picked.item.infohash,
						magnet: picked.item.magnet,
						via: transport.via,
						realDebridApiKey: transport.realDebridApiKey,
						load: actionChoice === "Download & Load",
					});
					return;
				}

				const model = picked.model;
				const loadedState = await service.runtime.getLoadedState(model.id);
				const options = ["Load & Use as Chat", "Load only", "Assign to Role"];
				if (model.availableFiles.length > 1) options.push("Switch .gguf file");
				if (loadedState) options.push("Unload");
				options.push("Seed", "Remove", "Cancel");

				const actionChoice = await ctx.ui.select(
					`${PROVIDER_ID}/${model.id} [${model.format.toUpperCase()}]`,
					options,
				);
				if (!actionChoice || actionChoice === "Cancel") return;

				if (actionChoice === "Load & Use as Chat" || actionChoice === "Load only") {
					ctx.ui.notify(sanitizeTuiText(`Loading ${PROVIDER_ID}/${model.id}...`), "info");
					const state = await service.runtime.load(model);
					await syncProviderCatalog();
					if (actionChoice === "Load & Use as Chat") {
						await activateAsChatModel(ctx, model.id);
					}
					ctx.ui.notify(sanitizeTuiText(`Loaded ${PROVIDER_ID}/${model.id} at ${state.baseUrl}.`), "info");
				} else if (actionChoice === "Assign to Role") {
					const roleChoice = await ctx.ui.select(`Assign role for ${PROVIDER_ID}/${model.id}`, [
						...ASSIGNABLE_ROLES,
					]);
					if (!roleChoice) return;
					await syncProviderCatalog();
					const fullSelector = `${PROVIDER_ID}/${model.id}`;
					if (roleChoice === "default") await activateAsChatModel(ctx, model.id);
					settings.setModelRole(roleChoice, fullSelector);
					ctx.ui.notify(sanitizeTuiText(`Assigned role "${roleChoice}" -> ${fullSelector}.`), "info");
				} else if (actionChoice === "Switch .gguf file") {
					const fileChoice = await ctx.ui.select(
						`Select active weight file for ${model.id}`,
						model.availableFiles.map(file => ({
							label: file,
							description: file === model.entrypointFile ? "active" : undefined,
						})),
					);
					if (!fileChoice) return;
					const updated = await service.selectFile(model.id, fileChoice);
					await syncProviderCatalog();
					ctx.ui.notify(
						sanitizeTuiText(
							`Selected ${updated.entrypointFile} (${formatByteSize(updated.sizeBytes)}) for ${PROVIDER_ID}/${updated.id}.`,
						),
						"info",
					);
				} else if (actionChoice === "Unload") {
					await service.unload(model.id);
					ctx.ui.notify(sanitizeTuiText(`Unloaded ${PROVIDER_ID}/${model.id}.`), "info");
				} else if (actionChoice === "Seed") {
					ctx.ui.notify(sanitizeTuiText(`Seeding ${model.repoId} to Pirate Face swarm...`), "info");
					await service.seed(model.id);
					ctx.ui.notify(sanitizeTuiText(`Seeded ${model.repoId} successfully.`), "info");
				} else if (actionChoice === "Remove") {
					const confirmed = await ctx.ui.confirm(
						"Remove local model?",
						`Unload and delete ${PROVIDER_ID}/${model.id} (${shortenPath(model.dir)}) from disk?`,
					);
					if (!confirmed) return;
					await service.remove(model.id);
					await syncProviderCatalog();
					ctx.ui.notify(sanitizeTuiText(`Removed ${PROVIDER_ID}/${model.id}.`), "info");
				}
			};

			try {
				if (action === "help" || action === "--help" || action === "-h") {
					ctx.ui.notify(sanitizeTuiText(HELP_TEXT), "info");
					return;
				}

				if (action === "browse" || action === "popular") {
					const rawCat = rest[0]?.toLowerCase();
					const category: PopularCategory =
						rawCat === "spotlights" || rawCat === "mlx-onnx" || rawCat === "all" || rawCat === "gguf"
							? rawCat
							: "gguf";
					if (ctx.hasUI) {
						const tab: BrowserTab = category === "all" ? "gguf" : category;
						const picked = await openPirateFaceBrowser(ctx, service, tab);
						await handleBrowserSelection(picked);
						return;
					}
					const results = await service.popular(category, { limit: 15 });
					if (results.length === 0) {
						ctx.ui.notify("No popular models returned from pirateface.co.", "warning");
						return;
					}
					const summary = results
						.map(
							item =>
								`${item.repoId}${item.sizeLabel ? ` (${item.sizeLabel})` : ""}${item.seeders !== undefined ? ` [${item.seeders} seeders]` : ""}`,
						)
						.join("\n");
					ctx.ui.notify(sanitizeTuiText(summary), "info");
					return;
				}

				if (action === "status" || action === "list") {
					const { models, loadedByModelId } = await service.listWithStatus();
					const activeLines = [...activeDownloads.values()].map(
						dl => `⬇ DOWNLOADING ${dl.repoId} [${dl.transport}] — ${dl.lastProgress}`,
					);
					if (models.length === 0 && activeLines.length === 0) {
						ctx.ui.notify(
							`No Pirate Face models installed in ${shortenPath(service.config.modelsDir)}. Try \`/pf search qwen gguf\`.`,
							"info",
						);
						return;
					}
					const lines = [
						...activeLines,
						...models.map(model => formatModelSummaryLine(model, loadedByModelId.get(model.id))),
					];
					ctx.ui.notify(sanitizeTuiText(lines.join("\n")), "info");
					return;
				}

				if (action === "cancel") {
					if (activeDownloads.size === 0) {
						ctx.ui.notify("No active Pirate Face downloads.", "info");
						return;
					}
					if (rest.includes("--all")) {
						const count = activeDownloads.size;
						for (const dl of activeDownloads.values()) {
							dl.controller.abort();
						}
						ctx.ui.notify(`Cancelling ${count} active download(s)...`, "info");
						return;
					}
					const needle = rest.find(arg => !arg.startsWith("-"))?.toLowerCase();
					let chosen: ActiveDownload | undefined;
					if (needle) {
						chosen =
							activeDownloads.get(needle) ??
							[...activeDownloads.values()].find(dl => dl.repoId.toLowerCase().includes(needle));
						if (!chosen) {
							ctx.ui.notify(sanitizeTuiText(`No active download matching "${needle}".`), "warning");
							return;
						}
					} else if (activeDownloads.size === 1) {
						chosen = activeDownloads.values().next().value;
					} else if (ctx.hasUI) {
						const picked = await ctx.ui.select(
							"Select active download to cancel",
							[...activeDownloads.values()].map(dl => ({
								label: dl.repoId,
								description: sanitizeTuiText(`${dl.transport} · ${dl.lastProgress}`),
							})),
						);
						if (!picked) return;
						chosen = activeDownloads.get(picked.toLowerCase());
					} else {
						chosen = activeDownloads.values().next().value;
					}
					if (chosen) {
						chosen.controller.abort();
						ctx.ui.notify(sanitizeTuiText(`Cancelling download for ${chosen.repoId}...`), "info");
					}
					return;
				}

				if (action === "search") {
					let query = rest.join(" ").trim();
					if (!query && ctx.hasUI) {
						query = (await ctx.ui.input("Search pirateface.co models", "e.g. qwen2.5-coder gguf"))?.trim() ?? "";
					}
					if (!query) {
						ctx.ui.notify("Usage: /pf search <query>", "warning");
						return;
					}
					ctx.ui.notify(sanitizeTuiText(`Searching pirateface.co for "${query}"...`), "info");
					const results = await service.search(query, { limit: 25 });
					if (results.length === 0) {
						ctx.ui.notify(sanitizeTuiText(`No torrents found on pirateface.co for "${query}".`), "warning");
						return;
					}

					if (!ctx.hasUI) {
						const summary = results
							.slice(0, 10)
							.map(
								item =>
									`${item.repoId}${item.sizeLabel ? ` (${item.sizeLabel})` : ""}${item.seeders !== undefined ? ` [${item.seeders} seeders]` : ""}`,
							)
							.join("\n");
						ctx.ui.notify(sanitizeTuiText(summary), "info");
						return;
					}

					const pickedRepo = await ctx.ui.select(
						`Pirate Face results for "${sanitizeTuiText(query)}" (select to download)`,
						results.map(item => ({
							label: item.repoId,
							description: sanitizeTuiText(
								[
									item.sizeLabel,
									item.seeders !== undefined ? `${item.seeders} seeders` : undefined,
									item.infohash ? `hash ${item.infohash.slice(0, 10)}` : undefined,
								]
									.filter(Boolean)
									.join(" · "),
							),
						})),
					);
					if (!pickedRepo) return;

					const pickedMeta = results.find(item => item.repoId === pickedRepo);
					const transport = await resolveInteractiveDownloadTransport(ctx, service.config);
					if (!transport) return;
					await startBackgroundDownload({
						target: pickedRepo,
						infohash: pickedMeta?.infohash,
						magnet: pickedMeta?.magnet,
						via: transport.via,
						realDebridApiKey: transport.realDebridApiKey,
					});
					return;
				}

				if (action === "download" || action === "pull") {
					const files: string[] = [];
					let autoLoad = false;
					let noSeed = false;
					let target: string | undefined;
					for (let i = 0; i < rest.length; i++) {
						const arg = rest[i]!;
						if (arg === "--load") {
							autoLoad = true;
						} else if (arg === "--no-seed") {
							noSeed = true;
						} else if (arg === "--file" && rest[i + 1]) {
							files.push(rest[++i]!);
						} else if (!arg.startsWith("-") && !target) {
							target = arg;
						}
					}
					if (!target) {
						ctx.ui.notify(
							"Usage: /pf download <org/model|magnet|infohash> [--file <name>] [--load] [--no-seed]",
							"warning",
						);
						return;
					}

					const transport = await resolveInteractiveDownloadTransport(ctx, service.config);
					if (!transport) return;
					await startBackgroundDownload({
						target,
						files: files.length > 0 ? files : undefined,
						via: transport.via,
						realDebridApiKey: transport.realDebridApiKey,
						load: autoLoad,
						seed: noSeed ? false : undefined,
					});
					return;
				}

				if (action === "load") {
					const useFlag = rest.includes("--use");
					const targetArg = rest.find(arg => !arg.startsWith("-"));
					const model = targetArg
						? await service.store.get(targetArg)
						: await pickInstalledModel(ctx, "Select downloaded model to load");
					if (!model) {
						if (targetArg) {
							ctx.ui.notify(sanitizeTuiText(`Model "${targetArg}" is not downloaded.`), "error");
						}
						return;
					}

					ctx.ui.notify(
						sanitizeTuiText(`Loading ${PROVIDER_ID}/${model.id} (${model.format.toUpperCase()})...`),
						"info",
					);
					const state = await service.runtime.load(model);
					await syncProviderCatalog();
					if (useFlag) {
						await activateAsChatModel(ctx, model.id);
					}
					ctx.ui.notify(
						sanitizeTuiText(
							`Loaded ${PROVIDER_ID}/${model.id} at ${state.baseUrl}${useFlag ? " (active chat model)" : ""}.`,
						),
						"info",
					);
					return;
				}

				if (action === "unload" || action === "stop") {
					if (rest.includes("--all")) {
						const stopped = await service.unloadAll();
						ctx.ui.notify(
							stopped.length > 0
								? sanitizeTuiText(`Unloaded ${stopped.length} model(s): ${stopped.join(", ")}`)
								: "No Pirate Face local models were loaded.",
							"info",
						);
						return;
					}
					let targetId: string | undefined = rest[0];
					if (!targetId && ctx.hasUI) {
						const loaded = await service.runtime.listLoaded();
						if (loaded.length === 0) {
							ctx.ui.notify("No Pirate Face local models are currently loaded.", "info");
							return;
						}
						targetId = await ctx.ui.select(
							"Select loaded model to stop",
							loaded.map(item => ({
								label: item.modelId,
								description: sanitizeTuiText(`${item.format.toUpperCase()} · ${item.baseUrl}`),
							})),
						);
					}
					if (!targetId) return;
					const { modelId, stopped } = await service.unload(targetId);
					ctx.ui.notify(
						sanitizeTuiText(
							stopped ? `Unloaded ${PROVIDER_ID}/${modelId}.` : `${PROVIDER_ID}/${modelId} was not running.`,
						),
						"info",
					);
					return;
				}

				if (action === "role") {
					const role = rest[0]?.toLowerCase();
					if (!role || !ASSIGNABLE_ROLES.includes(role as (typeof ASSIGNABLE_ROLES)[number])) {
						ctx.ui.notify("Usage: /pf role <default|smol|tiny|memory|judge> [model-id]", "warning");
						return;
					}
					const targetModel = rest[1]
						? await service.store.get(rest[1])
						: await pickInstalledModel(ctx, `Select local model for "${role}" role`);
					if (!targetModel) {
						if (rest[1]) ctx.ui.notify(sanitizeTuiText(`Model "${rest[1]}" is not installed.`), "error");
						return;
					}
					await syncProviderCatalog();
					const fullSelector = `${PROVIDER_ID}/${targetModel.id}`;
					if (role === "default") {
						await activateAsChatModel(ctx, targetModel.id);
					}
					settings.setModelRole(role, fullSelector);
					ctx.ui.notify(sanitizeTuiText(`Assigned role "${role}" -> ${fullSelector}.`), "info");
					return;
				}

				if (action === "file") {
					const targetArg = rest[0];
					const model = targetArg
						? await service.store.get(targetArg)
						: await pickInstalledModel(ctx, "Select model to switch quantization file");
					if (!model) return;
					if (model.availableFiles.length <= 1) {
						ctx.ui.notify(
							sanitizeTuiText(`${PROVIDER_ID}/${model.id} has a single entrypoint (${model.entrypointFile}).`),
							"info",
						);
						return;
					}
					const fileChoice =
						rest[1] ??
						(ctx.hasUI
							? await ctx.ui.select(
									`Select active weight file for ${model.id}`,
									model.availableFiles.map(file => ({
										label: file,
										description: file === model.entrypointFile ? "active" : undefined,
									})),
								)
							: undefined);
					if (!fileChoice) return;
					const updated = await service.selectFile(model.id, fileChoice);
					await syncProviderCatalog();
					ctx.ui.notify(
						sanitizeTuiText(
							`Selected ${updated.entrypointFile} (${formatByteSize(updated.sizeBytes)}) for ${PROVIDER_ID}/${updated.id}.`,
						),
						"info",
					);
					return;
				}

				if (action === "seed") {
					const targetArg = rest[0];
					const model = targetArg
						? await service.store.get(targetArg)
						: await pickInstalledModel(ctx, "Select downloaded model to seed to Pirate Face");
					if (!model) return;
					ctx.ui.notify(sanitizeTuiText(`Seeding ${model.repoId} to Pirate Face swarm...`), "info");
					await service.seed(model.id);
					ctx.ui.notify(sanitizeTuiText(`Seeded ${model.repoId} successfully.`), "info");
					return;
				}

				if (action === "remove" || action === "rm" || action === "delete") {
					const targetArg = rest[0];
					const model = targetArg
						? await service.store.get(targetArg)
						: await pickInstalledModel(ctx, "Select downloaded model to delete");
					if (!model) {
						if (targetArg) ctx.ui.notify(sanitizeTuiText(`Model "${targetArg}" is not installed.`), "error");
						return;
					}
					if (ctx.hasUI && !targetArg) {
						const confirmed = await ctx.ui.confirm(
							"Remove local model?",
							`Unload and delete ${PROVIDER_ID}/${model.id} (${shortenPath(model.dir)}) from disk?`,
						);
						if (!confirmed) return;
					}
					await service.remove(model.id);
					await syncProviderCatalog();
					ctx.ui.notify(sanitizeTuiText(`Removed ${PROVIDER_ID}/${model.id}.`), "info");
					return;
				}

				ctx.ui.notify(sanitizeTuiText(`Unknown /pf subcommand "${action}".\n${HELP_TEXT}`), "warning");
			} catch (err) {
				const message = err instanceof Error ? err.message : String(err);
				ctx.ui.notify(sanitizeTuiText(`Pirate Face error: ${message}`), "error");
			}
		},
	};

	pi.registerCommand("pf", commandOptions);
	pi.registerCommand("pirateface", commandOptions);
}
