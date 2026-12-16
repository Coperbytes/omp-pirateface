#!/usr/bin/env bun

import { getPluginSettings, Settings, settings, shortenPath } from "@oh-my-pi/pi-coding-agent";
import { formatByteSize, PLUGIN_PACKAGE_NAME, PROVIDER_ID, resolvePirateFaceConfig } from "./config";
import { detectVpnStatus } from "./network";
import { PirateFaceService } from "./service";
import { createOmpTinyWorkerBridge } from "./tiny-bridge";
import type { PopularCategory } from "./types";

export interface LocalCliIo {
	stdout(text: string): void;
	stderr(text: string): void;
}

const defaultIo: LocalCliIo = {
	stdout(text: string) {
		process.stdout.write(`${text}\n`);
	},
	stderr(text: string) {
		process.stderr.write(`${text}\n`);
	},
};

const CLI_HELP = `Usage: omp local <action> [target] [flags]

Search, BitTorrent-download from pirateface.co, and load local GGUF/ONNX/MLX models.

Actions:
  popular [category]           List popular models from pirateface.co (gguf|spotlights|mlx-onnx|all)
  search <query>               Search pirateface.co model torrents
  download <target>            Download org/model, magnet URI, or infohash via Pirate Face
  list                         List downloaded local models and running state
  status                       Show running local model servers and storage paths
  load <model-id>              Start local server (llama-server for GGUF, OMP worker for ONNX/MLX)
  unload [<model-id>|--all]    Stop running local model server(s)
  role <role> <model-id>       Assign pirateface/<model-id> to default, smol, tiny, memory, or judge
  file <model-id> <filename>   Switch active .gguf quantization file
  seed <model-id>              Seed a downloaded model back to Pirate Face
  remove <model-id>            Unload and delete a downloaded model from disk

Flags:
  --file <filename>            Download only specific file(s) from the repository (repeatable)
  --load                       Immediately load the model after downloading
  --via <torrent|real-debrid>  Download transport (direct BitTorrent or Real-Debrid HTTPS)
  --allow-no-vpn               Bypass requireVpn check for direct BitTorrent downloads
  --no-seed                    Skip the automatic background seed started after this download
  --all                        Unload all running models (with \`unload\`)
  --port <port>                Bind a specific loopback port when loading a GGUF model
  --ctx <tokens>               Context window size (-c) when loading a GGUF model
  --ngl <layers>               GPU layers (-ngl) when loading a GGUF model
  --min-seeders <count>        Filter search results by minimum active seeders
  --limit <count>              Maximum search results to return (default: 20)
  --json                       Emit machine-readable JSON output`;

interface ParsedCliArgs {
	action: string;
	positionals: string[];
	files: string[];
	load: boolean;
	all: boolean;
	json: boolean;
	help: boolean;
	port?: number;
	ctx?: number;
	ngl?: number;
	minSeeders?: number;
	limit?: number;
	via?: "torrent" | "real-debrid";
	allowNoVpn: boolean;
	noSeed: boolean;
}

function parseCliArgv(argv: string[]): ParsedCliArgs {
	const positionals: string[] = [];
	const files: string[] = [];
	let load = false;
	let all = false;
	let json = false;
	let help = false;
	let allowNoVpn = false;
	let noSeed = false;
	let via: "torrent" | "real-debrid" | undefined;
	let port: number | undefined;
	let ctx: number | undefined;
	let ngl: number | undefined;
	let minSeeders: number | undefined;
	let limit: number | undefined;

	for (let i = 0; i < argv.length; i++) {
		const arg = argv[i]!;
		if (arg === "--help" || arg === "-h") {
			help = true;
		} else if (arg === "--json") {
			json = true;
		} else if (arg === "--load") {
			load = true;
		} else if (arg === "--all") {
			all = true;
		} else if (arg === "--allow-no-vpn") {
			allowNoVpn = true;
		} else if (arg === "--no-seed") {
			noSeed = true;
		} else if (arg === "--via" && argv[i + 1] !== undefined) {
			const val = argv[++i]!.toLowerCase();
			if (val === "torrent" || val === "real-debrid") via = val;
		} else if (arg.startsWith("--via=")) {
			const val = arg.slice("--via=".length).toLowerCase();
			if (val === "torrent" || val === "real-debrid") via = val;
		} else if (arg === "--file" && argv[i + 1] !== undefined) {
			files.push(argv[++i]!);
		} else if (arg.startsWith("--file=")) {
			files.push(arg.slice("--file=".length));
		} else if (arg === "--port" && argv[i + 1] !== undefined) {
			port = Number.parseInt(argv[++i]!, 10);
		} else if (arg.startsWith("--port=")) {
			port = Number.parseInt(arg.slice("--port=".length), 10);
		} else if (arg === "--ctx" && argv[i + 1] !== undefined) {
			ctx = Number.parseInt(argv[++i]!, 10);
		} else if (arg.startsWith("--ctx=")) {
			ctx = Number.parseInt(arg.slice("--ctx=".length), 10);
		} else if (arg === "--ngl" && argv[i + 1] !== undefined) {
			ngl = Number.parseInt(argv[++i]!, 10);
		} else if (arg.startsWith("--ngl=")) {
			ngl = Number.parseInt(arg.slice("--ngl=".length), 10);
		} else if (arg === "--min-seeders" && argv[i + 1] !== undefined) {
			minSeeders = Number.parseInt(argv[++i]!, 10);
		} else if (arg.startsWith("--min-seeders=")) {
			minSeeders = Number.parseInt(arg.slice("--min-seeders=".length), 10);
		} else if (arg === "--limit" && argv[i + 1] !== undefined) {
			limit = Number.parseInt(argv[++i]!, 10);
		} else if (arg.startsWith("--limit=")) {
			limit = Number.parseInt(arg.slice("--limit=".length), 10);
		} else {
			positionals.push(arg);
		}
	}

	const action = (positionals[0] ?? "list").toLowerCase();
	return {
		action,
		positionals: positionals.slice(1),
		files,
		load,
		all,
		json,
		help,
		port: port !== undefined && Number.isFinite(port) ? port : undefined,
		ctx: ctx !== undefined && Number.isFinite(ctx) ? ctx : undefined,
		ngl: ngl !== undefined && Number.isFinite(ngl) ? ngl : undefined,
		minSeeders: minSeeders !== undefined && Number.isFinite(minSeeders) ? minSeeders : undefined,
		limit: limit !== undefined && Number.isFinite(limit) ? limit : undefined,
		via,
		allowNoVpn,
		noSeed,
	};
}

/**
 * Execute the Pirate Face local-model CLI (`omp local ...` or standalone `omp-local ...`).
 * Returns POSIX exit code (`0` on success, `1` on error).
 */
export async function runLocalCli(
	argv: string[],
	io: LocalCliIo = defaultIo,
	serviceOverride?: PirateFaceService,
): Promise<number> {
	const parsed = parseCliArgv(argv);
	if (parsed.help || parsed.action === "help") {
		io.stdout(CLI_HELP);
		return 0;
	}

	const service =
		serviceOverride ??
		new PirateFaceService(resolvePirateFaceConfig(await getPluginSettings(PLUGIN_PACKAGE_NAME, process.cwd())), {
			tinyBridge: createOmpTinyWorkerBridge(),
		});

	try {
		switch (parsed.action) {
			case "popular": {
				const rawCategory = parsed.positionals[0]?.toLowerCase();
				const category: PopularCategory =
					rawCategory === "spotlights" ||
					rawCategory === "mlx-onnx" ||
					rawCategory === "all" ||
					rawCategory === "gguf"
						? rawCategory
						: "gguf";
				const results = await service.popular(category, {
					minSeeders: parsed.minSeeders,
					limit: parsed.limit ?? 20,
				});
				if (parsed.json) {
					io.stdout(JSON.stringify(results, null, 2));
					return 0;
				}
				if (results.length === 0) {
					io.stdout(`No popular models found on ${service.config.apiBase} for category "${category}".`);
					return 0;
				}
				for (const item of results) {
					const meta = [
						item.sizeLabel ?? (item.sizeBytes !== undefined ? formatByteSize(item.sizeBytes) : undefined),
						item.seeders !== undefined ? `${item.seeders} seeders` : undefined,
						item.format,
						item.paramLabel,
					]
						.filter(Boolean)
						.join("  ");
					io.stdout(`${item.repoId}${meta ? `  (${meta})` : ""}`);
				}
				return 0;
			}

			case "search": {
				const query = parsed.positionals.join(" ").trim();
				if (!query) {
					io.stderr("Usage: omp local search <query> [--min-seeders N] [--limit N] [--json]");
					return 1;
				}
				const results = await service.search(query, {
					minSeeders: parsed.minSeeders,
					limit: parsed.limit ?? 20,
				});
				if (parsed.json) {
					io.stdout(JSON.stringify(results, null, 2));
					return 0;
				}
				if (results.length === 0) {
					io.stdout(`No torrents found on ${service.config.apiBase} for "${query}".`);
					return 0;
				}
				for (const item of results) {
					const meta = [
						item.sizeLabel ?? (item.sizeBytes !== undefined ? formatByteSize(item.sizeBytes) : undefined),
						item.seeders !== undefined ? `${item.seeders} seeders` : undefined,
						item.infohash ? `hash:${item.infohash.slice(0, 12)}` : undefined,
					]
						.filter(Boolean)
						.join("  ");
					io.stdout(`${item.repoId}${meta ? `  (${meta})` : ""}`);
				}
				return 0;
			}

			case "download":
			case "pull": {
				const target = parsed.positionals[0];
				if (!target) {
					io.stderr(
						"Usage: omp local download <org/model|magnet|infohash> [--file <name>] [--via torrent|real-debrid] [--load] [--json]",
					);
					return 1;
				}
				const effectiveVia =
					parsed.via ?? (service.config.downloadVia === "real-debrid" ? "real-debrid" : "torrent");
				if (effectiveVia === "torrent" && !parsed.json) {
					const vpn = detectVpnStatus();
					if (!vpn.connected) {
						io.stderr(
							"Warning: No active VPN interface detected. Use --via real-debrid for HTTPS downloads without P2P.",
						);
					}
				}
				const { model, loaded } = await service.download(target, {
					files: parsed.files.length > 0 ? parsed.files : undefined,
					via: parsed.via,
					allowNoVpn: parsed.allowNoVpn,
					seed: parsed.noSeed ? false : undefined,
					load: parsed.load,
					loadOptions: {
						port: parsed.port,
						contextSize: parsed.ctx,
						gpuLayers: parsed.ngl,
					},
					onProgress: parsed.json ? undefined : line => io.stderr(line),
				});
				if (parsed.json) {
					io.stdout(JSON.stringify({ model, loaded: loaded ?? null }, null, 2));
				} else {
					io.stdout(
						`Downloaded ${PROVIDER_ID}/${model.id} [${model.format.toUpperCase()}, ${formatByteSize(model.sizeBytes)}] -> ${shortenPath(model.dir)}`,
					);
					if (loaded) {
						io.stdout(`Loaded ${PROVIDER_ID}/${model.id} at ${loaded.baseUrl}`);
					}
				}
				return 0;
			}

			case "list":
			case "status": {
				const { models, loadedByModelId } = await service.listWithStatus();
				if (parsed.json) {
					io.stdout(
						JSON.stringify(
							{
								apiBase: service.config.apiBase,
								modelsDir: service.config.modelsDir,
								models: models.map(model => ({
									...model,
									selector: `${PROVIDER_ID}/${model.id}`,
									loaded: loadedByModelId.get(model.id) ?? null,
								})),
							},
							null,
							2,
						),
					);
					return 0;
				}
				if (parsed.action === "status") {
					io.stdout(`Pirate Face API: ${service.config.apiBase}`);
					io.stdout(`Models directory: ${shortenPath(service.config.modelsDir)}`);
				}
				if (models.length === 0) {
					io.stdout(
						"No Pirate Face local models downloaded yet. Run `omp local search <query>` or `omp local download <org/model>`.",
					);
					return 0;
				}
				for (const model of models) {
					const active = loadedByModelId.get(model.id);
					const runtimeLabel = active
						? active.port > 0
							? `LOADED (${active.baseUrl}, pid ${active.pid})`
							: `LOADED (${active.baseUrl})`
						: "stopped";
					io.stdout(
						`${PROVIDER_ID}/${model.id}  [${model.format.toUpperCase()}  ${formatByteSize(model.sizeBytes)}  ctx:${model.contextWindow}]  ${runtimeLabel}`,
					);
				}
				return 0;
			}

			case "load": {
				const target = parsed.positionals[0];
				if (!target) {
					io.stderr("Usage: omp local load <model-id> [--port N] [--ctx N] [--ngl N] [--json]");
					return 1;
				}
				const { model, state } = await service.load(target, {
					port: parsed.port,
					contextSize: parsed.ctx,
					gpuLayers: parsed.ngl,
					onProgress: parsed.json ? undefined : line => io.stderr(line),
				});
				if (parsed.json) {
					io.stdout(JSON.stringify({ model, loaded: state }, null, 2));
				} else {
					io.stdout(`Loaded ${PROVIDER_ID}/${model.id} at ${state.baseUrl}`);
				}
				return 0;
			}

			case "unload":
			case "stop": {
				if (parsed.all) {
					const stopped = await service.unloadAll();
					if (parsed.json) {
						io.stdout(JSON.stringify({ unloaded: stopped }, null, 2));
					} else if (stopped.length === 0) {
						io.stdout("No Pirate Face local models were loaded.");
					} else {
						io.stdout(`Unloaded ${stopped.length} model(s): ${stopped.join(", ")}`);
					}
					return 0;
				}
				const target = parsed.positionals[0];
				if (!target) {
					io.stderr("Usage: omp local unload <model-id> | omp local unload --all");
					return 1;
				}
				const result = await service.unload(target);
				if (parsed.json) {
					io.stdout(JSON.stringify(result, null, 2));
				} else {
					io.stdout(
						result.stopped
							? `Unloaded ${PROVIDER_ID}/${result.modelId}.`
							: `${PROVIDER_ID}/${result.modelId} was not running.`,
					);
				}
				return 0;
			}

			case "role": {
				const role = parsed.positionals[0]?.toLowerCase();
				const target = parsed.positionals[1];
				const validRoles = ["default", "smol", "tiny", "memory", "judge"];
				if (!role || !validRoles.includes(role) || !target) {
					io.stderr("Usage: omp local role <default|smol|tiny|memory|judge> <model-id>");
					return 1;
				}
				const model = await service.store.get(target);
				if (!model) {
					io.stderr(`Local model "${target}" is not installed.`);
					return 1;
				}
				const selector = `${PROVIDER_ID}/${model.id}`;
				await Settings.init({ cwd: process.cwd() });
				settings.setModelRole(role, selector);
				await settings.flush();
				if (parsed.json) {
					io.stdout(JSON.stringify({ role, model: selector }, null, 2));
				} else {
					io.stdout(`Assigned modelRoles.${role} = ${selector}`);
				}
				return 0;
			}

			case "file": {
				const target = parsed.positionals[0];
				const filename = parsed.positionals[1];
				if (!target || !filename) {
					io.stderr("Usage: omp local file <model-id> <filename.gguf>");
					return 1;
				}
				const updated = await service.selectFile(target, filename);
				if (parsed.json) {
					io.stdout(JSON.stringify(updated, null, 2));
				} else {
					io.stdout(
						`Selected ${updated.entrypointFile} (${formatByteSize(updated.sizeBytes)}) for ${PROVIDER_ID}/${updated.id}.`,
					);
				}
				return 0;
			}

			case "seed": {
				const target = parsed.positionals[0];
				if (!target) {
					io.stderr("Usage: omp local seed <model-id>");
					return 1;
				}
				const seeded = await service.seed(target, {
					onProgress: parsed.json ? undefined : line => io.stderr(line),
				});
				if (parsed.json) {
					io.stdout(JSON.stringify({ seeded: seeded.repoId }, null, 2));
				} else {
					io.stdout(`Seeded ${seeded.repoId} to Pirate Face.`);
				}
				return 0;
			}

			case "remove":
			case "rm":
			case "delete": {
				const target = parsed.positionals[0];
				if (!target) {
					io.stderr("Usage: omp local remove <model-id>");
					return 1;
				}
				const removed = await service.remove(target);
				if (parsed.json) {
					io.stdout(JSON.stringify({ removed: removed.id }, null, 2));
				} else {
					io.stdout(`Removed ${PROVIDER_ID}/${removed.id}.`);
				}
				return 0;
			}

			default: {
				io.stderr(`Unknown action "${parsed.action}". Run \`omp local --help\` for usage.`);
				return 1;
			}
		}
	} catch (err) {
		const message = err instanceof Error ? err.message : String(err);
		if (parsed.json) {
			io.stdout(JSON.stringify({ error: message }, null, 2));
		} else {
			io.stderr(`Error: ${message}`);
		}
		return 1;
	}
}

if (import.meta.main) {
	const exitCode = await runLocalCli(process.argv.slice(2));
	if (exitCode !== 0) process.exit(exitCode);
}
