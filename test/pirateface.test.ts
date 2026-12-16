import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import type { Context } from "@oh-my-pi/pi-ai";
import { buildModel } from "@oh-my-pi/pi-catalog/build";
import type {
	ExtensionAPI,
	ExtensionCommandContext,
	ExtensionCustomFactory,
	ExtensionRows,
	ExtensionTheme,
	ExtensionUiHost,
	KeybindingsManager,
	ProviderConfig,
} from "@oh-my-pi/pi-coding-agent";
import {
	deriveModelIdFromTarget,
	detectVpnStatus,
	downloadFromPirateFace,
	downloadViaRealDebrid,
	fetchPopularPirateFaceModels,
	inspectModelDirectory,
	isValidPirateFaceTarget,
	type LocalBrowserResult,
	LocalModelRuntime,
	LocalModelStore,
	openPirateFaceBrowser,
	PirateFaceService,
	parseHumanSizeToBytes,
	parsePirateFaceHomeResponse,
	parsePirateFaceSearchResponse,
	PROVIDER_ID,
	resolvePirateFaceConfig,
	runLocalCli,
	searchPirateFace,
	type TinyWorkerBridge,
} from "../src";
import piratefaceExtension from "../src/extension";

describe("@oh-my-pi/omp-pirateface", () => {
	let tempRoot: string;

	beforeEach(async () => {
		tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), "omp-pirateface-test-"));
	});

	afterEach(async () => {
		await fs.rm(tempRoot, { recursive: true, force: true });
	});

	describe("search parser and client", () => {
		test("parses HTML /s/<query> search rows with magnets, sizes, and seeders", () => {
			const html = `
				<table>
					<tr>
						<td><a href="/m/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF">bartowski/Qwen2.5-Coder-7B-Instruct-GGUF</a></td>
						<td>4.68 GB</td>
						<td>Seeders: 42</td>
						<td>Leechers: 3</td>
						<td><a href="magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567&amp;dn=bartowski--Qwen2.5-Coder-7B-Instruct-GGUF">magnet</a></td>
					</tr>
					<tr>
						<td><a href="/m/mlx-community/LFM2-1.2B-4bit">mlx-community/LFM2-1.2B-4bit</a></td>
						<td>710 MB</td>
						<td>11 seeders</td>
					</tr>
				</table>
			`;

			const parsed = parsePirateFaceSearchResponse(html, "text/html");
			expect(parsed).toHaveLength(2);
			expect(parsed[0]).toMatchObject({
				repoId: "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF",
				infohash: "0123456789abcdef0123456789abcdef01234567",
				sizeLabel: "4.68 GB",
				seeders: 42,
				leechers: 3,
			});
			expect(parsed[1]).toMatchObject({
				repoId: "mlx-community/LFM2-1.2B-4bit",
				sizeLabel: "710 MB",
				seeders: 11,
			});
		});

		test("filters by minSeeders and merges /api/models/<org>/<repo>/detail metadata", async () => {
			const mockFetch: typeof fetch = (async (input: string | URL | Request) => {
				const url = String(input);
				if (url.endsWith("/api/models/LiquidAI/LFM2-1.2B-ONNX/detail")) {
					return new Response(
						JSON.stringify({
							repoId: "LiquidAI/LFM2-1.2B-ONNX",
							infohash: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
							license: "apache-2.0",
							files: ["config.json", "onnx/model_q4.onnx"],
						}),
						{ status: 200, headers: { "content-type": "application/json" } },
					);
				}
				return new Response(
					`LiquidAI/LFM2-1.2B-ONNX | 680 MB | 19 seeders\nstale/unseeded-model | 2.1 GB | 0 seeders`,
					{ status: 200, headers: { "content-type": "text/plain" } },
				);
			}) as typeof fetch;

			const results = await searchPirateFace("LiquidAI/LFM2-1.2B-ONNX", {
				apiBase: "https://pirateface.example",
				minSeeders: 5,
				fetchImpl: mockFetch,
			});

			expect(results).toHaveLength(1);
			expect(results[0]).toMatchObject({
				repoId: "LiquidAI/LFM2-1.2B-ONNX",
				infohash: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
				seeders: 19,
				license: "apache-2.0",
				files: ["config.json", "onnx/model_q4.onnx"],
			});
			expect(parseHumanSizeToBytes("4.5 GiB")).toBe(Math.round(4.5 * 1024 ** 3));
		});
	});

	describe("target validation & pf CLI downloader", () => {
		test("validates targets and blocks flag injection", () => {
			expect(isValidPirateFaceTarget("bartowski/Qwen2.5-Coder-7B-Instruct-GGUF")).toBe(true);
			expect(isValidPirateFaceTarget("0123456789abcdef0123456789abcdef01234567")).toBe(true);
			expect(isValidPirateFaceTarget("magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567")).toBe(true);
			expect(isValidPirateFaceTarget("--help")).toBe(false);
			expect(isValidPirateFaceTarget("-rf")).toBe(false);
			expect(isValidPirateFaceTarget("bad target with spaces")).toBe(false);
			expect(deriveModelIdFromTarget("bartowski/Qwen2.5-Coder-7B")).toBe("bartowski--qwen2.5-coder-7b");
		});

		test("invokes pf download with --local-dir, --file, and PF_API env", async () => {
			const fakePf = path.join(tempRoot, "fake-pf");
			await Bun.write(fakePf, "#!/bin/sh\nexit 0\n");
			const destDir = path.join(tempRoot, "downloaded");
			const config = resolvePirateFaceConfig({
				apiBase: "https://pirateface.co",
				dataDir: tempRoot,
				hfFirst: true,
			});

			let capturedCmd: string[] = [];
			let capturedEnv: Record<string, string | undefined> = {};
			const progressLines: string[] = [];

			await downloadFromPirateFace("bartowski/Qwen2.5-7B-GGUF", destDir, config, {
				pfBinOverride: fakePf,
				files: ["Qwen2.5-7B-Q4_K_M.gguf"],
				onProgress: line => progressLines.push(line),
				runner: async (cmd, opts) => {
					capturedCmd = cmd;
					capturedEnv = opts?.env ?? {};
					opts?.onLine?.("100% verified SHA-256");
					return { exitCode: 0, stdout: "ok", stderr: "" };
				},
			});

			expect(capturedCmd).toEqual([
				fakePf,
				"download",
				"bartowski/Qwen2.5-7B-GGUF",
				"--local-dir",
				destDir,
				"--file",
				"Qwen2.5-7B-Q4_K_M.gguf",
			]);
			expect(capturedEnv.PF_API).toBe("https://pirateface.co");
			expect(capturedEnv.PF_HF_FIRST).toBe("1");
			expect(progressLines.some(line => line.includes("verified SHA-256"))).toBe(true);
		});
	});

	describe("artifact inspection & LocalModelStore", () => {
		test("detects multi-quant and split-shard GGUF, ONNX, and MLX directories", async () => {
			// 1. GGUF with split shards + mmproj exclusion
			const ggufDir = path.join(tempRoot, "gguf-repo");
			await Bun.write(path.join(ggufDir, "mmproj-model-f16.gguf"), new Uint8Array(128));
			await Bun.write(path.join(ggufDir, "Model-Q4_K_M.gguf"), new Uint8Array(1000));
			await Bun.write(path.join(ggufDir, "Model-Q8_0-00001-of-00002.gguf"), new Uint8Array(1500));
			await Bun.write(path.join(ggufDir, "Model-Q8_0-00002-of-00002.gguf"), new Uint8Array(1500));

			const ggufInspected = await inspectModelDirectory(ggufDir, 32768, "Model-Q8_0-00001-of-00002.gguf");
			expect(ggufInspected.format).toBe("gguf");
			expect(ggufInspected.availableFiles).toEqual(["Model-Q4_K_M.gguf", "Model-Q8_0-00001-of-00002.gguf"]);
			expect(ggufInspected.entrypointFile).toBe("Model-Q8_0-00001-of-00002.gguf");
			expect(ggufInspected.sizeBytes).toBe(3000);

			// 2. ONNX directory
			const onnxDir = path.join(tempRoot, "onnx-repo");
			await Bun.write(path.join(onnxDir, "config.json"), JSON.stringify({ max_position_embeddings: 16384 }));
			await Bun.write(path.join(onnxDir, "onnx", "model_q4.onnx"), new Uint8Array(2048));
			const onnxInspected = await inspectModelDirectory(onnxDir);
			expect(onnxInspected.format).toBe("onnx");
			expect(onnxInspected.contextWindow).toBe(16384);

			// 3. MLX directory
			const mlxDir = path.join(tempRoot, "mlx-repo");
			await Bun.write(path.join(mlxDir, "config.json"), JSON.stringify({ max_position_embeddings: 65536 }));
			await Bun.write(path.join(mlxDir, "model.safetensors"), new Uint8Array(4096));
			const mlxInspected = await inspectModelDirectory(mlxDir);
			expect(mlxInspected.format).toBe("mlx");
			expect(mlxInspected.contextWindow).toBe(65536);

			// Store persistence + switching quantizations + removal
			const config = resolvePirateFaceConfig({ dataDir: tempRoot });
			const managedDir = config.modelsDir;
			const managedRepoDir = path.join(managedDir, "test--gguf");
			await Bun.write(path.join(managedRepoDir, "A-Q4.gguf"), new Uint8Array(500));
			await Bun.write(path.join(managedRepoDir, "B-Q8.gguf"), new Uint8Array(900));

			const store = new LocalModelStore(config);
			const registered = await store.registerDirectory({
				repoId: "test/gguf",
				dir: managedRepoDir,
			});
			expect(registered.entrypointFile).toBe("A-Q4.gguf");

			const switched = await store.selectEntrypointFile("pirateface/test--gguf", "B-Q8.gguf");
			expect(switched.entrypointFile).toBe("B-Q8.gguf");
			expect(switched.sizeBytes).toBe(900);

			await store.remove("test/gguf");
			expect(await store.list()).toHaveLength(0);
			expect(await Bun.file(path.join(managedRepoDir, "A-Q4.gguf")).exists()).toBe(false);
		});
	});

	describe("LocalModelRuntime, CLI, and OMP extension streaming", () => {
		test("loads GGUF via llama-server and ONNX/MLX via OMP TinyWorkerBridge, and streams responses", async () => {
			// Spin up an ephemeral HTTP server simulating llama-server (/health + /v1/chat/completions SSE)
			const mockLlamaHttp = Bun.serve({
				hostname: "127.0.0.1",
				port: 0,
				async fetch(req) {
					const url = new URL(req.url);
					if (url.pathname === "/health") {
						return Response.json({ status: "ok" });
					}
					if (url.pathname === "/v1/chat/completions") {
						const sse = [
							`data: ${JSON.stringify({
								id: "chatcmpl-1",
								object: "chat.completion.chunk",
								choices: [
									{ index: 0, delta: { role: "assistant", content: "Ahoy from GGUF!" }, finish_reason: null },
								],
							})}\n\n`,
							`data: ${JSON.stringify({
								id: "chatcmpl-1",
								object: "chat.completion.chunk",
								choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
								usage: { prompt_tokens: 8, completion_tokens: 4, total_tokens: 12 },
							})}\n\n`,
							"data: [DONE]\n\n",
						].join("");
						return new Response(sse, {
							status: 200,
							headers: { "content-type": "text/event-stream" },
						});
					}
					return new Response("not found", { status: 404 });
				},
			});

			try {
				const fakePf = path.join(tempRoot, "fake-pf");
				await Bun.write(fakePf, "#!/bin/sh\nexit 0\n");

				const config = resolvePirateFaceConfig({
					dataDir: tempRoot,
					pfBin: fakePf,
					llamaServerBin: "/usr/bin/fake-llama-server",
				});

				const loadedTinyDirs: string[] = [];
				const tinyBridge: TinyWorkerBridge = {
					async loadDirectory({ modelKey, dir, backend }) {
						loadedTinyDirs.push(`${backend}:${modelKey}:${dir}`);
					},
					async chatDirectory({ backend, messages }) {
						const last = messages[messages.length - 1]?.content ?? "";
						return `Tiny ${backend} reply to: ${last}`;
					},
				};

				const service = new PirateFaceService(config, {
					tinyBridge,
					resolveLlamaServerBin: () => "/usr/bin/fake-llama-server",
					spawnServerProcess: async () => ({ pid: process.pid }),
					runner: async cmd => {
						const target = cmd[2]!;
						const localDirIdx = cmd.indexOf("--local-dir");
						const outDir = cmd[localDirIdx + 1]!;
						if (target.includes("ONNX")) {
							await Bun.write(
								path.join(outDir, "config.json"),
								JSON.stringify({ max_position_embeddings: 8192 }),
							);
							await Bun.write(path.join(outDir, "model.onnx"), new Uint8Array(1024));
						} else {
							await Bun.write(path.join(outDir, "coder-q4.gguf"), new Uint8Array(2048));
						}
						return { exitCode: 0, stdout: "downloaded", stderr: "" };
					},
				});

				// Test CLI download + load for both GGUF and ONNX
				const cliOut: string[] = [];
				const cliErr: string[] = [];
				const io = {
					stdout: (line: string) => cliOut.push(line),
					stderr: (line: string) => cliErr.push(line),
				};

				expect(
					await runLocalCli(
						["download", "bartowski/Coder-GGUF", "--load", "--port", String(mockLlamaHttp.port)],
						io,
						service,
					),
				).toBe(0);

				expect(await runLocalCli(["download", "LiquidAI/Tiny-ONNX", "--load"], io, service)).toBe(0);
				expect(loadedTinyDirs).toHaveLength(1);
				expect(loadedTinyDirs[0]).toStartWith("onnx:liquidai--tiny-onnx:");

				cliOut.length = 0;
				expect(await runLocalCli(["list", "--json"], io, service)).toBe(0);
				const listPayload = JSON.parse(cliOut.join("\n")) as {
					models: Array<{ id: string; format: string; loaded: { baseUrl: string } | null }>;
				};
				expect(listPayload.models).toHaveLength(2);
				expect(listPayload.models.find(m => m.id === "bartowski--coder-gguf")?.loaded?.baseUrl).toBe(
					`http://127.0.0.1:${mockLlamaHttp.port}/v1`,
				);

				// Test OMP Extension provider registration & streamSimple for both GGUF and ONNX
				const prevDirEnv = Bun.env.OMP_PIRATEFACE_DIR;
				Bun.env.OMP_PIRATEFACE_DIR = tempRoot;
				let registeredProvider: { name: string; config: ProviderConfig } | undefined;
				const registeredCommands = new Map<string, Parameters<ExtensionAPI["registerCommand"]>[1]>();

				const fakePi = {
					on() {},
					registerProvider(name: string, providerConfig: ProviderConfig) {
						registeredProvider = { name, config: providerConfig };
					},
					registerCommand(name: string, options: Parameters<ExtensionAPI["registerCommand"]>[1]) {
						registeredCommands.set(name, options);
					},
					setModel: async () => true,
				} as unknown as ExtensionAPI;

				try {
					await piratefaceExtension(fakePi);
				} finally {
					if (prevDirEnv === undefined) delete Bun.env.OMP_PIRATEFACE_DIR;
					else Bun.env.OMP_PIRATEFACE_DIR = prevDirEnv;
				}

				expect(registeredProvider?.name).toBe(PROVIDER_ID);
				expect(registeredProvider?.config.models?.map(m => m.id)).toEqual([
					"bartowski--coder-gguf",
					"liquidai--tiny-onnx",
				]);
				expect(registeredCommands.has("pf")).toBe(true);
				expect(registeredCommands.has("pirateface")).toBe(true);

				// Stream through GGUF model (hits mockLlamaHttp)
				const ggufModelSpec = registeredProvider!.config.models!.find(m => m.id === "bartowski--coder-gguf")!;
				const ggufModel = buildModel({
					id: ggufModelSpec.id,
					name: ggufModelSpec.name,
					api: registeredProvider!.config.api!,
					provider: PROVIDER_ID,
					baseUrl: registeredProvider!.config.baseUrl!,
					reasoning: false,
					input: ["text"],
					cost: ggufModelSpec.cost,
					contextWindow: ggufModelSpec.contextWindow,
					maxTokens: ggufModelSpec.maxTokens,
				});
				const context: Context = {
					messages: [{ role: "user", content: "Hello local GGUF!", timestamp: Date.now() }],
				};
				const stream = registeredProvider!.config.streamSimple!(ggufModel, context);
				const finalMsg = await stream.result();
				expect(finalMsg.errorMessage).toBeUndefined();
				expect(finalMsg.provider).toBe(PROVIDER_ID);
				expect(finalMsg.model).toBe("bartowski--coder-gguf");
				expect(finalMsg.content).toEqual([{ type: "text", text: "Ahoy from GGUF!" }]);

				// Unload without killing our own test runner PID: overwrite state pid to 0 first
				await Bun.write(
					path.join(config.runDir, "bartowski--coder-gguf.json"),
					JSON.stringify({
						modelId: "bartowski--coder-gguf",
						repoId: "bartowski/Coder-GGUF",
						format: "gguf",
						pid: 0,
						port: mockLlamaHttp.port,
						baseUrl: `http://127.0.0.1:${mockLlamaHttp.port}/v1`,
						entrypointFile: "coder-q4.gguf",
						contextSize: 32768,
						logPath: path.join(config.runDir, "bartowski--coder-gguf.log"),
						startedAt: Date.now(),
					}),
				);
				const runtime = new LocalModelRuntime(config);
				expect(await runtime.unload("bartowski--coder-gguf")).toBe(true);
				expect(await runtime.unload("liquidai--tiny-onnx")).toBe(true);
			} finally {
				mockLlamaHttp.stop(true);
			}
		});
	});

	describe("popular models client, CLI, and TUI browser", () => {
		const sampleHomePayload = JSON.stringify({
			spotlights: [
				{
					repoId: "Qwen/Qwen4-35B-A3B",
					infohash: "085314b1060beaae0dd4d64e3fbbe374e13be638",
					license: "apache-2.0",
					seeders: 306,
					sizeBytes: 113675731822,
				},
			],
			makers: [
				{
					id: "ferrariedhgs/Qwen-ICE-9B",
					format: "GGUF",
					paramLabel: "9B",
					task: "text-generation",
					license: "apache-2.0",
					sizeBytes: 5831992608,
					sizeLabel: "5.4 GiB",
					seed: 5,
					leech: 0,
				},
			],
			creator: {
				author: "Qwen",
				models: [{ repoId: "Qwen/Qwen3.8-27B", seeders: 64 }],
			},
		});

		test("parses /api/home and fetches popular models across categories", async () => {
			const parsedHome = parsePirateFaceHomeResponse(sampleHomePayload);
			expect(parsedHome.map(item => item.repoId)).toEqual([
				"Qwen/Qwen4-35B-A3B",
				"ferrariedhgs/Qwen-ICE-9B",
				"Qwen/Qwen3.8-27B",
			]);
			expect(parsedHome[1]).toMatchObject({
				format: "GGUF",
				paramLabel: "9B",
				seeders: 5,
				leechers: 0,
			});

			const mockFetch: typeof fetch = (async (input: string | URL | Request) => {
				const url = String(input);
				if (url.endsWith("/api/home")) {
					return new Response(sampleHomePayload, { status: 200, headers: { "content-type": "application/json" } });
				}
				if (url.endsWith("/s/gguf")) {
					return new Response(
						"unsloth/Qwen3.8-27B-GGUF  24 GiB  46 seeds  magnet:?xt=urn:btih:064225dc27e525357d81e59cc8a90e5971b582c8",
						{ status: 200, headers: { "content-type": "text/plain" } },
					);
				}
				if (url.endsWith("/s/mlx")) {
					return new Response("mlx-community/Qwen4-35B-A3B-oQ4e-mtp  33 GiB  135 seeds", { status: 200 });
				}
				if (url.endsWith("/s/onnx")) {
					return new Response("LiquidAI/LFM2.5-230M-ONNX  214 MiB  22 seeds", { status: 200 });
				}
				return new Response("not found", { status: 404 });
			}) as typeof fetch;

			const gguf = await fetchPopularPirateFaceModels({
				category: "gguf",
				apiBase: "https://pirateface.example",
				fetchImpl: mockFetch,
			});
			expect(gguf.map(item => item.repoId)).toEqual(["unsloth/Qwen3.8-27B-GGUF", "ferrariedhgs/Qwen-ICE-9B"]);

			const spotlights = await fetchPopularPirateFaceModels({
				category: "spotlights",
				apiBase: "https://pirateface.example",
				fetchImpl: mockFetch,
			});
			expect(spotlights[0]?.repoId).toBe("Qwen/Qwen4-35B-A3B");
			expect(spotlights[0]?.seeders).toBe(306);

			const mlxOnnx = await fetchPopularPirateFaceModels({
				category: "mlx-onnx",
				apiBase: "https://pirateface.example",
				fetchImpl: mockFetch,
			});
			expect(mlxOnnx.map(item => item.repoId)).toEqual([
				"mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
				"LiquidAI/LFM2.5-230M-ONNX",
			]);

			const all = await fetchPopularPirateFaceModels({
				category: "all",
				apiBase: "https://pirateface.example",
				fetchImpl: mockFetch,
			});
			expect(all.length).toBeGreaterThanOrEqual(5);
			expect(all[0]?.seeders).toBe(306);

			// CLI popular spotlights --json
			const config = resolvePirateFaceConfig({ dataDir: tempRoot, apiBase: "https://pirateface.example" });
			const service = new PirateFaceService(config, { fetchImpl: mockFetch });
			const cliOut: string[] = [];
			const code = await runLocalCli(
				["popular", "spotlights", "--json"],
				{ stdout: line => cliOut.push(line), stderr: () => {} },
				service,
			);
			expect(code).toBe(0);
			const jsonItems = JSON.parse(cliOut.join("\n")) as Array<{ repoId: string }>;
			expect(jsonItems[0]?.repoId).toBe("Qwen/Qwen4-35B-A3B");
		});

		test("openPirateFaceBrowser renders popular list, switches tabs, searches, selects, and closes", async () => {
			const mockFetch: typeof fetch = (async (input: string | URL | Request) => {
				const url = String(input);
				if (url.endsWith("/api/home")) {
					return new Response(sampleHomePayload, { status: 200, headers: { "content-type": "application/json" } });
				}
				if (url.endsWith("/s/gguf")) {
					return new Response(
						[
							"unsloth/Qwen3.8-27B-GGUF  24 GiB  46 seeds",
							"bartowski/Llama-3.3-70B-Instruct-GGUF  42 GiB  25 seeds",
						].join("\n"),
						{ status: 200 },
					);
				}
				if (url.endsWith("/s/qwen")) {
					return new Response("Qwen/Qwen2.5-Coder-7B-Instruct-GGUF  4.7 GiB  88 seeds", { status: 200 });
				}
				return new Response("", { status: 200 });
			}) as typeof fetch;

			const config = resolvePirateFaceConfig({ dataDir: tempRoot, apiBase: "https://pirateface.example" });
			const service = new PirateFaceService(config, { fetchImpl: mockFetch });

			const fakeTheme = {
				fg: (_color: string, text: string) => text,
				bold: (text: string) => text,
				inverse: (text: string) => `[${text}]`,
			} as unknown as ExtensionTheme;

			const driveBrowser = async (
				script: (view: ExtensionRows, rendered: () => string[]) => Promise<void> | void,
			): Promise<LocalBrowserResult> => {
				let renderCount = 0;
				const { promise: renderedTick, resolve: notifyRender } = Promise.withResolvers<void>();
				let firstRenderSettled = false;
				const fakeUi: ExtensionUiHost = {
					requestRender() {
						renderCount++;
						if (!firstRenderSettled && renderCount >= 2) {
							firstRenderSettled = true;
							notifyRender();
						}
					},
					size: () => ({ columns: 100, rows: 24 }),
					suspend: async run => run(),
				};

				const fakeCtx = {
					hasUI: true,
					ui: {
						async custom<T>(factory: ExtensionCustomFactory<T>): Promise<T> {
							const { promise, resolve } = Promise.withResolvers<T>();
							const view = (await factory(
								fakeUi,
								fakeTheme,
								{} as KeybindingsManager,
								resolve,
							)) as ExtensionRows;
							await renderedTick;
							await script(view, () => [...view.render(100)]);
							view.dispose?.();
							return promise;
						},
					},
				} as unknown as ExtensionCommandContext;

				return openPirateFaceBrowser(fakeCtx, service, "gguf");
			};

			// 1. Navigate down, switch tab, search inline, and select with Enter
			const selected = await driveBrowser(async (view, getLines) => {
				const initial = getLines().join("\n");
				expect(initial).toContain("Pirate Face Local Models");
				expect(initial).toContain("unsloth/Qwen3.8-27B-GGUF");
				expect(initial).toContain("46 seeds");

				// Move down to second row
				view.handleInput?.("\x1b[B");
				expect(getLines().join("\n")).toContain("2/3");

				// Tab to Spotlights
				view.handleInput?.("\t");
				await Bun.sleep(20);
				expect(getLines().join("\n")).toContain("Qwen/Qwen4-35B-A3B");

				// Inline `/` search for "qwen"
				view.handleInput?.("/");
				for (const ch of "qwen") view.handleInput?.(ch);
				view.handleInput?.("\r");
				await Bun.sleep(20);
				expect(getLines().join("\n")).toContain("Qwen/Qwen2.5-Coder-7B-Instruct-GGUF");

				// Select with Enter
				view.handleInput?.("\r");
			});
			expect(selected).toMatchObject({
				kind: "remote",
				item: { repoId: "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", seeders: 88 },
			});

			// 2. Escape closes browser with undefined
			const cancelled = await driveBrowser(view => {
				view.handleInput?.("\x1b");
			});
			expect(cancelled).toBeUndefined();
		});
	});

	describe("VPN detection, HF token isolation, and Real-Debrid HTTPS downloader", () => {
		test("detects active VPN interfaces and ignores loopback/standard Ethernet", () => {
			const noVpn = detectVpnStatus({
				lo: [
					{
						address: "127.0.0.1",
						netmask: "255.0.0.0",
						family: "IPv4",
						mac: "00:00:00:00:00:00",
						internal: true,
						cidr: "127.0.0.1/8",
					},
				],
				eth0: [
					{
						address: "192.168.1.50",
						netmask: "255.255.255.0",
						family: "IPv4",
						mac: "aa:bb:cc:dd:ee:ff",
						internal: false,
						cidr: "192.168.1.50/24",
					},
				],
			});
			expect(noVpn).toEqual({ connected: false, interfaces: [] });

			const withVpn = detectVpnStatus({
				eth0: [
					{
						address: "192.168.1.50",
						netmask: "255.255.255.0",
						family: "IPv4",
						mac: "aa:bb:cc:dd:ee:ff",
						internal: false,
						cidr: "192.168.1.50/24",
					},
				],
				tun0: [
					{
						address: "10.8.0.2",
						netmask: "255.255.255.0",
						family: "IPv4",
						mac: "00:00:00:00:00:00",
						internal: false,
						cidr: "10.8.0.2/24",
					},
				],
				wg0: [
					{
						address: "10.66.66.2",
						netmask: "255.255.255.255",
						family: "IPv4",
						mac: "00:00:00:00:00:00",
						internal: false,
						cidr: "10.66.66.2/32",
					},
				],
			});
			expect(withVpn).toEqual({ connected: true, interfaces: ["tun0", "wg0"] });
		});

		test("downloadFromPirateFace isolates HF_HOME and disables implicit host HF tokens", async () => {
			const fakePf = path.join(tempRoot, "fake-pf");
			await Bun.write(fakePf, "#!/bin/sh\nexit 0\n");
			const config = resolvePirateFaceConfig({ dataDir: tempRoot });
			let capturedEnv: Record<string, string | undefined> = {};

			await downloadFromPirateFace(
				"OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF",
				path.join(tempRoot, "out"),
				config,
				{
					pfBinOverride: fakePf,
					runner: async (_cmd, opts) => {
						capturedEnv = opts?.env ?? {};
						return { exitCode: 0, stdout: "", stderr: "" };
					},
				},
			);

			expect(capturedEnv.HF_HOME).toBe(path.join(tempRoot, "hf-home"));
			expect(capturedEnv.HF_HUB_DISABLE_IMPLICIT_TOKEN).toBe("1");
			expect(capturedEnv.HF_TOKEN).toBeUndefined();
			expect(capturedEnv.HUGGING_FACE_HUB_TOKEN).toBeUndefined();
		});

		test("downloadViaRealDebrid submits magnet, selects files, unrestricts, and downloads via HTTPS", async () => {
			const destDir = path.join(tempRoot, "rd-out");
			let infoCalls = 0;
			const mockRdFetch: typeof fetch = (async (input: string | URL | Request, init?: RequestInit) => {
				const url = String(input);
				if (url.endsWith("/torrents/addMagnet")) {
					expect(new Headers(init?.headers).get("Authorization")).toBe("Bearer rd-secret-token");
					return Response.json({ id: "torrent-123" });
				}
				if (url.endsWith("/torrents/info/torrent-123")) {
					infoCalls++;
					if (infoCalls === 1) {
						return Response.json({
							id: "torrent-123",
							status: "waiting_files_selection",
							files: [{ id: 1, path: "/Model-Q4_K_M.gguf", bytes: 16, selected: 0 }],
						});
					}
					if (infoCalls === 2) {
						return Response.json({
							id: "torrent-123",
							status: "downloading",
							progress: 50,
						});
					}
					return Response.json({
						id: "torrent-123",
						status: "downloaded",
						progress: 100,
						links: ["https://real-debrid.com/d/restricted-1"],
					});
				}
				if (url.endsWith("/torrents/selectFiles/torrent-123")) {
					return new Response(null, { status: 204 });
				}
				if (url.endsWith("/unrestrict/link")) {
					return Response.json({
						filename: "Model-Q4_K_M.gguf",
						filesize: 16,
						download: "https://cdn.real-debrid.example/Model-Q4_K_M.gguf",
					});
				}
				if (url === "https://cdn.real-debrid.example/Model-Q4_K_M.gguf") {
					return new Response(new Uint8Array([71, 71, 85, 70, 1, 2, 3, 4]), { status: 200 });
				}
				return new Response("not found", { status: 404 });
			}) as typeof fetch;

			await downloadViaRealDebrid("0123456789abcdef0123456789abcdef01234567", destDir, {
				apiKey: "rd-secret-token",
				fetchImpl: mockRdFetch,
				pollIntervalMs: 1,
			});

			const savedBytes = new Uint8Array(await Bun.file(path.join(destDir, "Model-Q4_K_M.gguf")).arrayBuffer());
			expect(Array.from(savedBytes)).toEqual([71, 71, 85, 70, 1, 2, 3, 4]);

			// Also verify service.download({ via: "real-debrid" }) registers the repoId properly
			const config = resolvePirateFaceConfig({
				dataDir: tempRoot,
				realDebridApiKey: "rd-secret-token",
				requireVpn: true,
			});
			const service = new PirateFaceService(config, {
				fetchImpl: (async (input: string | URL | Request, init?: RequestInit) => {
					const url = String(input);
					if (url.includes("/s/")) {
						return new Response(
							"OpenUncensored/Qwen4-GGUF  24 GiB  15 seeds  magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567",
							{ status: 200 },
						);
					}
					infoCalls = 0;
					return mockRdFetch(input, init);
				}) as typeof fetch,
			});

			// Reset infoCalls inside mockRdFetch cleanly by wrapping
			let rdInfoCount = 0;
			const rdService = new PirateFaceService(config, {
				fetchImpl: (async (input: string | URL | Request, init?: RequestInit) => {
					const url = String(input);
					if (url.endsWith("/torrents/info/torrent-123")) {
						rdInfoCount++;
						return Response.json(
							rdInfoCount === 1
								? {
										id: "torrent-123",
										status: "waiting_files_selection",
										files: [{ id: 1, path: "/Qwen4-Q4_K_M.gguf", bytes: 8, selected: 0 }],
									}
								: {
										id: "torrent-123",
										status: "downloaded",
										progress: 100,
										links: ["https://real-debrid.com/d/restricted-1"],
									},
						);
					}
					if (url.endsWith("/unrestrict/link")) {
						return Response.json({
							filename: "Qwen4-Q4_K_M.gguf",
							filesize: 8,
							download: "https://cdn.real-debrid.example/Model-Q4_K_M.gguf",
						});
					}
					return mockRdFetch(input, init);
				}) as typeof fetch,
			});

			const { model } = await rdService.download("OpenUncensored/Qwen4-GGUF", {
				via: "real-debrid",
				magnet: "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567",
			});
			expect(model.repoId).toBe("OpenUncensored/Qwen4-GGUF");
			expect(model.format).toBe("gguf");
			expect(model.entrypointFile).toBe("Qwen4-Q4_K_M.gguf");
			void service;

			// Verify requireVpn blocks torrent download when no VPN interface is present
			if (!detectVpnStatus().connected) {
				await expect(rdService.download("OpenUncensored/Qwen4-GGUF", { via: "torrent" })).rejects.toThrow(
					/No active VPN interface detected/,
				);
			}
		});

		test("background /pf download updates status bar and /pf cancel + session_shutdown abort it cleanly", async () => {
			// Create a slow `pf` script that exits cleanly when killed by AbortController
			const slowPf = path.join(tempRoot, "slow-pf");
			await Bun.write(slowPf, `#!/usr/bin/env bun\nconsole.log("Downloading 10%");\nawait Bun.sleep(30_000);\n`);
			await fs.chmod(slowPf, 0o755);

			const prevDir = Bun.env.OMP_PIRATEFACE_DIR;
			const prevPf = Bun.env.OMP_PF_BIN;
			const prevVia = Bun.env.OMP_PIRATEFACE_DOWNLOAD_VIA;
			Bun.env.OMP_PIRATEFACE_DIR = tempRoot;
			Bun.env.OMP_PF_BIN = slowPf;
			Bun.env.OMP_PIRATEFACE_DOWNLOAD_VIA = "torrent";

			const statuses: Array<{ key: string; text: string | undefined }> = [];
			const notifications: Array<{ msg: string; level?: string }> = [];
			const commands = new Map<string, Parameters<ExtensionAPI["registerCommand"]>[1]>();
			let shutdownHandler: (() => void) | undefined;

			const fakePi = {
				on(event: string, handler: () => void) {
					if (event === "session_shutdown") shutdownHandler = handler;
				},
				registerProvider() {},
				registerCommand(name: string, options: Parameters<ExtensionAPI["registerCommand"]>[1]) {
					commands.set(name, options);
				},
				setModel: async () => true,
			} as unknown as ExtensionAPI;

			try {
				await piratefaceExtension(fakePi);
				const pfCmd = commands.get("pf")!;
				expect(pfCmd).toBeDefined();
				expect(shutdownHandler).toBeDefined();

				const fakeCmdCtx = {
					hasUI: true,
					ui: {
						notify(msg: string, level?: string) {
							notifications.push({ msg, level });
						},
						setStatus(key: string, text: string | undefined) {
							statuses.push({ key, text });
						},
						select: async () => undefined,
						confirm: async () => false,
						input: async () => undefined,
					},
					modelRegistry: { find: () => undefined },
				} as unknown as ExtensionCommandContext;

				// 1. Start download in background (returns immediately without blocking)
				await pfCmd.handler("download org/slow-model", fakeCmdCtx);
				await Bun.sleep(80);
				expect(statuses.some(s => s.key === "pirateface-download" && s.text?.includes("org/slow-model"))).toBe(
					true,
				);

				// 2. Cancel via `/pf cancel`
				await pfCmd.handler("cancel", fakeCmdCtx);
				await Bun.sleep(100);
				expect(statuses[statuses.length - 1]).toEqual({ key: "pirateface-download", text: undefined });
				expect(notifications.some(n => n.msg.includes("Cancelled download for org/slow-model"))).toBe(true);

				// 3. Start another background download and verify session_shutdown aborts it
				await pfCmd.handler("download org/slow-model-2", fakeCmdCtx);
				await Bun.sleep(80);
				shutdownHandler?.();
				await Bun.sleep(100);
				expect(statuses[statuses.length - 1]).toEqual({ key: "pirateface-download", text: undefined });
			} finally {
				if (prevDir === undefined) delete Bun.env.OMP_PIRATEFACE_DIR;
				else Bun.env.OMP_PIRATEFACE_DIR = prevDir;
				if (prevPf === undefined) delete Bun.env.OMP_PF_BIN;
				else Bun.env.OMP_PF_BIN = prevPf;
				if (prevVia === undefined) delete Bun.env.OMP_PIRATEFACE_DOWNLOAD_VIA;
				else Bun.env.OMP_PIRATEFACE_DOWNLOAD_VIA = prevVia;
			}
		});
	});

	describe("auto-seed after download", () => {
		/** Offline fetch stub: keeps magnet resolution from touching the network in tests. */
		const offlineFetch: typeof fetch = (async (input: string | URL | Request) =>
			new Response("not found", { status: 404 })) as typeof fetch;

		/** Fake `pf` that writes a GGUF payload on `download` and varies the `seed` branch behavior. */
		async function writeFakePf(
			fakePfPath: string,
			seedMode: "instant" | "hold" | "fail",
			markerPath?: string,
		): Promise<string> {
			const seedBranch =
				seedMode === "hold"
					? `echo "seed holding"\n      [ -n "${markerPath ?? ""}" ] && echo started > "${markerPath}"\n      sleep 5\n      ;;`
					: seedMode === "fail"
						? `echo "seed boom" >&2\n      exit 3\n      ;;`
					: `echo "seed instant done"\n      ;;`;
			await Bun.write(
				fakePfPath,
				`#!/bin/sh\ncase "$1" in\n  download)\n    dir=""\n    prev=""\n    for a in "$@"; do\n      if [ "$prev" = "--local-dir" ]; then dir="$a"; fi\n      prev="$a"\n    done\n    if [ -n "$dir" ]; then mkdir -p "$dir" && printf 'GGUF' > "$dir/model-q4.gguf"; fi\n    exit 0\n    ;;\n  seed)\n    ${seedBranch}\nesac\nexit 0\n`,
			);
			await fs.chmod(fakePfPath, 0o755);
			return fakePfPath;
		}

		/** Bounded condition wait for test observability (not a host-side polling loop). */
		async function waitFor(check: () => Promise<boolean> | boolean, timeoutMs = 5_000): Promise<boolean> {
			const deadline = Date.now() + timeoutMs;
			while (Date.now() < deadline) {
				if (await check()) return true;
				await Bun.sleep(50);
			}
			return check();
		}

		test("autoSeed defaults to true and starts a detached background seed without blocking the download", async () => {
			expect(resolvePirateFaceConfig({ dataDir: tempRoot }).autoSeed).toBe(true);

			const marker = path.join(tempRoot, "seed-marker");
			const fakePf = await writeFakePf(path.join(tempRoot, "fake-pf-hold"), "hold", marker);
			const config = resolvePirateFaceConfig({ dataDir: tempRoot, pfBin: fakePf });
			const service = new PirateFaceService(config, { fetchImpl: offlineFetch });

			const progress: string[] = [];
			const { model } = await service.download("org/seeded-model", { onProgress: line => progress.push(line) });

			// The download call returns while the seed process is still holding.
			const handle = await service.backgroundSeedHandles().get(model.id);
			expect(handle?.pid).toBeGreaterThan(0);
			expect(handle?.logPath).toBe(path.join(config.runDir, `seed-${model.id}.log`));
			expect(progress.some(line => line.includes("Auto-seeding"))).toBe(true);

			// The detached seed process is alive (marker file appears) and outlives the download call.
			expect(await waitFor(() => Bun.file(marker).exists())).toBe(true);
			process.kill(handle!.pid, 0);
			process.kill(handle!.pid, "SIGKILL");
		});

		test("--no-seed, autoSeed=false, and OMP_PIRATEFACE_AUTO_SEED=false all skip the background seed", async () => {
			const fakePf = await writeFakePf(path.join(tempRoot, "fake-pf-instant"), "instant");
			const io = { stdout: () => {}, stderr: () => {} };

			const cliService = new PirateFaceService(resolvePirateFaceConfig({ dataDir: tempRoot, pfBin: fakePf }), {
				fetchImpl: offlineFetch,
			});
			expect(await runLocalCli(["download", "org/no-seed-model", "--no-seed"], io, cliService)).toBe(0);
			expect(cliService.backgroundSeedHandles().size).toBe(0);

			const settingService = new PirateFaceService(
				resolvePirateFaceConfig({ dataDir: tempRoot, pfBin: fakePf, autoSeed: false }),
				{ fetchImpl: offlineFetch },
			);
			await settingService.download("org/config-off-model", {});
			expect(settingService.backgroundSeedHandles().size).toBe(0);

			const prevEnv = Bun.env.OMP_PIRATEFACE_AUTO_SEED;
			Bun.env.OMP_PIRATEFACE_AUTO_SEED = "false";
			try {
				const envService = new PirateFaceService(
					resolvePirateFaceConfig({ dataDir: tempRoot, pfBin: fakePf }),
					{ fetchImpl: offlineFetch },
				);
				expect(envService.config.autoSeed).toBe(false);
				await envService.download("org/env-off-model", {});
				expect(envService.backgroundSeedHandles().size).toBe(0);
			} finally {
				if (prevEnv === undefined) delete Bun.env.OMP_PIRATEFACE_AUTO_SEED;
				else Bun.env.OMP_PIRATEFACE_AUTO_SEED = prevEnv;
			}
		});

		test("magnet/infohash targets skip auto-seed safely after a successful download", async () => {
			const fakePf = await writeFakePf(path.join(tempRoot, "fake-pf-infohash"), "instant");
			const service = new PirateFaceService(resolvePirateFaceConfig({ dataDir: tempRoot, pfBin: fakePf }), {
				fetchImpl: offlineFetch,
			});

			const progress: string[] = [];
			const infohash = "0123456789abcdef0123456789abcdef01234567";
			const { model } = await service.download(infohash, { onProgress: line => progress.push(line) });

			expect(model.repoId).toBe(infohash);
			expect(service.backgroundSeedHandles().size).toBe(0);
			expect(progress.some(line => line.includes("Auto-seed skipped"))).toBe(true);
		});

		test("Real-Debrid downloads are never auto-seeded even when autoSeed is enabled", async () => {
			const config = resolvePirateFaceConfig({ dataDir: tempRoot, realDebridApiKey: "rd-token" });
			let infoCalls = 0;
			const mockRdFetch: typeof fetch = (async (input: string | URL | Request) => {
				const url = String(input);
				if (url.endsWith("/torrents/addMagnet")) return Response.json({ id: "torrent-auto" });
				if (url.endsWith("/torrents/info/torrent-auto")) {
					infoCalls++;
					return infoCalls === 1
						? Response.json({
								id: "torrent-auto",
								status: "waiting_files_selection",
								files: [{ id: 1, path: "/Q4-K-M.gguf", bytes: 4, selected: 0 }],
							  })
						: Response.json({
								id: "torrent-auto",
								status: "downloaded",
								progress: 100,
								links: ["https://real-debrid.com/d/auto"],
							  });
				}
				if (url.endsWith("/torrents/selectFiles/torrent-auto")) return new Response(null, { status: 204 });
				if (url.endsWith("/unrestrict/link")) {
					return Response.json({
						filename: "Q4-K-M.gguf",
						filesize: 4,
						download: "https://cdn.real-debrid.example/Q4-K-M.gguf",
					  });
				}
				if (url === "https://cdn.real-debrid.example/Q4-K-M.gguf") {
					return new Response(new Uint8Array([71, 71, 85, 70]), { status: 200 });
				}
				return new Response("not found", { status: 404 });
			}) as typeof fetch;

			const service = new PirateFaceService(config, { fetchImpl: mockRdFetch });
			const progress: string[] = [];
			const { model } = await service.download("OpenUncensored/Qwen4-GGUF", {
				via: "real-debrid",
				magnet: "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567",
				onProgress: line => progress.push(line),
			});

			expect(model.repoId).toBe("OpenUncensored/Qwen4-GGUF");
			expect(service.backgroundSeedHandles().size).toBe(0);
			expect(progress.some(line => line.includes("Auto-seed skipped: Real-Debrid"))).toBe(true);
		});

		test("a background seed that cannot start never fails the completed download", async () => {
			// Existing but non-executable pf binary: the mocked download runner succeeds,
			// while the real detached seed spawn fails with EACCES.
			const brokenPf = path.join(tempRoot, "broken-pf");
			await Bun.write(brokenPf, "#!/bin/sh\nexit 0\n");
			const service = new PirateFaceService(resolvePirateFaceConfig({ dataDir: tempRoot, pfBin: brokenPf }), {
				fetchImpl: offlineFetch,
			});

			const progress: string[] = [];
			const { model } = await service.download("org/broken-seed-model", {
				onProgress: line => progress.push(line),
				runner: async (cmd, _options) => {
					const localDirIdx = cmd.indexOf("--local-dir");
					await Bun.write(path.join(cmd[localDirIdx + 1]!, "model-q4.gguf"), new Uint8Array(64));
					return { exitCode: 0, stdout: "", stderr: "" };
				},
			});

			expect(model.repoId).toBe("org/broken-seed-model");
			expect(await service.backgroundSeedHandles().get(model.id)).toBeUndefined();
			expect(progress.some(line => line.includes("Auto-seed could not start"))).toBe(true);
		});
	});
});
