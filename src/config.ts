import * as os from "node:os";
import * as path from "node:path";
import { expandTilde, formatBytes } from "@oh-my-pi/pi-utils";
import type { DownloadTransport, PirateFacePluginConfig } from "./types";

export const PLUGIN_PACKAGE_NAME = "omp-pirateface";
export const PROVIDER_ID = "pirateface";
export const PROVIDER_API_ID = "pirateface-local";
export const DEFAULT_PIRATEFACE_API_BASE = "https://pirateface.co";
export const DEFAULT_CONTEXT_SIZE = 32_768;
export const DEFAULT_MAX_TOKENS = 8_192;
export const DEFAULT_GPU_LAYERS = -1;

function nonEmptyString(value: unknown): string | undefined {
	if (typeof value !== "string") return undefined;
	const trimmed = value.trim();
	return trimmed.length > 0 ? trimmed : undefined;
}

function finiteInt(value: unknown, fallback: number, min: number, max: number): number {
	const parsed =
		typeof value === "number" ? value : typeof value === "string" ? Number.parseInt(value, 10) : Number.NaN;
	if (!Number.isFinite(parsed)) return fallback;
	return Math.min(Math.max(Math.trunc(parsed), min), max);
}

function booleanFlag(value: unknown, fallback: boolean): boolean {
	if (typeof value === "boolean") return value;
	if (typeof value === "string") {
		const normalized = value.trim().toLowerCase();
		if (normalized === "1" || normalized === "true" || normalized === "yes") return true;
		if (normalized === "0" || normalized === "false" || normalized === "no") return false;
	}
	return fallback;
}

/**
 * Resolve Pirate Face plugin configuration by merging explicit overrides,
 * OMP plugin settings, environment variables, and defaults.
 */
export function resolvePirateFaceConfig(
	rawSettings: Record<string, unknown> = {},
	env: Record<string, string | undefined> = Bun.env,
): PirateFacePluginConfig {
	const rawApiBase =
		nonEmptyString(rawSettings.apiBase) ??
		nonEmptyString(env.PF_API) ??
		nonEmptyString(env.PF_API_BASE) ??
		DEFAULT_PIRATEFACE_API_BASE;
	const apiBase = rawApiBase.replace(/\/+$/, "");

	const defaultOmpRoot = nonEmptyString(env.PI_CODING_AGENT_DIR)
		? path.dirname(expandTilde(env.PI_CODING_AGENT_DIR!))
		: path.join(os.homedir(), ".omp");
	const rawDataDir =
		nonEmptyString(rawSettings.dataDir) ??
		nonEmptyString(env.OMP_PIRATEFACE_DIR) ??
		path.join(defaultOmpRoot, "pirateface");
	const dataDir = path.resolve(expandTilde(rawDataDir));

	const pfBin = nonEmptyString(rawSettings.pfBin) ?? nonEmptyString(env.OMP_PF_BIN);
	const llamaServerBin = nonEmptyString(rawSettings.llamaServerBin) ?? nonEmptyString(env.OMP_LLAMA_SERVER_BIN);
	const contextSize = finiteInt(
		rawSettings.contextSize ?? env.OMP_PIRATEFACE_CTX,
		DEFAULT_CONTEXT_SIZE,
		512,
		1_048_576,
	);
	const gpuLayers = finiteInt(rawSettings.gpuLayers ?? env.OMP_PIRATEFACE_NGL, DEFAULT_GPU_LAYERS, -1, 999);
	const hfFirst = booleanFlag(rawSettings.hfFirst ?? env.PF_HF_FIRST, false);
	const rawDownloadVia = nonEmptyString(rawSettings.downloadVia ?? env.OMP_PIRATEFACE_DOWNLOAD_VIA)?.toLowerCase();
	const downloadVia: DownloadTransport =
		rawDownloadVia === "torrent" || rawDownloadVia === "real-debrid" || rawDownloadVia === "ask"
			? rawDownloadVia
			: "ask";
	const realDebridApiKey = nonEmptyString(rawSettings.realDebridApiKey) ?? nonEmptyString(env.REAL_DEBRID_API_KEY);
	const requireVpn = booleanFlag(rawSettings.requireVpn ?? env.OMP_PIRATEFACE_REQUIRE_VPN, false);
	const autoSeed = booleanFlag(rawSettings.autoSeed ?? env.OMP_PIRATEFACE_AUTO_SEED, true);

	return {
		apiBase,
		dataDir,
		modelsDir: path.join(dataDir, "models"),
		runDir: path.join(dataDir, "run"),
		venvDir: path.join(dataDir, "venv"),
		pfBin: pfBin ? path.resolve(expandTilde(pfBin)) : undefined,
		llamaServerBin: llamaServerBin ? path.resolve(expandTilde(llamaServerBin)) : undefined,
		contextSize,
		gpuLayers,
		hfFirst,
		downloadVia,
		realDebridApiKey,
		requireVpn,
		autoSeed,
	};
}

/** Format byte count using central `@oh-my-pi/pi-utils` formatter. */
export function formatByteSize(bytes: number): string {
	if (!Number.isFinite(bytes) || bytes < 0) return "0B";
	return formatBytes(Math.round(bytes));
}
