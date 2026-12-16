import { closeSync, openSync } from "node:fs";
import * as fs from "node:fs/promises";
import * as path from "node:path";
import { $which, $whichAll, isEnoent, logger, withFileLock } from "@oh-my-pi/pi-utils";
import { $ } from "bun";
import type { PirateFacePluginConfig } from "./types";

export const PIRATEFACE_PYPI_SPEC = "pirateface>=0.2.46,<1.0.0";
const PIRATEFACE_VENV_KEY = "pirateface-0.2";
const PIRATEFACE_MARKER_FILE = ".omp-pirateface-ready";
const REPO_TARGET_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const INFOHASH_TARGET_RE = /^([a-fA-F0-9]{40}|[a-fA-F0-9]{64})$/;

export interface CommandExecutionOptions {
	cwd?: string;
	env?: Record<string, string | undefined>;
	signal?: AbortSignal;
	onLine?: (line: string) => void;
}

export type CommandRunner = (
	cmd: string[],
	options?: CommandExecutionOptions,
) => Promise<{ exitCode: number; stdout: string; stderr: string }>;

export interface PirateFaceDownloadOptions {
	/** Download only specific file(s) from the repository (`pf download --file ...`). */
	files?: string[];
	/** Cancellation signal. */
	signal?: AbortSignal;
	/** Progress callback invoked for each status line emitted by `pf` or runtime bootstrap. */
	onProgress?: (line: string) => void;
	/** Optional override for resolving the `pf` binary (used in tests). */
	pfBinOverride?: string;
	/** Optional command runner override (used in tests). */
	runner?: CommandRunner;
}

/**
 * Validate a Pirate Face download target (`org/model`, `magnet:?xt=...`, or 40/64-char hex infohash).
 * Rejects leading dashes and control characters to prevent CLI flag injection.
 */
export function isValidPirateFaceTarget(target: string): boolean {
	const trimmed = target.trim();
	if (!trimmed || trimmed.startsWith("-") || /[\r\n\0]/.test(trimmed)) return false;
	if (REPO_TARGET_RE.test(trimmed)) return true;
	if (INFOHASH_TARGET_RE.test(trimmed)) return true;
	if (trimmed.startsWith("magnet:?") && !/\s/.test(trimmed)) return true;
	return false;
}

/**
 * Derive a deterministic filesystem-safe model ID from a Pirate Face target (`org/model`, magnet, or infohash).
 */
export function deriveModelIdFromTarget(target: string, selectedFile?: string): string {
	let base = target.trim();
	if (base.startsWith("magnet:?")) {
		const dn = /[?&]dn=([^&]+)/i.exec(base);
		const btih = /xt=urn:btih:([a-fA-F0-9]{40})/i.exec(base);
		const btmh = /xt=urn:btmh:1220([a-fA-F0-9]{64})/i.exec(base);
		if (dn?.[1]) {
			try {
				base = decodeURIComponent(dn[1].replace(/\+/g, " "));
			} catch {
				base = btih?.[1] ?? btmh?.[1] ?? "magnet-model";
			}
		} else {
			base = btih?.[1]?.slice(0, 12) ?? btmh?.[1]?.slice(0, 12) ?? "magnet-model";
		}
	} else if (INFOHASH_TARGET_RE.test(base)) {
		base = `pf-${base.slice(0, 12).toLowerCase()}`;
	}

	const normalizedRepo = base
		.replace(/\//g, "--")
		.replace(/[^A-Za-z0-9._-]+/g, "-")
		.replace(/^-+|-+$/g, "")
		.toLowerCase();

	if (!selectedFile) return normalizedRepo || "local-model";
	const fileStem = path
		.basename(selectedFile)
		.replace(/\.gguf$/i, "")
		.replace(/[^A-Za-z0-9._-]+/g, "-")
		.replace(/^-+|-+$/g, "")
		.toLowerCase();
	if (!fileStem || normalizedRepo.includes(fileStem)) return normalizedRepo || fileStem;
	return `${normalizedRepo}--${fileStem}`;
}

async function consumeStreamLines(
	stream: ReadableStream<Uint8Array>,
	chunks: string[],
	onLine?: (line: string) => void,
): Promise<void> {
	const reader = stream.getReader();
	const decoder = new TextDecoder();
	let pending = "";
	try {
		while (true) {
			const { done, value } = await reader.read();
			if (done) break;
			const text = decoder.decode(value, { stream: true });
			chunks.push(text);
			if (onLine) {
				pending += text;
				const parts = pending.split(/\r\n|\n|\r/);
				pending = parts.pop() ?? "";
				for (const part of parts) {
					const trimmed = part.trim();
					if (trimmed) onLine(trimmed);
				}
			}
		}
		const tail = decoder.decode();
		if (tail) {
			chunks.push(tail);
			pending += tail;
		}
		if (onLine && pending.trim()) {
			onLine(pending.trim());
		}
	} finally {
		reader.releaseLock();
	}
}

/** Default subprocess runner backed by `Bun.spawn` with line-streaming and `AbortSignal` support. */
export const defaultCommandRunner: CommandRunner = async (cmd, options = {}) => {
	if (options.signal?.aborted) {
		throw new Error("Operation aborted");
	}

	const mergedEnv: Record<string, string> = {};
	for (const [k, v] of Object.entries({ ...Bun.env, ...options.env })) {
		if (v !== undefined) mergedEnv[k] = v;
	}

	const child = Bun.spawn(cmd, {
		cwd: options.cwd,
		env: mergedEnv,
		stdout: "pipe",
		stderr: "pipe",
	});

	const onAbort = () => {
		try {
			child.kill();
		} catch {
			// Process may have already exited.
		}
	};
	options.signal?.addEventListener("abort", onAbort, { once: true });

	const stdoutChunks: string[] = [];
	const stderrChunks: string[] = [];
	try {
		await Promise.all([
			consumeStreamLines(child.stdout as ReadableStream<Uint8Array>, stdoutChunks, options.onLine),
			consumeStreamLines(child.stderr as ReadableStream<Uint8Array>, stderrChunks, options.onLine),
		]);
		const exitCode = await child.exited;
		if (options.signal?.aborted) {
			throw new Error("Operation aborted");
		}
		return {
			exitCode,
			stdout: stdoutChunks.join(""),
			stderr: stderrChunks.join(""),
		};
	} finally {
		options.signal?.removeEventListener("abort", onAbort);
	}
};

async function isGenuinePirateFaceBinary(binPath: string): Promise<boolean> {
	try {
		const check = await $`${binPath} --help`.quiet().nothrow();
		const combined = `${check.stdout.toString()}\n${check.stderr.toString()}`.toLowerCase();
		return combined.includes("pirateface") || (combined.includes("download") && combined.includes("seed"));
	} catch {
		return false;
	}
}

async function findCompatibleSystemPython(): Promise<string> {
	const candidates = new Set([...$whichAll("python3"), ...$whichAll("python")]);
	const probe = "import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] < (3, 14) else 1)";
	for (const candidate of candidates) {
		if (process.platform === "win32" && /[\\/]WindowsApps[\\/]/i.test(candidate)) continue;
		const res = await $`${candidate} -c ${probe}`.quiet().nothrow();
		if (res.exitCode === 0) return candidate;
	}
	throw new Error(
		"Pirate Face runtime requires `pf` on PATH, `uv`, or Python 3.12–3.13 to auto-install `pirateface`.",
	);
}

async function readMarker(markerPath: string): Promise<string | undefined> {
	try {
		return (await Bun.file(markerPath).text()).trim();
	} catch (err) {
		if (isEnoent(err)) return undefined;
		throw err;
	}
}

/**
 * Resolve or lazily provision the `pirateface` (`pf`) CLI binary.
 *
 * Resolution order:
 * 1. Explicit override (`options.pfBinOverride` or `config.pfBin` / `OMP_PF_BIN`)
 * 2. Verified `pf` binary on `PATH`
 * 3. Managed Python virtual environment under `<config.venvDir>/pirateface` (provisioned via `uv` or Python 3.12–3.13)
 */
export async function resolvePirateFaceCli(
	config: PirateFacePluginConfig,
	onProgress?: (line: string) => void,
	pfBinOverride?: string,
): Promise<string> {
	const explicit = pfBinOverride ?? config.pfBin;
	if (explicit) {
		if (!(await Bun.file(explicit).exists())) {
			throw new Error(`Configured Pirate Face CLI binary does not exist: ${explicit}`);
		}
		return explicit;
	}

	const pathPf = $which("pf");
	if (pathPf && (await isGenuinePirateFaceBinary(pathPf))) {
		return pathPf;
	}

	const venvPath = path.join(config.venvDir, "pirateface");
	const binDir = process.platform === "win32" ? "Scripts" : "bin";
	const pfExe = path.join(venvPath, binDir, process.platform === "win32" ? "pf.exe" : "pf");
	const pythonExe = path.join(venvPath, binDir, process.platform === "win32" ? "python.exe" : "python");
	const markerPath = path.join(venvPath, PIRATEFACE_MARKER_FILE);

	if ((await readMarker(markerPath)) === PIRATEFACE_VENV_KEY && (await Bun.file(pfExe).exists())) {
		return pfExe;
	}

	await fs.mkdir(config.venvDir, { recursive: true });
	return withFileLock(
		`${venvPath}.install`,
		async () => {
			if ((await readMarker(markerPath)) === PIRATEFACE_VENV_KEY && (await Bun.file(pfExe).exists())) {
				return pfExe;
			}
			onProgress?.(`Provisioning Pirate Face BitTorrent CLI (${PIRATEFACE_PYPI_SPEC})...`);
			logger.debug("pirateface: provisioning private venv", { venvPath });

			const uv = $which("uv");
			const sysPython = uv ? undefined : await findCompatibleSystemPython();
			await fs.rm(venvPath, { recursive: true, force: true });

			const createRes = await (
				uv ? $`${uv} venv --quiet --python ">=3.12,<3.14" ${venvPath}` : $`${sysPython!} -m venv ${venvPath}`
			)
				.quiet()
				.nothrow();
			if (createRes.exitCode !== 0) {
				throw new Error(
					`Failed to create Pirate Face venv (exit ${createRes.exitCode}): ${createRes.stderr.toString().trim()}`,
				);
			}

			const installRes = await (
				uv
					? $`${uv} pip install --quiet --python ${pythonExe} ${PIRATEFACE_PYPI_SPEC}`
					: $`${pythonExe} -m pip install --quiet --disable-pip-version-check ${PIRATEFACE_PYPI_SPEC}`
			)
				.quiet()
				.nothrow();
			if (installRes.exitCode !== 0) {
				throw new Error(
					`Failed to install pirateface package (exit ${installRes.exitCode}): ${installRes.stderr.toString().trim()}`,
				);
			}

			await Bun.write(markerPath, `${PIRATEFACE_VENV_KEY}\n`);
			onProgress?.("Pirate Face CLI ready.");
			return pfExe;
		},
		{ retries: 600, retryDelayMs: 500 },
	);
}

/**
 * Download a model repository, magnet link, or infohash from Pirate Face into `destDir`.
 */
export async function downloadFromPirateFace(
	target: string,
	destDir: string,
	config: PirateFacePluginConfig,
	options: PirateFaceDownloadOptions = {},
): Promise<void> {
	const trimmedTarget = target.trim();
	if (!isValidPirateFaceTarget(trimmedTarget)) {
		throw new Error(
			`Invalid Pirate Face target "${target}". Expected "org/model", a 40/64-char hex infohash, or a "magnet:?" URI.`,
		);
	}

	const pfBin = await resolvePirateFaceCli(config, options.onProgress, options.pfBinOverride);
	await fs.mkdir(destDir, { recursive: true });

	const args = [pfBin, "download", trimmedTarget, "--local-dir", destDir];
	for (const file of options.files ?? []) {
		const cleanFile = file.trim();
		if (!cleanFile || cleanFile.startsWith("-") || cleanFile.includes("..")) {
			throw new Error(`Invalid file filter "${file}"`);
		}
		args.push("--file", cleanFile);
	}

	const runner = options.runner ?? defaultCommandRunner;
	const env: Record<string, string | undefined> = {
		PF_API: config.apiBase,
		PF_API_BASE: config.apiBase,
		PF_CACHE: path.join(config.dataDir, "pf-cache"),
		PF_HF_FIRST: config.hfFirst ? "1" : undefined,
		// Isolate HF_HOME and disable implicit host token so an expired ~/.cache/huggingface/token
		// never triggers a 401 on public Pirate Face downloads.
		HF_HOME: path.join(config.dataDir, "hf-home"),
		HF_HUB_DISABLE_IMPLICIT_TOKEN: "1",
		HF_TOKEN: undefined,
		HUGGING_FACE_HUB_TOKEN: undefined,
		PYTHONUNBUFFERED: "1",
	};

	options.onProgress?.(`Downloading ${trimmedTarget} via Pirate Face swarm...`);
	const result = await runner(args, {
		env,
		signal: options.signal,
		onLine: options.onProgress,
	});

	if (result.exitCode !== 0) {
		const detail = result.stderr.trim() || result.stdout.trim() || `exit code ${result.exitCode}`;
		throw new Error(`Pirate Face download failed for "${trimmedTarget}": ${detail}`);
	}
}

/** True when `repoId` is an `org/model` identifier that `pf seed` accepts (not a magnet or infohash). */
export function isSeedableRepoId(repoId: string): boolean {
	return REPO_TARGET_RE.test(repoId.trim());
}

export interface BackgroundSeedHandle {
	/** OS process id of the detached `pf seed` process. */
	pid: number;
	/** Log file that receives the seed process stdout/stderr. */
	logPath: string;
}

export interface StartBackgroundSeedOptions {
	/** Log file appended with the seed process stdout/stderr. */
	logPath: string;
	/** Optional override for resolving the `pf` binary (used in tests). */
	pfBinOverride?: string;
	/** Progress callback invoked while resolving the `pf` binary. */
	onProgress?: (line: string) => void;
}

/**
 * Launch a detached `pf seed <repo> <dir>` background process so seeding keeps
 * running after the calling process returns, without blocking it. Output is
 * appended to `logPath`; the returned handle exposes the OS pid so callers can
 * stop the seeder when needed.
 */
export async function startBackgroundPirateFaceSeed(
	repoId: string,
	modelDir: string,
	config: PirateFacePluginConfig,
	options: StartBackgroundSeedOptions,
): Promise<BackgroundSeedHandle> {
	const trimmedRepo = repoId.trim();
	if (!isSeedableRepoId(trimmedRepo)) {
		throw new Error(`Seeding requires a "org/model" repository identifier (got "${repoId}").`);
	}
	const pfBin = await resolvePirateFaceCli(config, options.onProgress, options.pfBinOverride);
	await fs.mkdir(path.dirname(options.logPath), { recursive: true });

	const env: Record<string, string> = {};
	for (const [k, v] of Object.entries({
		...Bun.env,
		PF_API: config.apiBase,
		PF_API_BASE: config.apiBase,
		PF_CACHE: path.join(config.dataDir, "pf-cache"),
		PYTHONUNBUFFERED: "1",
	})) {
		if (v !== undefined) env[k] = v;
	}

	const logFd = openSync(options.logPath, "a");
	try {
		const child = Bun.spawn([pfBin, "seed", trimmedRepo, modelDir], {
			detached: true,
			stdin: "ignore",
			stdout: logFd,
			stderr: logFd,
			env,
		});
		child.unref();
		return { pid: child.pid, logPath: options.logPath };
	} finally {
		closeSync(logFd);
	}
}

/**
 * Seed a downloaded local model directory back to the Pirate Face BitTorrent swarm (`pf seed <repo> <dir>`).
 */
export async function seedToPirateFace(
	repoId: string,
	modelDir: string,
	config: PirateFacePluginConfig,
	options: Omit<PirateFaceDownloadOptions, "files"> = {},
): Promise<void> {
	const trimmedRepo = repoId.trim();
	if (!REPO_TARGET_RE.test(trimmedRepo)) {
		throw new Error(`Seeding requires a "org/model" repository identifier (got "${repoId}").`);
	}
	const pfBin = await resolvePirateFaceCli(config, options.onProgress, options.pfBinOverride);
	const runner = options.runner ?? defaultCommandRunner;
	const result = await runner([pfBin, "seed", trimmedRepo, modelDir], {
		env: {
			PF_API: config.apiBase,
			PF_API_BASE: config.apiBase,
			PF_CACHE: path.join(config.dataDir, "pf-cache"),
			PYTHONUNBUFFERED: "1",
		},
		signal: options.signal,
		onLine: options.onProgress,
	});
	if (result.exitCode !== 0) {
		const detail = result.stderr.trim() || result.stdout.trim() || `exit code ${result.exitCode}`;
		throw new Error(`Pirate Face seed failed for "${trimmedRepo}": ${detail}`);
	}
}
