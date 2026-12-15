import * as fs from "node:fs/promises";
import * as path from "node:path";
import { formatByteSize } from "./config";

const DEFAULT_RD_API_BASE = "https://api.real-debrid.com/rest/1.0";
const DEFAULT_POLL_INTERVAL_MS = 2_000;
const REQUEST_TIMEOUT_MS = 30_000;
const INFOHASH_RE = /^[a-fA-F0-9]{40}$/;

const TERMINAL_ERROR_STATUSES = new Set(["magnet_error", "error", "virus", "dead"]);

export interface RealDebridDownloadOptions {
	apiKey: string;
	files?: string[];
	signal?: AbortSignal;
	onProgress?: (line: string) => void;
	fetchImpl?: typeof fetch;
	apiBase?: string;
	pollIntervalMs?: number;
}

interface RdTorrentFile {
	id: number;
	path: string;
	bytes: number;
	selected: number;
}

interface RdTorrentInfo {
	id: string;
	filename?: string;
	status: string;
	progress?: number;
	speed?: number;
	seeders?: number;
	files?: RdTorrentFile[];
	links?: string[];
}

interface RdUnrestrictResult {
	id?: string;
	filename?: string;
	filesize?: number;
	download: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function toMagnetUri(magnetOrInfohash: string): string {
	const trimmed = magnetOrInfohash.trim();
	if (trimmed.startsWith("magnet:?")) return trimmed;
	if (INFOHASH_RE.test(trimmed)) {
		return `magnet:?xt=urn:btih:${trimmed.toLowerCase()}`;
	}
	throw new Error(`Real-Debrid requires a magnet URI or 40-char hex infohash (got "${magnetOrInfohash}").`);
}

function sanitizeOutputFilename(rawName: string, fallbackIndex: number): string {
	const base = path
		.basename(rawName.replace(/\\/g, "/"))
		.replace(/[\0\r\n]/g, "")
		.trim();
	if (!base || base === "." || base === "..") {
		return `model-file-${fallbackIndex + 1}`;
	}
	return base;
}

function matchRequestedFiles(torrentFiles: RdTorrentFile[], requested: string[]): number[] {
	const wanted = requested.map(item => item.trim().toLowerCase()).filter(Boolean);
	const matchedIds: number[] = [];
	for (const file of torrentFiles) {
		const normalizedPath = file.path.replace(/^\/+/, "").toLowerCase();
		const basename = path.posix.basename(normalizedPath);
		if (wanted.some(w => normalizedPath === w || basename === w || normalizedPath.endsWith(`/${w}`))) {
			matchedIds.push(file.id);
		}
	}
	return matchedIds;
}

async function rdFetchJson<T>(
	fetchFn: typeof fetch,
	url: string,
	apiKey: string,
	init: RequestInit,
	signal?: AbortSignal,
): Promise<T> {
	const timeoutSignal = AbortSignal.timeout(REQUEST_TIMEOUT_MS);
	const combinedSignal = signal ? AbortSignal.any([signal, timeoutSignal]) : timeoutSignal;
	const res = await fetchFn(url, {
		...init,
		headers: {
			Authorization: `Bearer ${apiKey}`,
			...init.headers,
		},
		signal: combinedSignal,
	});
	const text = await res.text();
	let parsed: unknown;
	try {
		parsed = text ? JSON.parse(text) : {};
	} catch {
		parsed = undefined;
	}
	if (!res.ok) {
		const rdErr = isRecord(parsed) && typeof parsed.error === "string" ? parsed.error : text.trim();
		if (res.status === 401) {
			throw new Error(`Real-Debrid authentication failed (401): check your REAL_DEBRID_API_KEY.`);
		}
		throw new Error(`Real-Debrid API error (${res.status} at ${url}): ${rdErr || res.statusText}`);
	}
	return parsed as T;
}

/**
 * Download a Pirate Face torrent via Real-Debrid's cloud BitTorrent client and unrestrict
 * the resulting HTTPS links directly to `destDir` without local P2P traffic.
 */
export async function downloadViaRealDebrid(
	magnetOrInfohash: string,
	destDir: string,
	options: RealDebridDownloadOptions,
): Promise<void> {
	const apiKey = options.apiKey.trim();
	if (!apiKey) {
		throw new Error("Real-Debrid API key is empty. Set REAL_DEBRID_API_KEY or configure `realDebridApiKey`.");
	}
	const magnet = toMagnetUri(magnetOrInfohash);
	const apiBase = (options.apiBase ?? DEFAULT_RD_API_BASE).replace(/\/+$/, "");
	const fetchFn = options.fetchImpl ?? fetch;
	const pollMs = options.pollIntervalMs ?? DEFAULT_POLL_INTERVAL_MS;

	await fs.mkdir(destDir, { recursive: true });

	options.onProgress?.("Submitting magnet to Real-Debrid...");
	const added = await rdFetchJson<{ id: string }>(
		fetchFn,
		`${apiBase}/torrents/addMagnet`,
		apiKey,
		{
			method: "POST",
			headers: { "Content-Type": "application/x-www-form-urlencoded" },
			body: new URLSearchParams({ magnet }).toString(),
		},
		options.signal,
	);
	if (!added.id) {
		throw new Error("Real-Debrid /torrents/addMagnet did not return a torrent ID.");
	}

	let info = await rdFetchJson<RdTorrentInfo>(
		fetchFn,
		`${apiBase}/torrents/info/${encodeURIComponent(added.id)}`,
		apiKey,
		{ method: "GET" },
		options.signal,
	);

	if (info.status === "waiting_files_selection" || info.status === "magnet_conversion") {
		let fileSelection = "all";
		if (options.files && options.files.length > 0 && Array.isArray(info.files) && info.files.length > 0) {
			const matched = matchRequestedFiles(info.files, options.files);
			if (matched.length === 0) {
				throw new Error(
					`None of the requested files (${options.files.join(", ")}) matched the torrent manifest in Real-Debrid.`,
				);
			}
			fileSelection = matched.join(",");
		}
		options.onProgress?.(`Selecting files (${fileSelection === "all" ? "all" : fileSelection}) on Real-Debrid...`);
		await rdFetchJson<unknown>(
			fetchFn,
			`${apiBase}/torrents/selectFiles/${encodeURIComponent(added.id)}`,
			apiKey,
			{
				method: "POST",
				headers: { "Content-Type": "application/x-www-form-urlencoded" },
				body: new URLSearchParams({ files: fileSelection }).toString(),
			},
			options.signal,
		);
		info = await rdFetchJson<RdTorrentInfo>(
			fetchFn,
			`${apiBase}/torrents/info/${encodeURIComponent(added.id)}`,
			apiKey,
			{ method: "GET" },
			options.signal,
		);
	}

	while (info.status !== "downloaded") {
		if (options.signal?.aborted) {
			throw new Error("Real-Debrid download aborted.");
		}
		if (TERMINAL_ERROR_STATUSES.has(info.status)) {
			throw new Error(`Real-Debrid torrent failed with status "${info.status}".`);
		}
		const pct = typeof info.progress === "number" ? ` (${info.progress.toFixed(0)}%)` : "";
		options.onProgress?.(`Real-Debrid status: ${info.status}${pct}`);
		await Bun.sleep(pollMs);
		info = await rdFetchJson<RdTorrentInfo>(
			fetchFn,
			`${apiBase}/torrents/info/${encodeURIComponent(added.id)}`,
			apiKey,
			{ method: "GET" },
			options.signal,
		);
	}

	const links = info.links ?? [];
	if (links.length === 0) {
		throw new Error("Real-Debrid torrent is downloaded but returned no download links.");
	}

	options.onProgress?.(`Unrestricting ${links.length} Real-Debrid HTTPS link(s)...`);
	for (let i = 0; i < links.length; i++) {
		const restricted = links[i]!;
		const unrestricted = await rdFetchJson<RdUnrestrictResult>(
			fetchFn,
			`${apiBase}/unrestrict/link`,
			apiKey,
			{
				method: "POST",
				headers: { "Content-Type": "application/x-www-form-urlencoded" },
				body: new URLSearchParams({ link: restricted }).toString(),
			},
			options.signal,
		);
		const filename = sanitizeOutputFilename(unrestricted.filename ?? new URL(unrestricted.download).pathname, i);
		const outPath = path.join(destDir, filename);
		const totalLabel = unrestricted.filesize ? ` (${formatByteSize(unrestricted.filesize)})` : "";
		options.onProgress?.(`Downloading ${filename}${totalLabel} via Real-Debrid HTTPS...`);

		const fileRes = await fetchFn(unrestricted.download, { signal: options.signal });
		if (!fileRes.ok) {
			throw new Error(`Failed to download ${filename} from Real-Debrid (HTTP ${fileRes.status}).`);
		}
		if (!fileRes.body) {
			const bytes = new Uint8Array(await fileRes.arrayBuffer());
			await Bun.write(outPath, bytes);
		} else {
			const headerTotal = Number(fileRes.headers.get("content-length"));
			const totalBytes =
				unrestricted.filesize ?? (Number.isFinite(headerTotal) && headerTotal > 0 ? headerTotal : undefined);
			const sink = Bun.file(outPath).writer();
			const reader = fileRes.body.getReader();
			let loaded = 0;
			let lastReportedAt = 0;
			let completed = false;
			try {
				while (true) {
					if (options.signal?.aborted) {
						throw new Error("Real-Debrid download aborted.");
					}
					const { done, value } = await reader.read();
					if (done) break;
					if (value) {
						sink.write(value);
						loaded += value.byteLength;
						const now = Date.now();
						if (now - lastReportedAt >= 500) {
							lastReportedAt = now;
							const pct =
								totalBytes && totalBytes > 0
									? ` (${Math.min(100, Math.round((loaded / totalBytes) * 100))}%)`
									: "";
							const totalPart = totalBytes ? ` / ${formatByteSize(totalBytes)}` : "";
							options.onProgress?.(`Downloading ${filename}: ${formatByteSize(loaded)}${totalPart}${pct}`);
						}
					}
				}
				await sink.end();
				completed = true;
			} finally {
				reader.releaseLock();
				if (!completed) {
					try {
						await sink.end();
					} catch {
						// Ignore sink close failure on aborted stream.
					}
					await fs.rm(outPath, { force: true }).catch(() => {});
				}
			}
			options.onProgress?.(`Saved ${filename} (${formatByteSize(loaded)})`);
		}
	}
}
