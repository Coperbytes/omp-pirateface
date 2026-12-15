import { DEFAULT_PIRATEFACE_API_BASE, formatByteSize } from "./config";
import type { PirateFaceSearchResult, PopularCategory } from "./types";

const SEARCH_TIMEOUT_MS = 15_000;
const REPO_ID_EXACT_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const REPO_ID_SCAN_RE = /\b([A-Za-z0-9][A-Za-z0-9._-]{1,63}\/[A-Za-z0-9][A-Za-z0-9._-]{1,127})\b/g;
const MAGNET_RE = /magnet:\?[^\s"'<>]+/gi;
const INFOHASH_RE = /\b([a-fA-F0-9]{64}|[a-fA-F0-9]{40})\b/;
const SIZE_RE = /\b(\d+(?:\.\d+)?)\s*(TiB|TB|GiB|GB|MiB|MB|KiB|KB)\b/i;
const SEEDERS_LABELED_RE =
	/(?:seeders?|seeds?)\s*[:=]\s*(\d+)\b|\b(\d+)\s*(?:seeders?|seeds?)\b(?!\s*[:=])|\bS\s*:\s*(\d+)\b/i;
const LEECHERS_LABELED_RE =
	/(?:leechers?|peers?)\s*[:=]\s*(\d+)\b|\b(\d+)\s*(?:leechers?)\b(?!\s*[:=])|\bL\s*:\s*(\d+)\b/i;

const IGNORED_REPO_OWNERS = new Set([
	"api",
	"app",
	"application",
	"assets",
	"css",
	"docs",
	"fonts",
	"http",
	"https",
	"images",
	"img",
	"js",
	"m",
	"models",
	"s",
	"static",
	"t",
	"text",
	"torrents",
	"v1",
	"v2",
]);

const IGNORED_REPO_NAMES = new Set(["css", "html", "js", "json", "plain", "png", "svg", "torrent", "xml"]);

export interface SearchPirateFaceOptions {
	apiBase?: string;
	minSeeders?: number;
	limit?: number;
	signal?: AbortSignal;
	fetchImpl?: typeof fetch;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isValidRepoIdCandidate(candidate: string): boolean {
	if (!REPO_ID_EXACT_RE.test(candidate)) return false;
	const [owner, name] = candidate.split("/");
	if (!owner || !name) return false;
	if (IGNORED_REPO_OWNERS.has(owner.toLowerCase())) return false;
	if (IGNORED_REPO_NAMES.has(name.toLowerCase())) return false;
	if (/\.(?:css|js|png|svg|ico|woff2?|ttf|map)$/i.test(name)) return false;
	return true;
}

/** Parse a human-readable byte size (`4.68 GB`, `512 MiB`) into bytes. */
export function parseHumanSizeToBytes(raw: string): number | undefined {
	const match = SIZE_RE.exec(raw);
	if (!match) return undefined;
	const amount = Number.parseFloat(match[1]!);
	if (!Number.isFinite(amount) || amount < 0) return undefined;
	const unit = match[2]!.toUpperCase();
	const multipliers: Record<string, number> = {
		KB: 1_000,
		KIB: 1_024,
		MB: 1_000_000,
		MIB: 1_024 ** 2,
		GB: 1_000_000_000,
		GIB: 1_024 ** 3,
		TB: 1_000_000_000_000,
		TIB: 1_024 ** 4,
	};
	const factor = multipliers[unit];
	return factor ? Math.round(amount * factor) : undefined;
}

function extractMagnetInfohash(magnet: string): string | undefined {
	const btih = /xt=urn:btih:([a-fA-F0-9]{40})\b/i.exec(magnet);
	if (btih?.[1]) return btih[1].toLowerCase();
	const btmh = /xt=urn:btmh:1220([a-fA-F0-9]{64})\b/i.exec(magnet);
	if (btmh?.[1]) return btmh[1].toLowerCase();
	return undefined;
}

function extractMagnetDisplayRepo(magnet: string): string | undefined {
	const dnMatch = /[?&]dn=([^&]+)/i.exec(magnet);
	if (!dnMatch?.[1]) return undefined;
	try {
		const decoded = decodeURIComponent(dnMatch[1].replace(/\+/g, " "));
		if (isValidRepoIdCandidate(decoded)) return decoded;
		const normalized = decoded.replace(/--/g, "/");
		if (isValidRepoIdCandidate(normalized)) return normalized;
	} catch {
		return undefined;
	}
	return undefined;
}

function decodeHtmlEntities(input: string): string {
	return input
		.replace(/&amp;/gi, "&")
		.replace(/&lt;/gi, "<")
		.replace(/&gt;/gi, ">")
		.replace(/&quot;/gi, '"')
		.replace(/&#39;|&apos;/gi, "'")
		.replace(/&nbsp;/gi, " ");
}

function stripHtmlTags(html: string): string {
	return decodeHtmlEntities(
		html
			.replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, " ")
			.replace(/<style\b[^>]*>[\s\S]*?<\/style>/gi, " ")
			.replace(/<[^>]+>/g, " "),
	)
		.replace(/\s+/g, " ")
		.trim();
}

function parseJsonItem(item: Record<string, unknown>): PirateFaceSearchResult | null {
	const rawRepo =
		item.repoId ?? item.repo_id ?? item.repo ?? item.model ?? item.model_id ?? item.id ?? item.name ?? item.slug;
	if (typeof rawRepo !== "string" || !isValidRepoIdCandidate(rawRepo.trim())) return null;
	const repoId = rawRepo.trim();

	const magnet = typeof item.magnet === "string" && item.magnet.startsWith("magnet:?") ? item.magnet : undefined;
	const rawHash = item.infohash ?? item.info_hash ?? item.v1_infohash ?? item.hash;
	const infohash =
		typeof rawHash === "string" && INFOHASH_RE.test(rawHash)
			? rawHash.trim().toLowerCase()
			: magnet
				? extractMagnetInfohash(magnet)
				: undefined;

	const rawSize = item.sizeBytes ?? item.size_bytes ?? item.total_bytes ?? item.total_size ?? item.size;
	const sizeBytes =
		typeof rawSize === "number" && Number.isFinite(rawSize) && rawSize >= 0
			? Math.round(rawSize)
			: typeof rawSize === "string"
				? parseHumanSizeToBytes(rawSize)
				: undefined;
	const sizeLabel =
		typeof item.sizeLabel === "string"
			? item.sizeLabel
			: typeof rawSize === "string" && SIZE_RE.test(rawSize)
				? rawSize.trim()
				: sizeBytes !== undefined
					? formatByteSize(sizeBytes)
					: undefined;

	const rawSeeders = item.seeders ?? item.seeds ?? item.seeder_count ?? item.seed;
	const seeders =
		typeof rawSeeders === "number" && Number.isFinite(rawSeeders)
			? Math.max(0, Math.trunc(rawSeeders))
			: typeof rawSeeders === "string" && /^\d+$/.test(rawSeeders.trim())
				? Number.parseInt(rawSeeders.trim(), 10)
				: undefined;

	const rawLeechers = item.leechers ?? item.peers ?? item.leecher_count ?? item.leech;
	const leechers =
		typeof rawLeechers === "number" && Number.isFinite(rawLeechers)
			? Math.max(0, Math.trunc(rawLeechers))
			: typeof rawLeechers === "string" && /^\d+$/.test(rawLeechers.trim())
				? Number.parseInt(rawLeechers.trim(), 10)
				: undefined;

	const license = typeof item.license === "string" && item.license.trim() ? item.license.trim() : undefined;
	const format = typeof item.format === "string" && item.format.trim() ? item.format.trim() : undefined;
	const paramLabel =
		typeof item.paramLabel === "string" && item.paramLabel.trim() ? item.paramLabel.trim() : undefined;
	const task = typeof item.task === "string" && item.task.trim() ? item.task.trim() : undefined;
	const downloads =
		typeof item.downloads === "number" && Number.isFinite(item.downloads)
			? Math.max(0, Math.trunc(item.downloads))
			: undefined;
	const files = Array.isArray(item.files)
		? item.files
				.map(entry => {
					if (typeof entry === "string") return entry;
					if (isRecord(entry) && typeof entry.path === "string") return entry.path;
					if (isRecord(entry) && typeof entry.name === "string") return entry.name;
					return undefined;
				})
				.filter((entry): entry is string => Boolean(entry))
		: undefined;

	return {
		repoId,
		infohash,
		magnet,
		sizeBytes,
		sizeLabel,
		seeders,
		leechers,
		license,
		files: files && files.length > 0 ? files : undefined,
		format,
		paramLabel,
		task,
		downloads,
	};
}

function parseBlockChunk(rawChunk: string): PirateFaceSearchResult[] {
	const decodedChunk = decodeHtmlEntities(rawChunk);
	const magnets = [...decodedChunk.matchAll(MAGNET_RE)].map(match => match[0]);
	const hrefRepoMatches = [
		...decodedChunk.matchAll(
			/href=["'](?:https?:\/\/[^/"']+)?\/(?:m|models)\/([A-Za-z0-9._-]+\/[A-Za-z0-9._-]+)["']/gi,
		),
	].map(match => match[1]!);

	const plain = stripHtmlTags(decodedChunk);
	const repoCandidates: string[] = [];
	for (const candidate of hrefRepoMatches) {
		if (isValidRepoIdCandidate(candidate) && !repoCandidates.includes(candidate)) {
			repoCandidates.push(candidate);
		}
	}
	for (const magnet of magnets) {
		const dnRepo = extractMagnetDisplayRepo(magnet);
		if (dnRepo && !repoCandidates.includes(dnRepo)) {
			repoCandidates.push(dnRepo);
		}
	}
	for (const match of plain.matchAll(REPO_ID_SCAN_RE)) {
		const candidate = match[1]!;
		if (isValidRepoIdCandidate(candidate) && !repoCandidates.includes(candidate)) {
			repoCandidates.push(candidate);
		}
	}

	if (repoCandidates.length === 0) return [];

	const magnet = magnets[0];
	const hashMatch = INFOHASH_RE.exec(decodedChunk);
	const infohash = magnet
		? (extractMagnetInfohash(magnet) ?? hashMatch?.[1]?.toLowerCase())
		: hashMatch?.[1]?.toLowerCase();

	const sizeMatch = SIZE_RE.exec(plain);
	const sizeLabel = sizeMatch ? `${sizeMatch[1]} ${sizeMatch[2]!.toUpperCase()}` : undefined;
	const sizeBytes = sizeLabel ? parseHumanSizeToBytes(sizeLabel) : undefined;

	const seedMatch = SEEDERS_LABELED_RE.exec(plain);
	const seedRaw = seedMatch?.[1] ?? seedMatch?.[2] ?? seedMatch?.[3];
	let seeders = seedRaw !== undefined ? Number.parseInt(seedRaw, 10) : undefined;

	const leechMatch = LEECHERS_LABELED_RE.exec(plain);
	const leechRaw = leechMatch?.[1] ?? leechMatch?.[2] ?? leechMatch?.[3];
	const leechers = leechRaw !== undefined ? Number.parseInt(leechRaw, 10) : undefined;

	// Table row fallback (`repo | 4.68 GB | 23 | 2`): pick trailing integer column after size
	if (seeders === undefined && sizeMatch) {
		const afterSize = plain.slice(sizeMatch.index + sizeMatch[0].length);
		const trailingCount = /^\s*[|·•,-]?\s*(\d{1,6})\b/.exec(afterSize);
		if (trailingCount?.[1]) {
			seeders = Number.parseInt(trailingCount[1], 10);
		}
	}

	return repoCandidates.map((repoId, index) => ({
		repoId,
		infohash: index === 0 ? infohash : undefined,
		magnet: index === 0 ? magnet : undefined,
		sizeBytes: index === 0 ? sizeBytes : undefined,
		sizeLabel: index === 0 ? sizeLabel : undefined,
		seeders: index === 0 ? seeders : undefined,
		leechers: index === 0 ? leechers : undefined,
	}));
}

function mergeSearchResults(entries: PirateFaceSearchResult[]): PirateFaceSearchResult[] {
	const byKey = new Map<string, PirateFaceSearchResult>();
	for (const entry of entries) {
		const key = entry.repoId.toLowerCase();
		const existing = byKey.get(key);
		if (!existing) {
			byKey.set(key, { ...entry });
			continue;
		}
		byKey.set(key, {
			repoId: existing.repoId,
			infohash: existing.infohash ?? entry.infohash,
			magnet: existing.magnet ?? entry.magnet,
			sizeBytes: existing.sizeBytes ?? entry.sizeBytes,
			sizeLabel: existing.sizeLabel ?? entry.sizeLabel,
			seeders:
				existing.seeders !== undefined && entry.seeders !== undefined
					? Math.max(existing.seeders, entry.seeders)
					: (existing.seeders ?? entry.seeders),
			leechers: existing.leechers ?? entry.leechers,
			license: existing.license ?? entry.license,
			files: existing.files ?? entry.files,
			format: existing.format ?? entry.format,
			paramLabel: existing.paramLabel ?? entry.paramLabel,
			task: existing.task ?? entry.task,
			downloads: existing.downloads ?? entry.downloads,
			source: existing.source ?? entry.source,
		});
	}
	return [...byKey.values()];
}

/**
 * Parse a Pirate Face `/s/<query>` HTML/plain-text or JSON response into normalized search records.
 */
export function parsePirateFaceSearchResponse(body: string, contentType?: string | null): PirateFaceSearchResult[] {
	const trimmed = body.trim();
	if (!trimmed) return [];

	if (contentType?.includes("application/json") || trimmed.startsWith("{") || trimmed.startsWith("[")) {
		try {
			const parsed: unknown = JSON.parse(trimmed);
			const list: unknown[] = Array.isArray(parsed)
				? parsed
				: isRecord(parsed)
					? Array.isArray(parsed.results)
						? parsed.results
						: Array.isArray(parsed.items)
							? parsed.items
							: Array.isArray(parsed.models)
								? parsed.models
								: Array.isArray(parsed.torrents)
									? parsed.torrents
									: [parsed]
					: [];
			const results: PirateFaceSearchResult[] = [];
			for (const item of list) {
				if (!isRecord(item)) continue;
				const normalized = parseJsonItem(item);
				if (normalized) results.push(normalized);
			}
			return mergeSearchResults(results);
		} catch {
			// Fall through to HTML / plain-text parser if JSON parsing fails.
		}
	}

	// Split HTML table rows / list items / article cards, or newline records for plain text
	const rowBlocks = /<tr\b|<li\b|<article\b/i.test(trimmed)
		? trimmed.split(/(?=<tr\b|<li\b|<article\b)/i)
		: trimmed.split(/\r?\n+/);

	const extracted: PirateFaceSearchResult[] = [];
	for (const block of rowBlocks) {
		if (!block.trim()) continue;
		extracted.push(...parseBlockChunk(block));
	}
	return mergeSearchResults(extracted);
}

/**
 * Search Pirate Face (`https://pirateface.co/s/<query>` and model detail API for exact `org/repo` queries).
 */
export async function searchPirateFace(
	query: string,
	options: SearchPirateFaceOptions = {},
): Promise<PirateFaceSearchResult[]> {
	const trimmedQuery = query.trim();
	if (!trimmedQuery) return [];

	const apiBase = (options.apiBase ?? DEFAULT_PIRATEFACE_API_BASE).replace(/\/+$/, "");
	const fetchFn = options.fetchImpl ?? fetch;
	const timeoutSignal = AbortSignal.timeout(SEARCH_TIMEOUT_MS);
	const signal = options.signal ? AbortSignal.any([options.signal, timeoutSignal]) : timeoutSignal;

	const collected: PirateFaceSearchResult[] = [];

	// If query is an exact `org/model` identifier, opportunistically check `/api/models/<org>/<model>/detail`.
	if (isValidRepoIdCandidate(trimmedQuery)) {
		const [org, model] = trimmedQuery.split("/");
		try {
			const detailRes = await fetchFn(
				`${apiBase}/api/models/${encodeURIComponent(org!)}/${encodeURIComponent(model!)}/detail`,
				{
					headers: { Accept: "application/json" },
					signal,
				},
			);
			if (detailRes.ok) {
				const detailText = await detailRes.text();
				const detailItems = parsePirateFaceSearchResponse(detailText, detailRes.headers.get("content-type"));
				if (detailItems.length > 0) {
					collected.push(...detailItems);
				} else {
					try {
						const rawObj: unknown = JSON.parse(detailText);
						if (isRecord(rawObj)) {
							const withRepo = parseJsonItem({ repoId: trimmedQuery, ...rawObj });
							if (withRepo) collected.push(withRepo);
						}
					} catch {
						// Ignore malformed detail JSON and continue to `/s/<query>`.
					}
				}
			}
		} catch (err) {
			if (options.signal?.aborted) throw err;
		}
	}

	const searchUrl = `${apiBase}/s/${encodeURIComponent(trimmedQuery)}`;
	const response = await fetchFn(searchUrl, {
		headers: {
			Accept: "application/json, text/plain, text/html;q=0.9",
			"User-Agent": "omp-pirateface/0.1.0",
		},
		signal,
	});

	if (!response.ok) {
		if (collected.length > 0) return collected;
		throw new Error(`Pirate Face search failed (HTTP ${response.status} from ${searchUrl})`);
	}

	const body = await response.text();
	collected.push(...parsePirateFaceSearchResponse(body, response.headers.get("content-type")));

	let merged = mergeSearchResults(collected);
	if (options.minSeeders !== undefined && options.minSeeders > 0) {
		const floor = options.minSeeders;
		merged = merged.filter(item => (item.seeders ?? 0) >= floor);
	}

	merged.sort((a, b) => (b.seeders ?? -1) - (a.seeders ?? -1));

	if (options.limit !== undefined && options.limit > 0) {
		merged = merged.slice(0, options.limit);
	}
	return merged;
}

export interface FetchPopularOptions extends SearchPirateFaceOptions {
	category?: PopularCategory;
}

/**
 * Parse `GET /api/home` JSON payload (`spotlights[]`, `makers[]`, and `creator.models[]`).
 */
export function parsePirateFaceHomeResponse(body: string): PirateFaceSearchResult[] {
	const trimmed = body.trim();
	if (!trimmed) return [];

	let parsed: unknown;
	try {
		parsed = JSON.parse(trimmed);
	} catch {
		return [];
	}
	if (!isRecord(parsed)) return [];

	const results: PirateFaceSearchResult[] = [];

	if (Array.isArray(parsed.spotlights)) {
		for (const item of parsed.spotlights) {
			if (!isRecord(item)) continue;
			const normalized = parseJsonItem(item);
			if (normalized) {
				results.push({ ...normalized, source: "spotlight" });
			}
		}
	}

	if (Array.isArray(parsed.makers)) {
		for (const item of parsed.makers) {
			if (!isRecord(item)) continue;
			const normalized = parseJsonItem(item);
			if (normalized) {
				results.push({ ...normalized, source: "maker" });
			}
		}
	}

	if (isRecord(parsed.creator) && Array.isArray(parsed.creator.models)) {
		for (const item of parsed.creator.models) {
			if (!isRecord(item)) continue;
			const normalized = parseJsonItem(item);
			if (normalized) {
				results.push({ ...normalized, source: "spotlight" });
			}
		}
	}

	return mergeSearchResults(results);
}

function isGgufResult(item: PirateFaceSearchResult): boolean {
	if (item.format?.toLowerCase() === "gguf") return true;
	return item.repoId.toLowerCase().includes("gguf");
}

/**
 * Fetch popular and well-seeded models from `pirateface.co` by category.
 */
export async function fetchPopularPirateFaceModels(
	options: FetchPopularOptions = {},
): Promise<PirateFaceSearchResult[]> {
	const category: PopularCategory = options.category ?? "gguf";
	const apiBase = (options.apiBase ?? DEFAULT_PIRATEFACE_API_BASE).replace(/\/+$/, "");
	const fetchFn = options.fetchImpl ?? fetch;
	const timeoutSignal = AbortSignal.timeout(SEARCH_TIMEOUT_MS);
	const signal = options.signal ? AbortSignal.any([options.signal, timeoutSignal]) : timeoutSignal;

	const fetchHome = async (): Promise<PirateFaceSearchResult[]> => {
		const res = await fetchFn(`${apiBase}/api/home`, {
			headers: { Accept: "application/json", "User-Agent": "omp-pirateface/0.1.0" },
			signal,
		});
		if (!res.ok) throw new Error(`HTTP ${res.status} from ${apiBase}/api/home`);
		return parsePirateFaceHomeResponse(await res.text());
	};

	const fetchQuery = async (query: string): Promise<PirateFaceSearchResult[]> => {
		const res = await fetchFn(`${apiBase}/s/${encodeURIComponent(query)}`, {
			headers: { Accept: "application/json, text/plain, text/html;q=0.9", "User-Agent": "omp-pirateface/0.1.0" },
			signal,
		});
		if (!res.ok) throw new Error(`HTTP ${res.status} from ${apiBase}/s/${query}`);
		const items = parsePirateFaceSearchResponse(await res.text(), res.headers.get("content-type"));
		return items.map(item => ({ ...item, source: item.source ?? "search" }));
	};

	const tasks: Array<Promise<PirateFaceSearchResult[]>> = [];
	if (category === "spotlights") {
		tasks.push(fetchHome());
	} else if (category === "gguf") {
		tasks.push(
			fetchQuery("gguf"),
			fetchHome().then(items => items.filter(isGgufResult)),
		);
	} else if (category === "mlx-onnx") {
		tasks.push(fetchQuery("mlx"), fetchQuery("onnx"));
	} else {
		tasks.push(fetchHome(), fetchQuery("gguf"), fetchQuery("mlx"), fetchQuery("onnx"));
	}

	const settled = await Promise.allSettled(tasks);
	const collected: PirateFaceSearchResult[] = [];
	const errors: unknown[] = [];

	for (const outcome of settled) {
		if (outcome.status === "fulfilled") {
			collected.push(...outcome.value);
		} else {
			if (options.signal?.aborted) throw outcome.reason;
			errors.push(outcome.reason);
		}
	}

	if (collected.length === 0 && errors.length === tasks.length && errors.length > 0) {
		const first = errors[0];
		throw first instanceof Error ? first : new Error(String(first));
	}

	let merged = mergeSearchResults(collected);
	if (options.minSeeders !== undefined && options.minSeeders > 0) {
		const floor = options.minSeeders;
		merged = merged.filter(item => (item.seeders ?? 0) >= floor);
	}

	merged.sort((a, b) => (b.seeders ?? -1) - (a.seeders ?? -1));

	if (options.limit !== undefined && options.limit > 0) {
		merged = merged.slice(0, options.limit);
	}
	return merged;
}
