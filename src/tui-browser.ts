import {
	type ExtensionCommandContext,
	type ExtensionRows,
	type ExtensionTheme,
	replaceTabs,
	shortenPath,
} from "@oh-my-pi/pi-coding-agent";
import { formatByteSize } from "./config";
import type { PirateFaceService } from "./service";
import type { InstalledLocalModel, LoadedModelProcessState, PirateFaceSearchResult, PopularCategory } from "./types";

export type BrowserTab = "gguf" | "spotlights" | "mlx-onnx" | "installed";

export type LocalBrowserResult =
	| { kind: "remote"; item: PirateFaceSearchResult }
	| { kind: "installed"; model: InstalledLocalModel }
	| undefined;

interface TabSpec {
	id: BrowserTab;
	label: string;
	category?: PopularCategory;
}

const TABS: readonly TabSpec[] = [
	{ id: "gguf", label: "Popular GGUF", category: "gguf" },
	{ id: "spotlights", label: "Spotlights", category: "spotlights" },
	{ id: "mlx-onnx", label: "MLX & ONNX", category: "mlx-onnx" },
	{ id: "installed", label: "Installed" },
];

type BrowserRow =
	| { kind: "remote"; item: PirateFaceSearchResult; installed?: InstalledLocalModel; loaded?: LoadedModelProcessState }
	| { kind: "installed"; model: InstalledLocalModel; loaded?: LoadedModelProcessState };

function sanitizeLine(text: string): string {
	return replaceTabs(text).replace(/[\r\n\0]+/g, " ");
}

function fitToWidth(text: string, width: number): string {
	if (width <= 0) return "";
	if (Bun.stringWidth(text) <= width) return text;
	// Trim plain/ANSI-safe by slicing characters until visible width fits
	let out = "";
	let inEscape = false;
	let visibleWidth = 0;
	for (const ch of text) {
		if (ch === "\x1b") {
			inEscape = true;
			out += ch;
			continue;
		}
		if (inEscape) {
			out += ch;
			if ((ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z")) {
				inEscape = false;
			}
			continue;
		}
		const chWidth = Bun.stringWidth(ch);
		if (visibleWidth + chWidth > Math.max(0, width - 1)) {
			out += "…";
			break;
		}
		out += ch;
		visibleWidth += chWidth;
	}
	return out;
}

function padLine(left: string, right: string, width: number): string {
	const leftW = Bun.stringWidth(left);
	const rightW = Bun.stringWidth(right);
	if (leftW + rightW + 1 >= width) {
		return fitToWidth(`${left} ${right}`, width);
	}
	return `${left}${" ".repeat(width - leftW - rightW)}${right}`;
}

function boxRow(content: string, width: number, theme: ExtensionTheme): string {
	const innerWidth = Math.max(1, width - 4);
	const fitted = fitToWidth(content, innerWidth);
	const pad = Math.max(0, innerWidth - Bun.stringWidth(fitted));
	return `${theme.fg("border", "│")} ${fitted}${" ".repeat(pad)} ${theme.fg("border", "│")}`;
}

/**
 * Interactive TUI browser overlay for discovering popular & spotlighted models
 * from `pirateface.co`, searching live, and managing downloaded local models.
 */
export async function openPirateFaceBrowser(
	ctx: ExtensionCommandContext,
	service: PirateFaceService,
	initialTab: BrowserTab = "gguf",
): Promise<LocalBrowserResult> {
	return ctx.ui.custom<LocalBrowserResult>(
		(ui, theme, _keybindings, done) => {
			let activeTab: BrowserTab = initialTab;
			let loading = false;
			let errorMessage: string | undefined;
			let searchMode = false;
			let searchInput = "";
			let activeSearchQuery = "";
			let selectedIndex = 0;
			let scrollOffset = 0;
			let remoteItems: PirateFaceSearchResult[] = [];
			let installedModels: InstalledLocalModel[] = [];
			let loadedByModelId = new Map<string, LoadedModelProcessState>();
			let installedByRepo = new Map<string, InstalledLocalModel>();
			let fetchController: AbortController | undefined;
			let disposed = false;

			const getRows = (): BrowserRow[] => {
				if (activeTab === "installed" && !activeSearchQuery) {
					return installedModels.map(model => ({
						kind: "installed",
						model,
						loaded: loadedByModelId.get(model.id),
					}));
				}
				return remoteItems.map(item => {
					const installed = installedByRepo.get(item.repoId.toLowerCase());
					return {
						kind: "remote",
						item,
						installed,
						loaded: installed ? loadedByModelId.get(installed.id) : undefined,
					};
				});
			};

			const clampSelection = (rows: BrowserRow[], visibleCount: number): void => {
				if (rows.length === 0) {
					selectedIndex = 0;
					scrollOffset = 0;
					return;
				}
				if (selectedIndex < 0) selectedIndex = 0;
				if (selectedIndex >= rows.length) selectedIndex = rows.length - 1;
				if (selectedIndex < scrollOffset) scrollOffset = selectedIndex;
				if (selectedIndex >= scrollOffset + visibleCount) {
					scrollOffset = selectedIndex - visibleCount + 1;
				}
				if (scrollOffset < 0) scrollOffset = 0;
			};

			const visibleRowBudget = (): number => {
				const rows = ui.size().rows;
				return Math.max(5, Math.min(14, rows - 11));
			};

			const refreshLocalInventory = async (): Promise<void> => {
				const status = await service.listWithStatus();
				installedModels = status.models;
				loadedByModelId = status.loadedByModelId;
				installedByRepo = new Map(status.models.map(model => [model.repoId.toLowerCase(), model]));
			};

			const loadData = async (): Promise<void> => {
				fetchController?.abort();
				const controller = new AbortController();
				fetchController = controller;
				loading = true;
				errorMessage = undefined;
				ui.requestRender();

				try {
					await refreshLocalInventory();
					if (activeSearchQuery) {
						remoteItems = await service.search(activeSearchQuery, {
							limit: 50,
							signal: controller.signal,
						});
					} else if (activeTab !== "installed") {
						const tabSpec = TABS.find(tab => tab.id === activeTab);
						remoteItems = await service.popular(tabSpec?.category ?? "gguf", {
							limit: 50,
							signal: controller.signal,
						});
					}
					if (!controller.signal.aborted && !disposed) {
						selectedIndex = 0;
						scrollOffset = 0;
						loading = false;
						ui.requestRender();
					}
				} catch (err) {
					if (controller.signal.aborted || disposed) return;
					errorMessage = err instanceof Error ? err.message : String(err);
					loading = false;
					ui.requestRender();
				}
			};

			void loadData();

			const view: ExtensionRows = {
				render(width: number): readonly string[] {
					const w = Math.max(40, width);
					const innerWidth = w - 4;
					const visibleCount = visibleRowBudget();
					const rows = getRows();
					clampSelection(rows, visibleCount);

					const lines: string[] = [];
					const topRule = theme.fg("border", `╭${"─".repeat(Math.max(0, w - 2))}╮`);
					const midRule = theme.fg("border", `├${"─".repeat(Math.max(0, w - 2))}┤`);
					const botRule = theme.fg("border", `╰${"─".repeat(Math.max(0, w - 2))}╯`);

					// Header
					lines.push(topRule);
					const titleLeft = theme.bold(theme.fg("accent", "Pirate Face Local Models"));
					const titleRight = theme.fg("dim", sanitizeLine(service.config.apiBase));
					lines.push(boxRow(padLine(titleLeft, titleRight, innerWidth), w, theme));

					// Tabs bar
					const tabParts = TABS.map((tab, idx) => {
						const countBadge = tab.id === "installed" ? ` (${installedModels.length})` : "";
						const label = ` ${idx + 1}:${tab.label}${countBadge} `;
						if (tab.id === activeTab && !activeSearchQuery) {
							return theme.inverse(theme.bold(label));
						}
						return theme.fg("muted", label);
					});
					lines.push(boxRow(tabParts.join(" "), w, theme));

					// Search bar
					if (searchMode) {
						const promptText = `${theme.fg("accent", "Search:")} ${sanitizeLine(searchInput)}${theme.inverse(" ")}`;
						lines.push(boxRow(promptText, w, theme));
					} else if (activeSearchQuery) {
						const queryBadge = `${theme.fg("accent", "Results for:")} ${theme.bold(sanitizeLine(activeSearchQuery))} ${theme.fg("dim", "(Esc to clear)")}`;
						lines.push(boxRow(queryBadge, w, theme));
					} else {
						lines.push(
							boxRow(theme.fg("dim", "Press / to search pirateface.co, Tab to switch categories"), w, theme),
						);
					}

					lines.push(midRule);

					// List area
					if (loading) {
						lines.push(boxRow(theme.fg("accent", "Fetching models from pirateface.co..."), w, theme));
						for (let i = 1; i < visibleCount; i++) {
							lines.push(boxRow("", w, theme));
						}
					} else if (errorMessage) {
						lines.push(boxRow(theme.fg("error", `Error: ${sanitizeLine(errorMessage)}`), w, theme));
						lines.push(boxRow(theme.fg("dim", "Press r to retry or switch to [4:Installed]"), w, theme));
						for (let i = 2; i < visibleCount; i++) {
							lines.push(boxRow("", w, theme));
						}
					} else if (rows.length === 0) {
						const emptyMsg = activeSearchQuery
							? `No torrents found matching "${sanitizeLine(activeSearchQuery)}".`
							: activeTab === "installed"
								? "No models downloaded yet. Switch to [1:Popular GGUF] to download one."
								: "No models returned for this category.";
						lines.push(boxRow(theme.fg("dim", emptyMsg), w, theme));
						for (let i = 1; i < visibleCount; i++) {
							lines.push(boxRow("", w, theme));
						}
					} else {
						const slice = rows.slice(scrollOffset, scrollOffset + visibleCount);
						for (let i = 0; i < visibleCount; i++) {
							const row = slice[i];
							if (!row) {
								lines.push(boxRow("", w, theme));
								continue;
							}
							const actualIdx = scrollOffset + i;
							const isSelected = actualIdx === selectedIndex;
							const cursor = isSelected ? theme.fg("accent", "▸ ") : "  ";

							if (row.kind === "installed") {
								const m = row.model;
								const formatTag = theme.fg("dim", `[${m.format.toUpperCase()}]`);
								const stateTag = row.loaded ? theme.fg("success", " [LOADED]") : theme.fg("dim", " [stopped]");
								const left = `${cursor}${isSelected ? theme.bold(sanitizeLine(m.id)) : sanitizeLine(m.id)} ${formatTag}${stateTag}`;
								const right = theme.fg("dim", formatByteSize(m.sizeBytes));
								lines.push(boxRow(padLine(left, right, innerWidth), w, theme));
							} else {
								const item = row.item;
								const badges: string[] = [];
								if (row.loaded) badges.push(theme.fg("success", "[LOADED]"));
								else if (row.installed) badges.push(theme.fg("accent", "[INSTALLED]"));
								if (item.format) badges.push(theme.fg("dim", `[${item.format.toUpperCase()}]`));
								if (item.paramLabel) badges.push(theme.fg("dim", item.paramLabel));
								const badgeStr = badges.length > 0 ? ` ${badges.join(" ")}` : "";
								const left = `${cursor}${isSelected ? theme.bold(sanitizeLine(item.repoId)) : sanitizeLine(item.repoId)}${badgeStr}`;

								const sizeStr =
									item.sizeLabel ?? (item.sizeBytes !== undefined ? formatByteSize(item.sizeBytes) : "");
								const seedStr =
									item.seeders !== undefined ? theme.fg("success", `▲ ${item.seeders} seeds`) : "";
								const right = [sizeStr ? theme.fg("dim", sizeStr) : "", seedStr].filter(Boolean).join("  ");
								lines.push(boxRow(padLine(left, right, innerWidth), w, theme));
							}
						}
					}

					lines.push(midRule);

					// Selected item detail footer
					const selectedRow = rows[selectedIndex];
					if (selectedRow?.kind === "installed") {
						const m = selectedRow.model;
						const detailLeft = `${theme.bold(sanitizeLine(m.repoId))} · ${shortenPath(m.dir)}`;
						const detailRight = selectedRow.loaded
							? selectedRow.loaded.port > 0
								? `127.0.0.1:${selectedRow.loaded.port}`
								: `omp ${selectedRow.loaded.format} worker`
							: `entry: ${sanitizeLine(m.entrypointFile)}`;
						lines.push(boxRow(padLine(detailLeft, theme.fg("dim", detailRight), innerWidth), w, theme));
					} else if (selectedRow?.kind === "remote") {
						const item = selectedRow.item;
						const metaParts = [
							item.sizeLabel ?? (item.sizeBytes !== undefined ? formatByteSize(item.sizeBytes) : undefined),
							item.seeders !== undefined ? `${item.seeders} seeders` : undefined,
							item.leechers !== undefined ? `${item.leechers} leechers` : undefined,
							item.license,
							item.task,
							item.infohash ? `hash:${item.infohash.slice(0, 12)}` : undefined,
						]
							.filter(Boolean)
							.map(part => sanitizeLine(String(part)));
						lines.push(
							boxRow(
								metaParts.length > 0
									? theme.fg("muted", metaParts.join(" · "))
									: theme.fg("dim", sanitizeLine(item.repoId)),
								w,
								theme,
							),
						);
					} else {
						lines.push(boxRow(theme.fg("dim", "Select a model to download or manage"), w, theme));
					}

					// Keybinding hints
					const countHint = rows.length > 0 ? `${selectedIndex + 1}/${rows.length}` : "0/0";
					const hints = searchMode
						? "Enter Search  Backspace Delete  Esc Cancel"
						: "↑↓/jk Navigate  Enter Select  / Search  Tab/1-4 Category  r Refresh  Esc Close";
					lines.push(boxRow(padLine(theme.fg("dim", hints), theme.fg("dim", countHint), innerWidth), w, theme));
					lines.push(botRule);

					return lines;
				},

				handleInput(data: string): void {
					const rows = getRows();
					const visibleCount = visibleRowBudget();

					if (data === "\x03") {
						done(undefined);
						return;
					}

					if (searchMode) {
						if (data === "\x1b" || data === "\x1b[27u") {
							searchMode = false;
							searchInput = activeSearchQuery;
							ui.requestRender();
							return;
						}
						if (data === "\r" || data === "\n") {
							searchMode = false;
							activeSearchQuery = searchInput.trim();
							void loadData();
							return;
						}
						if (data === "\x7f" || data === "\b") {
							searchInput = searchInput.slice(0, -1);
							ui.requestRender();
							return;
						}
						// Ignore escape sequences while typing in search box
						if (!data.startsWith("\x1b")) {
							const clean = data.replace(/[\r\n\0\t]/g, "");
							if (clean) {
								searchInput += clean;
								ui.requestRender();
							}
						}
						return;
					}

					if (data === "\x1b" || data === "\x1b[27u") {
						if (activeSearchQuery) {
							activeSearchQuery = "";
							searchInput = "";
							void loadData();
							return;
						}
						done(undefined);
						return;
					}

					if (data === "q") {
						done(undefined);
						return;
					}

					if (data === "/") {
						searchMode = true;
						searchInput = activeSearchQuery;
						ui.requestRender();
						return;
					}

					if (data === "r") {
						void loadData();
						return;
					}

					if (data === "\t") {
						const idx = TABS.findIndex(tab => tab.id === activeTab);
						activeTab = TABS[(idx + 1) % TABS.length]!.id;
						activeSearchQuery = "";
						searchInput = "";
						void loadData();
						return;
					}

					if (data === "\x1b[Z") {
						const idx = TABS.findIndex(tab => tab.id === activeTab);
						activeTab = TABS[(idx - 1 + TABS.length) % TABS.length]!.id;
						activeSearchQuery = "";
						searchInput = "";
						void loadData();
						return;
					}

					if (data === "1" || data === "2" || data === "3" || data === "4") {
						const tab = TABS[Number.parseInt(data, 10) - 1];
						if (tab) {
							activeTab = tab.id;
							activeSearchQuery = "";
							searchInput = "";
							void loadData();
						}
						return;
					}

					if (data === "\x1b[A" || data === "k") {
						if (rows.length > 0) {
							selectedIndex = (selectedIndex - 1 + rows.length) % rows.length;
							clampSelection(rows, visibleCount);
							ui.requestRender();
						}
						return;
					}

					if (data === "\x1b[B" || data === "j") {
						if (rows.length > 0) {
							selectedIndex = (selectedIndex + 1) % rows.length;
							clampSelection(rows, visibleCount);
							ui.requestRender();
						}
						return;
					}

					if (data === "\x1b[5~") {
						if (rows.length > 0) {
							selectedIndex = Math.max(0, selectedIndex - visibleCount);
							clampSelection(rows, visibleCount);
							ui.requestRender();
						}
						return;
					}

					if (data === "\x1b[6~") {
						if (rows.length > 0) {
							selectedIndex = Math.min(rows.length - 1, selectedIndex + visibleCount);
							clampSelection(rows, visibleCount);
							ui.requestRender();
						}
						return;
					}

					if (data === "\r" || data === "\n") {
						const current = rows[selectedIndex];
						if (!current) return;
						if (current.kind === "installed") {
							done({ kind: "installed", model: current.model });
						} else if (current.installed) {
							done({ kind: "installed", model: current.installed });
						} else {
							done({ kind: "remote", item: current.item });
						}
					}
				},

				dispose(): void {
					disposed = true;
					fetchController?.abort();
				},
			};

			return view;
		},
		{ overlay: true },
	);
}
