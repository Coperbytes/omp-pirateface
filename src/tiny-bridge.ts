import { tinyModelClient } from "@oh-my-pi/pi-coding-agent";
import type { TinyWorkerBridge } from "./runtime";

/**
 * Default bridge connecting the Pirate Face plugin runtime to OMP's built-in
 * daemon-managed ONNX (`worker.ts`) and MLX (`mlx-server.py`) workers.
 */
export function createOmpTinyWorkerBridge(): TinyWorkerBridge {
	return {
		async loadDirectory({ modelKey, dir, backend, signal, onProgress }) {
			const res = await tinyModelClient.loadLocalDirectory(
				{ modelKey, dir, backend },
				{
					signal,
					onProgress: event => {
						if (event.status === "ready") {
							onProgress?.(`OMP ${backend.toUpperCase()} worker ready for "${modelKey}".`);
						} else if (event.file) {
							const pct = event.progress !== undefined ? ` (${event.progress.toFixed(0)}%)` : "";
							onProgress?.(`Loading ${event.file}${pct}`);
						} else if (event.name) {
							onProgress?.(`${event.status}: ${event.name}`);
						}
					},
				},
			);
			if (!res.ok) {
				throw new Error(res.error ?? `Failed to load ${backend.toUpperCase()} model "${modelKey}"`);
			}
		},
		async chatDirectory({ modelKey, dir, backend, messages, maxTokens, signal }) {
			return tinyModelClient.chatLocalDirectory({ modelKey, dir, backend }, messages, { maxTokens, signal });
		},
	};
}
