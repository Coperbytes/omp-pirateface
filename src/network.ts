import * as os from "node:os";

export interface VpnStatus {
	connected: boolean;
	interfaces: string[];
}

const LINUX_VPN_NAME_RE =
	/^(tun|tap|wg|mullvad|nordlynx|proton|tailscale|zt|ppp|ipsec|cscotun|openvpn)[A-Za-z0-9._-]*$/i;
const MACOS_VPN_NAME_RE = /^(utun\d+|wg\d*|ppp\d*|ipsec\d*)$/i;
const WINDOWS_VPN_NAME_RE = /vpn|wireguard|openvpn|mullvad|nord|proton|tailscale|wintun|tap-windows/i;

function hasRoutableAddress(addrs: readonly os.NetworkInterfaceInfo[]): boolean {
	return addrs.some(addr => {
		if (addr.internal) return false;
		if (addr.family === "IPv4") {
			return !addr.address.startsWith("169.254.");
		}
		if (addr.family === "IPv6") {
			return !addr.address.toLowerCase().startsWith("fe80:");
		}
		return false;
	});
}

function isVpnInterfaceName(name: string, addrs: readonly os.NetworkInterfaceInfo[]): boolean {
	if (!hasRoutableAddress(addrs)) return false;
	if (LINUX_VPN_NAME_RE.test(name)) return true;
	if (MACOS_VPN_NAME_RE.test(name)) return true;
	if (WINDOWS_VPN_NAME_RE.test(name)) return true;
	return false;
}

/**
 * Detect whether an active non-internal VPN network interface is currently up.
 */
export function detectVpnStatus(
	interfaces: Record<string, os.NetworkInterfaceInfo[] | undefined> = os.networkInterfaces(),
): VpnStatus {
	const active: string[] = [];
	for (const [name, addrs] of Object.entries(interfaces)) {
		if (!addrs || addrs.length === 0) continue;
		if (isVpnInterfaceName(name, addrs)) {
			active.push(name);
		}
	}
	active.sort((a, b) => a.localeCompare(b));
	return {
		connected: active.length > 0,
		interfaces: active,
	};
}
