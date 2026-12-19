"""
modules/network_discovery.py
============================
Local network discovery for the dashboard: default gateways, monitored subnets, active
interface profile, LAN neighbour scan, and "is this IP on my LAN" classification.

VISUALIZATION ONLY - does not affect the ML pipeline, detection, or risk scoring.
Extracted from app.py; the module-level state below is owned here and mutated through
the setter functions (or via ``network_discovery.<name>`` from app.py).
"""
import logging
import os
import threading
import time
logger = logging.getLogger(__name__)

_UNSPECIFIED_ADDR = "0.0.0.0"  # nosec B104 - comparison sentinel for "no address", not a socket bind
_active_network_profile_override: Optional[dict] = None

# ---------------------------------------------------------------------------
# Local LAN Monitored Subnet & Host Classification Helper — VISUALIZATION ONLY
# Does NOT affect ML pipeline, detection, or risk scoring in any way.
# ---------------------------------------------------------------------------
import ipaddress as _ipaddress
from typing import Optional, Dict, List, Set, Tuple

_RFC1918_NETWORKS = (
    _ipaddress.IPv4Network("10.0.0.0/8"),
    _ipaddress.IPv4Network("172.16.0.0/12"),
    _ipaddress.IPv4Network("192.168.0.0/16"),
)

_monitored_local_networks: set = set()
_default_gateways: set = set()
_server_local_ip: Optional[str] = None
_current_network_id: Optional[tuple] = None
_last_neighbor_scan_time: float = 0.0


def discover_default_gateways() -> set:
    """Dynamically discover active IPv4 default gateway addresses.

    Uses Scapy routing table and system netstat / route print tables.
    Excludes loopback (127.x.x.x), link-local (169.254.x.x), multicast, 0.0.0.0, and broadcast.
    Zero hardcoded IP addresses.
    """
    gws = set()
    try:
        from scapy.all import conf
        def_route = conf.route.route(_UNSPECIFIED_ADDR)
        if def_route and len(def_route) >= 3:
            gw_candidate = str(def_route[2])
            if gw_candidate and gw_candidate not in (_UNSPECIFIED_ADDR, "127.0.0.1"):
                try:
                    ip_obj = _ipaddress.IPv4Address(gw_candidate)
                    if (
                        not ip_obj.is_loopback
                        and not ip_obj.is_link_local
                        and not ip_obj.is_multicast
                        and not ip_obj.is_unspecified
                    ):
                        gws.add(gw_candidate)
                except Exception:
                    pass
    except Exception:
        pass

    try:
        from scapy.all import conf
        for r in conf.route.routes:
            if len(r) >= 3:
                gw = str(r[2])
                if gw and gw not in (_UNSPECIFIED_ADDR, "127.0.0.1", "255.255.255.255"):
                    try:
                        ip_obj = _ipaddress.IPv4Address(gw)
                        if (
                            not ip_obj.is_loopback
                            and not ip_obj.is_link_local
                            and not ip_obj.is_multicast
                            and not ip_obj.is_unspecified
                        ):
                            gws.add(gw)
                    except Exception:
                        pass
    except Exception:
        pass

    if not gws:
        try:
            import subprocess
            out = subprocess.check_output(
                ["netstat", "-rn"], shell=False, text=True, stderr=subprocess.DEVNULL
            )
            for line in out.splitlines():
                parts = line.strip().split()
                if len(parts) >= 3 and parts[0] == _UNSPECIFIED_ADDR:
                    gw = parts[2]
                    try:
                        ip_obj = _ipaddress.IPv4Address(gw)
                        if (
                            not ip_obj.is_loopback
                            and not ip_obj.is_link_local
                            and not ip_obj.is_multicast
                            and not ip_obj.is_unspecified
                        ):
                            gws.add(gw)
                    except Exception:
                        pass
        except Exception:
            pass

    return gws


def get_default_gateways() -> set:
    """Return the set of dynamically discovered default gateway IP strings."""
    global _default_gateways
    if not _default_gateways:
        if _active_network_profile_override and _active_network_profile_override.get("default_gateway"):
            _default_gateways = {str(_active_network_profile_override["default_gateway"])}
        else:
            _default_gateways = discover_default_gateways()
    return _default_gateways


def set_default_gateways(gateways):
    """Explicitly set or override the default gateway IPs (e.g. for testing or reconfiguration)."""
    global _default_gateways
    _default_gateways = set(str(g) for g in gateways)


def add_default_gateway(gateway: str):
    """Add a gateway IP string to the set of default gateways."""
    _default_gateways.add(str(gateway))


def discover_local_networks() -> set:
    """Dynamically discover IPv4 local LAN subnets from active network interfaces.

    Inspects active network interfaces using psutil and Scapy.
    Constructs IPv4Network objects using interface IPv4 and netmask.
    Excludes loopback (127.0.0.0/8), link-local (169.254.0.0/16), and non-RFC1918 addresses.
    Zero hardcoded IP addresses.
    """
    discovered = set()
    try:
        import psutil
        for iface_name, addrs in psutil.net_if_addrs().items():
            for snic in addrs:
                # AF_INET family is 2
                if getattr(snic, "family", None) == 2:
                    try:
                        ip_obj = _ipaddress.IPv4Address(snic.address)
                        if (
                            any(ip_obj in rfc_net for rfc_net in _RFC1918_NETWORKS)
                            and not ip_obj.is_loopback
                            and not ip_obj.is_link_local
                            and not ip_obj.is_multicast
                            and not ip_obj.is_unspecified
                        ):
                            mask = snic.netmask or "255.255.255.0"
                            net = _ipaddress.IPv4Network(f"{snic.address}/{mask}", strict=False)
                            discovered.add(net)
                    except Exception:
                        pass
    except Exception:
        pass

    try:
        from scapy.all import conf
        scapy_ip = getattr(conf.iface, "ip", None)
        if scapy_ip:
            ip_obj = _ipaddress.IPv4Address(scapy_ip)
            if (
                any(ip_obj in rfc_net for rfc_net in _RFC1918_NETWORKS)
                and not ip_obj.is_loopback
                and not ip_obj.is_link_local
            ):
                netmask = getattr(conf.iface, "netmask", None) or "255.255.255.0"
                discovered.add(_ipaddress.IPv4Network(f"{scapy_ip}/{netmask}", strict=False))
    except Exception:
        pass

    return discovered


def get_monitored_local_networks() -> set:
    """Return the currently monitored local IPv4 networks, discovering if empty."""
    global _monitored_local_networks
    if not _monitored_local_networks:
        _monitored_local_networks = discover_local_networks()
    return _monitored_local_networks


def set_monitored_local_networks(networks):
    """Explicitly set or override the monitored local networks (e.g. for testing or reconfiguration).

    Accepts an iterable of IPv4Network objects or CIDR strings (e.g. ["192.168.1.0/24"]).
    """
    global _monitored_local_networks
    new_set = set()
    for item in networks:
        if isinstance(item, _ipaddress.IPv4Network):
            new_set.add(item)
        elif isinstance(item, str):
            new_set.add(_ipaddress.IPv4Network(item, strict=False))
    _monitored_local_networks = new_set


def add_monitored_local_network(network):
    """Add a network to the monitored local networks."""
    if isinstance(network, _ipaddress.IPv4Network):
        _monitored_local_networks.add(network)
    elif isinstance(network, str):
        _monitored_local_networks.add(_ipaddress.IPv4Network(network, strict=False))


def discover_dns_servers() -> set:
    """Best-effort discovery of configured OS DNS resolver IPs without spawning subprocesses."""
    servers = set()
    try:
        if os.name != "nt" and os.path.exists("/etc/resolv.conf"):
            with open("/etc/resolv.conf", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2 and parts[0].lower() == "nameserver":
                        try:
                            servers.add(str(_ipaddress.ip_address(parts[1])))
                        except ValueError:
                            pass
        elif os.name == "nt":
            import winreg
            base = r"SYSTEM\CurrentControlSet\Services\Tcpip\Parameters\Interfaces"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
                sub_count = winreg.QueryInfoKey(root)[0]
                for i in range(sub_count):
                    try:
                        sub_name = winreg.EnumKey(root, i)
                        with winreg.OpenKey(root, sub_name) as if_key:
                            for val_name in ("NameServer", "DhcpNameServer"):
                                try:
                                    raw, _ = winreg.QueryValueEx(if_key, val_name)
                                    for tok in str(raw).replace(",", " ").split():
                                        ip_obj = _ipaddress.ip_address(tok.strip())
                                        if not ip_obj.is_unspecified:
                                            servers.add(str(ip_obj))
                                except OSError:
                                    pass
                                except ValueError:
                                    pass
                    except OSError:
                        pass
    except Exception:
        pass
    return servers


_PROFILE_CACHE_TTL_S = 5.0
_profile_cache: dict = {"value": None, "t": 0.0}
_profile_lock = threading.Lock()


def invalidate_network_profile_cache() -> None:
    """Forget the cached profile so the next call re-queries the OS (e.g. after a network change)."""
    with _profile_lock:
        _profile_cache["value"] = None
        _profile_cache["t"] = 0.0


def get_active_network_profile() -> dict:
    """Active-network profile, cached for a few seconds.

    Discovering it shells out to netstat/psutil/scapy (~0.3-0.5s). The pipeline asks for it
    several times per cycle (once per flow for a log line), which made a cycle take ~7s.
    Manual env overrides are cheap and are always evaluated fresh.
    """
    if os.environ.get("CYBERGRAPH_SERVER_IP"):
        return _compute_active_network_profile()
    now = time.monotonic()
    with _profile_lock:
        cached = _profile_cache["value"]
        if cached is not None and now - _profile_cache["t"] < _PROFILE_CACHE_TTL_S:
            return dict(cached)
    profile = _compute_active_network_profile()
    with _profile_lock:
        _profile_cache["value"] = profile
        _profile_cache["t"] = time.monotonic()
    return dict(profile)


def _compute_active_network_profile() -> dict:
    """Dynamically determine active network interface, local IPv4, subnet, and default gateway.

    Selection Priority:
    1. Environment overrides: CYBERGRAPH_SERVER_IP, CYBERGRAPH_SUBNET, CYBERGRAPH_GATEWAY, CYBERGRAPH_IFACE
    2. Physical capture interface (matched against lowest metric default route on active non-virtual interface)
    3. Fail-safe validation to prevent auto-authorizing wrong virtual/secondary IPs.
    """
    env_ip = os.environ.get("CYBERGRAPH_SERVER_IP")
    env_subnet = os.environ.get("CYBERGRAPH_SUBNET")
    env_gw = os.environ.get("CYBERGRAPH_GATEWAY")
    env_iface = os.environ.get("CYBERGRAPH_IFACE")

    if env_ip:
        sub_obj = None
        if env_subnet:
            try:
                sub_obj = _ipaddress.IPv4Network(env_subnet, strict=False)
            except Exception:
                sub_obj = _ipaddress.IPv4Network(f"{env_ip}/24", strict=False)
        else:
            sub_obj = _ipaddress.IPv4Network(f"{env_ip}/24", strict=False)

        profile = {
            "iface": env_iface or "Manual-Config",
            "local_ip": env_ip,
            "netmask": "255.255.255.0",
            "local_subnet": sub_obj,
            "default_gateway": env_gw or None,
            "capture_iface": env_iface or "Manual",
            "consistent": True,
        }
        logger.info(
            f"[ACTIVE MONITORING PROFILE - ENV OVERRIDE]\n"
            f"iface={profile['iface']}\n"
            f"capture_iface={profile['capture_iface']}\n"
            f"server_local_ip={profile['local_ip']}\n"
            f"subnet={profile['local_subnet']}\n"
            f"gateway={profile['default_gateway']}\n"
            f"consistent=True"
        )
        return profile

    local_ip = None
    default_gateway = None
    iface_name = None
    netmask = None
    capture_iface_str = "Default"

    # Virtual adapter keywords to exclude from physical capture selection
    virtual_keywords = (
        "virtual", "vethernet", "loopback", "wsl", "host-only",
        "vmware", "virtualbox", "direct virtual", "wan miniport",
        "bluetooth", "teredo", "isatap", "hyper-v", "docker", "vpn"
    )

    candidate_log = []

    # Step 1: Query Scapy conf.iface and conf.route
    scapy_cand_ip = None
    scapy_cand_gw = None
    try:
        from scapy.all import conf
        if hasattr(conf, "iface") and conf.iface:
            capture_iface_str = getattr(conf.iface, "name", str(conf.iface))
            cand_ip = getattr(conf.iface, "ip", None)
            if cand_ip and str(cand_ip) not in (_UNSPECIFIED_ADDR, "127.0.0.1"):
                scapy_cand_ip = str(cand_ip)
        def_route = conf.route.route(_UNSPECIFIED_ADDR)
        if def_route and len(def_route) >= 3:
            if str(def_route[1]) not in (_UNSPECIFIED_ADDR, "127.0.0.1"):
                scapy_cand_ip = str(def_route[1])
            if str(def_route[2]) not in (_UNSPECIFIED_ADDR, "127.0.0.1", "255.255.255.255"):
                scapy_cand_gw = str(def_route[2])
    except Exception as exc:
        logger.debug(f"Scapy route detection exception: {exc}")

    # Step 2: Query system routing table (netstat -rn) to find active default route with lowest metric
    best_route_metric = 999999
    netstat_cand_ip = None
    netstat_cand_gw = None
    try:
        import subprocess
        out = subprocess.check_output(
            ["netstat", "-rn"], shell=False, text=True, stderr=subprocess.DEVNULL
        )
        for line in out.splitlines():
            parts = line.strip().split()
            if len(parts) >= 4 and parts[0] == _UNSPECIFIED_ADDR and parts[1] == _UNSPECIFIED_ADDR:
                gw = parts[2]
                lip = parts[3]
                metric = int(parts[4]) if len(parts) >= 5 and parts[4].isdigit() else 100
                if gw not in (_UNSPECIFIED_ADDR, "127.0.0.1", "255.255.255.255") and lip not in (_UNSPECIFIED_ADDR, "127.0.0.1"):
                    candidate_log.append(f"netstat default route: IP={lip}, GW={gw}, Metric={metric}")
                    if metric < best_route_metric:
                        best_route_metric = metric
                        netstat_cand_gw = gw
                        netstat_cand_ip = lip
    except Exception as exc:
        logger.debug(f"Netstat route detection exception: {exc}")

    # Step 3: Query OS UDP routing table lookup
    sock_cand_ip = None
    try:
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        sip = s.getsockname()[0]
        s.close()
        if sip not in (_UNSPECIFIED_ADDR, "127.0.0.1"):
            sock_cand_ip = sip
            candidate_log.append(f"socket default route query: IP={sock_cand_ip}")
    except Exception:
        pass

    # Step 4: Match with psutil for physical interfaces
    psutil_candidates = []
    try:
        import psutil
        for name, addrs in psutil.net_if_addrs().items():
            is_virtual = any(kw in name.lower() for kw in virtual_keywords)
            for snic in addrs:
                if getattr(snic, "family", None) == 2:  # AF_INET
                    addr_str = snic.address
                    try:
                        ip_obj = _ipaddress.IPv4Address(addr_str)
                        if (
                            not ip_obj.is_loopback
                            and not ip_obj.is_link_local
                            and not ip_obj.is_multicast
                            and not ip_obj.is_unspecified
                            and any(ip_obj in rfc for rfc in _RFC1918_NETWORKS)
                        ):
                            psutil_candidates.append({
                                "name": name,
                                "ip": addr_str,
                                "netmask": snic.netmask or "255.255.255.0",
                                "is_virtual": is_virtual,
                            })
                    except Exception:
                        pass
    except Exception as exc:
        logger.debug(f"psutil detection exception: {exc}")

    for c in psutil_candidates:
        candidate_log.append(f"psutil candidate: name='{c['name']}', IP={c['ip']}, netmask={c['netmask']}, virtual={c['is_virtual']}")

    # Decision logic:
    target_ip = netstat_cand_ip or scapy_cand_ip or sock_cand_ip
    target_gw = netstat_cand_gw or scapy_cand_gw

    selected_cand = None
    if target_ip:
        # First try to find a NON-VIRTUAL psutil candidate matching target_ip
        for c in psutil_candidates:
            if c["ip"] == target_ip and not c["is_virtual"]:
                selected_cand = c
                break
        if not selected_cand:
            for c in psutil_candidates:
                if c["ip"] == target_ip:
                    selected_cand = c
                    break

    # If no match yet, pick first NON-VIRTUAL psutil candidate
    if not selected_cand:
        for c in psutil_candidates:
            if not c["is_virtual"]:
                selected_cand = c
                break

    # Only if absolutely no non-virtual adapter exists, pick first available
    if not selected_cand and psutil_candidates:
        selected_cand = psutil_candidates[0]

    if selected_cand:
        local_ip = selected_cand["ip"]
        iface_name = selected_cand["name"]
        netmask = selected_cand["netmask"]
        default_gateway = target_gw
    else:
        local_ip = target_ip
        default_gateway = target_gw
        iface_name = "Wi-Fi"
        netmask = "255.255.255.0"

    local_subnet = None
    if local_ip:
        mask_to_use = netmask or "255.255.255.0"
        try:
            local_subnet = _ipaddress.IPv4Network(f"{local_ip}/{mask_to_use}", strict=False)
        except Exception:
            local_subnet = _ipaddress.IPv4Network(f"{local_ip}/24", strict=False)

    consistent = True
    if scapy_cand_ip and local_ip:
        consistent = (scapy_cand_ip == local_ip)

    profile = {
        "iface": iface_name or "Wi-Fi",
        "local_ip": local_ip,
        "netmask": netmask or "255.255.255.0",
        "local_subnet": local_subnet,
        "default_gateway": default_gateway,
        "capture_iface": capture_iface_str,
        "consistent": consistent,
    }

    logger.info(
        f"[ACTIVE MONITORING PROFILE]\n"
        f"iface={profile['iface']}\n"
        f"capture_iface={profile['capture_iface']}\n"
        f"server_local_ip={profile['local_ip']}\n"
        f"subnet={profile['local_subnet']}\n"
        f"gateway={profile['default_gateway']}\n"
        f"consistent={profile['consistent']}"
    )
    if candidate_log:
        logger.info("[INTERFACE CANDIDATES EVALUATED]\n" + "\n".join(candidate_log))

    return profile


def discover_lan_neighbors(profile: Optional[dict] = None, arp_output: Optional[str] = None) -> set:
    """Dynamically discover confirmed LAN neighbor/endpoint IPv4 addresses.

    Parses OS neighbor / ARP cache (Windows 'arp -a') for active entries on the local subnet.
    Filters out:
    - Gateway router(s) (Requirement 6)
    - Local server IP (Requirement 4)
    - Broadcast addresses (subnet broadcast, 255.255.255.255) (Requirement 7)
    - Multicast addresses (224.0.0.0/4) (Requirement 7)
    - Subnet network address (Requirement 7)
    - Loopback, link-local, unspecified, and non-unicast MACs
    Zero hardcoded IP addresses.
    """
    discovered = set()
    if profile is None:
        profile = get_active_network_profile()

    local_ip = profile.get("local_ip")
    local_subnet = profile.get("local_subnet")
    default_gw = profile.get("default_gateway")

    if not local_subnet:
        return discovered

    out = arp_output
    if out is None:
        try:
            import subprocess
            out = subprocess.check_output(["arp", "-a"], shell=False, text=True, stderr=subprocess.DEVNULL)
        except Exception:
            out = ""

    if not out:
        return discovered

    current_iface_ip = None
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("Interface:"):
            # e.g. "Interface: 192.168.0.4 --- 0x11"
            parts = line.split()
            if len(parts) >= 2:
                current_iface_ip = parts[1]
            continue

        # If local_ip is known, only accept entries from the active interface's section
        if local_ip and current_iface_ip and current_iface_ip != local_ip:
            continue

        parts = line.split()
        if len(parts) >= 3:
            ip_str = parts[0]
            mac_str = parts[1].lower()
            entry_type = parts[2].lower()

            # Record into ARP MAC map for diagnostic Layer-2 lookup
            _arp_mac_map[ip_str] = mac_str

            try:
                ip_obj = _ipaddress.IPv4Address(ip_str)
            except Exception:
                continue

            # Exclude special/non-host addresses
            if (
                ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_unspecified
                or ip_str == "255.255.255.255"
            ):
                continue

            # Must belong to local monitored subnet
            if ip_obj not in local_subnet:
                continue

            # Exclude network identifier and subnet broadcast
            if ip_obj == local_subnet.network_address or ip_obj == local_subnet.broadcast_address:
                continue

            # Exclude server's own IP (it is added as HOST separately)
            if local_ip and ip_str == local_ip:
                continue

            # Exclude default gateway (Requirement 6)
            if default_gw and ip_str == default_gw:
                continue
            if ip_str in get_default_gateways():
                continue

            # Exclude broadcast/multicast MACs
            if mac_str in ("ff-ff-ff-ff-ff-ff", "00-00-00-00-00-00") or mac_str.startswith("01-00-5e"):
                continue

            # Accept dynamic neighbor entries or valid physical unicast MAC
            if entry_type == "dynamic" or ("-" in mac_str and not mac_str.startswith("01-")):
                discovered.add(ip_str)

    return discovered


_arp_mac_map: Dict[str, str] = {}


_ARP_REFRESH_TTL_S = 10.0
_arp_last_refresh: float = 0.0
_arp_lock = threading.Lock()


def _refresh_arp_table() -> None:
    """Run `arp -a` once and cache every IP -> MAC pair it lists."""
    global _arp_last_refresh
    import subprocess
    try:
        out = subprocess.check_output(["arp", "-a"], shell=False, text=True, stderr=subprocess.DEVNULL)  # nosec B603 B607 - fixed argv, no shell
    except Exception:
        out = ""
    for line in out.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and len(parts[1]) == 17 and ("-" in parts[1] or ":" in parts[1]):
            _arp_mac_map[parts[0]] = parts[1].replace("-", ":").lower()
    _arp_last_refresh = time.monotonic()


def get_mac_for_ip(ip_str: str) -> Optional[str]:
    """Look up Layer-2 MAC address for an IP from cache or the system ARP table.

    External IPs are never in the ARP table, so a miss must NOT run `arp -a` again every time
    (it cost ~0.25s per flow). The table is re-read at most every _ARP_REFRESH_TTL_S seconds.
    """
    clean_ip = str(ip_str).strip()
    mac = _arp_mac_map.get(clean_ip)
    if mac:
        return mac
    with _arp_lock:
        mac = _arp_mac_map.get(clean_ip)
        if mac:
            return mac
        if time.monotonic() - _arp_last_refresh >= _ARP_REFRESH_TTL_S:
            _refresh_arp_table()
    return _arp_mac_map.get(clean_ip)


def is_local_subnet_ip(ip: str) -> bool:
    """Return True if ip belongs to the monitored local subnet and is not gateway or special.

    Validates:
    - Valid IPv4
    - Belongs to dynamically discovered monitored local network
    - NOT default gateway
    - NOT network address or subnet broadcast
    - NOT multicast (224.0.0.0/4), loopback (127.0.0.0/8), link-local (169.254.0.0/16),
      unspecified (0.0.0.0), or general broadcast (255.255.255.255).
    """
    try:
        addr = _ipaddress.ip_address(ip)
        if addr.version != 4:
            return False
        addr_str = str(addr)
        if (
            addr.is_unspecified
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_multicast
            or addr_str == "255.255.255.255"
        ):
            return False

        gateways = get_default_gateways()
        if addr_str in gateways:
            return False

        monitored = get_monitored_local_networks()
        for net in monitored:
            if addr in net:
                if addr == net.network_address or addr == net.broadcast_address:
                    return False
                return True
        return False
    except ValueError:
        return False

