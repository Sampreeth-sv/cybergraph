"""
live_capture.py
===============
AI-Powered Network Traffic Analyzer — LIVE PACKET CAPTURE

Runs Scapy packet sniffing on an explicitly selected interface.
Converts captured packets into the canonical 47 features via FlowExtractor, validates schema,
and appends live flows to live_flows for real-time model inference.
"""

import logging
import threading
import time
from collections import deque
from typing import Optional

from flow_extractor import FlowExtractor


logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
MAX_FLOWS        = 10_000   # rolling window kept in memory
FLUSH_INTERVAL_S = 2.0      # flush expired flows every N seconds
LOG_INTERVAL_S   = 10.0     # print pipeline diagnostics every N seconds

live_flows = deque(maxlen=MAX_FLOWS)

capture_status = {
    "running"           : False,
    "iface"             : None,
    "selected_interface": None,
    "scapy_interface"   : None,
    "packets"           : 0,
    "ipv4_packets"      : 0,
    "active_flows"      : 0,
    "flows_finalized"   : 0,
    "flows"             : 0,
    "errors"            : 0,
    "last_error"        : "",
    "last_packet_time"  : None,
}

_extractor: Optional[FlowExtractor] = None


_flows_lock  = threading.Lock()
_status_lock = threading.Lock()
_stop_event  = threading.Event()


def _register_windows_physical_ifaces_into_scapy():
    """Ensure physical Windows network adapters from Windows IP Helper
    are registered as NetworkInterface_Win instances in Scapy's IFACES.
    """
    try:
        from scapy.interfaces import IFACES
        from scapy.arch.windows import NetworkInterface_Win, get_windows_if_list
        provider = None
        for intf in IFACES.values():
            if hasattr(intf, "provider") and intf.provider:
                provider = intf.provider
                break
        if not provider:
            return

        for item in get_windows_if_list():
            guid = item.get("guid")
            if not guid:
                continue
            name = item.get("name", "")
            desc = item.get("description", "")
            haystack = (name + " " + desc).lower()
            if any(kw in haystack for kw in _EXCLUDED_IFACE_KEYWORDS):
                continue
            ips = [
                ip for ip in item.get("ips", [])
                if ":" not in ip and not ip.startswith("169.254.") and ip not in ("0.0.0.0", "127.0.0.1")
            ]
            if not ips:
                continue

            netw = f"\\Device\\NPF_{guid}"
            if netw not in IFACES:
                win_data = dict(item)
                win_data["network_name"] = netw
                obj = NetworkInterface_Win(provider, win_data)
                IFACES[netw] = obj
    except Exception as exc:
        logger.debug("Could not register physical interfaces into Scapy: %s", exc)


def _get_scapy_ifaces_list():
    try:
        from scapy.interfaces import IFACES
        from scapy.arch import get_if_list
        get_if_list()
        IFACES.reload()
        _register_windows_physical_ifaces_into_scapy()
        result = []
        for i, (guid, intf) in enumerate(IFACES.items()):
            desc = getattr(intf, "description", "") or getattr(intf, "network_name", "") or str(guid)
            result.append((i, intf, desc))
        if result:
            return result
        logger.warning("Scapy returned no capture interfaces from pcap_findalldevs; "
                       "falling back to Windows IP Helper enumeration.")
    except Exception:
        logger.exception("Could not enumerate Scapy capture interfaces.")
    return []


def _get_windows_physical_ifaces():
    """Return a list of (npcap_name, friendly_name, description, ipv4) for
    physical adapters visible to the Windows IP Helper API.

    This fallback works even when Npcap's pcap_findalldevs() restricts the
    enumeration (e.g. non-elevated process, driver quirk).  The result is
    formatted as NPF device paths so Scapy's sniff() can open them directly.
    """
    results = []
    try:
        from scapy.arch.windows import get_windows_if_list
        for entry in get_windows_if_list():
            name = entry.get("name", "")
            desc = entry.get("description", "")
            guid = entry.get("guid", "")
            ips  = entry.get("ips", [])

            # Collect usable IPv4 addresses
            ipv4_addrs = [
                ip for ip in ips
                if ":" not in ip
                and not ip.startswith("169.254.")
                and ip not in ("0.0.0.0", "127.0.0.1")
            ]
            if not ipv4_addrs:
                continue

            # Exclude virtual/loopback adapters by name and description
            haystack = (name + " " + desc).lower()
            if any(kw in haystack for kw in _EXCLUDED_IFACE_KEYWORDS):
                continue

            # Build the Npcap device path from the GUID
            if guid:
                npcap_name = f"\\Device\\NPF_{guid}"
            else:
                npcap_name = name

            results.append({
                "npcap_name": npcap_name,
                "friendly_name": name,
                "description": desc,
                "ipv4": ipv4_addrs[0],
                "guid": guid,
            })
    except Exception as exc:
        logger.debug("Windows IP Helper interface fallback error: %s", exc)
    return results


def _is_wifi_name(text: str) -> bool:
    low = (text or "").lower()
    return any(kw in low for kw in ("wi-fi", "wifi", "wireless", "wlan", "802.11"))


def _is_excluded_adapter_text(text: str) -> bool:
    low = (text or "").lower()
    return any(kw in low for kw in _EXCLUDED_IFACE_KEYWORDS)


def list_interfaces() -> list:
    raw = _get_scapy_ifaces_list()
    result = []
    seen = set()
    for i, iface_obj, desc in raw:
        name_str = iface_obj if isinstance(iface_obj, str) else str(iface_obj)
        if _is_excluded_adapter_text(name_str + " " + str(desc)):
            continue
        result.append((i, name_str, desc))
        seen.add(name_str)
        seen.add(desc)

    # Augment with physical adapters from Windows IP Helper if not already present
    win_ifaces = _get_windows_physical_ifaces()
    curr_idx = len(result)
    for entry in win_ifaces:
        npcap_name = entry["npcap_name"]
        friendly = entry["friendly_name"]
        desc = entry["description"]
        display_desc = f"{desc} ({entry['ipv4']})"
        if _is_excluded_adapter_text(friendly + " " + desc):
            continue
        if npcap_name not in seen and friendly not in seen and desc not in seen:
            result.append((curr_idx, npcap_name, display_desc))
            seen.add(npcap_name)
            seen.add(friendly)
            seen.add(desc)
            seen.add(display_desc)
            curr_idx += 1
    return result


def get_capture_status() -> dict:
    with _status_lock:
        return dict(capture_status)


def record_capture_error(error: str, selected_interface: Optional[str] = None):
    with _status_lock:
        capture_status["last_error"] = str(error)
        if selected_interface is not None:
            capture_status["iface"] = selected_interface
            capture_status["selected_interface"] = selected_interface


# Interface descriptions/names that indicate non-physical or unavailable adapters.
_EXCLUDED_IFACE_KEYWORDS = (
    "loopback",
    "bluetooth",
    "teredo",
    "isatap",
    "hyper-v",
    "hyper_v",
    "docker",
    "vpn",
    "tailscale",
    "wsl",
    "vethernet",
    "virtual",
    "wan miniport",
    "wi-fi direct",
    "wfd",
)

# Link-local addresses are auto-configured on interfaces that are present but
# not actually participating in a real physical network.
_LINK_LOCAL_PREFIX = "169.254."


def _interface_is_physical_candidate(iface_obj) -> bool:
    """Return True when the interface looks like a physical network adapter.

    Excludes loopback, Bluetooth, VPN/tunnel, virtual adapters (WAN Miniport,
    Wi-Fi Direct, VMWare/VirtualBox/VirtualBox/Virtual), and link-local
    (169.254.x.x, typically self-assigned on disconnected interfaces).
    """
    name_str = str(getattr(iface_obj, "name", "") or getattr(iface_obj, "network_name", "") or "")
    desc_str = str(getattr(iface_obj, "description", "") or "")
    haystack = (name_str + " " + desc_str).lower()
    if not name_str and not desc_str:
        return False
    for keyword in _EXCLUDED_IFACE_KEYWORDS:
        if keyword in haystack:
            return False
    try:
        ip_addr = str(getattr(iface_obj, "ip", "") or "")
    except Exception:
        return False
    if not ip_addr or ip_addr.startswith("169.254.") or ip_addr in ("127.0.0.1", "0.0.0.0"):
        return False
    return True


def _interface_ip(iface_obj) -> Optional[str]:
    try:
        return str(getattr(iface_obj, "ip", "") or "")
    except Exception:
        return None


def detect_active_interface():
    """Automatically select the machine's active physical network interface.

    Strategy:
      1. Ask Scapy for the current default route endpoint and match against
         Scapy-visible (Npcap-bound) physical interfaces.
      2. Fall back to the Windows IP Helper API (get_windows_if_list) which
         sees all adapters regardless of Npcap binding state.  The returned
         GUID is formatted as a ``\\Device\\NPF_{GUID}`` path that Scapy's
         sniff() can open directly.
      3. Fall back to the socket trick (connect to 8.8.8.8) to find the
         outbound IP and match it against Windows IP Helper adapters.

    Returns:
        A Scapy-compatible interface identifier string, or None when no
        physical interface could be identified.
    """
    # ── Step 1: Scapy route table (works when pcap_findalldevs sees the NIC) ──
    default_ip = None
    try:
        from scapy.all import conf
        def_route = conf.route.route("0.0.0.0")
        if def_route and len(def_route) >= 3:
            candidate = str(def_route[1]) or ""
            if candidate and candidate not in ("0.0.0.0", "127.0.0.1"):
                default_ip = candidate
    except Exception as exc:
        logger.debug("Scapy route table query failed: %s", exc)

    # Enumerate Scapy-visible physical interfaces
    scapy_candidates = []
    try:
        from scapy.interfaces import IFACES
        from scapy.arch import get_if_list
        get_if_list()
        IFACES.reload()
        for _i, intf in IFACES.items():
            if not _interface_is_physical_candidate(intf):
                continue
            ip_addr = _interface_ip(intf)
            iface_name = str(
                getattr(intf, "name", "")
                or getattr(intf, "network_name", "")
                or str(intf)
            )
            scapy_candidates.append((iface_name, intf, ip_addr))
    except Exception as exc:
        logger.debug("Scapy interface enumeration error: %s", exc)

    # Match by Wi-Fi + IP, then IP, then Wi-Fi, then first physical candidate
    selected = None
    if default_ip and scapy_candidates:
        for _name, _intf, ip_addr in scapy_candidates:
            desc = str(getattr(_intf, "description", "") or "")
            if ip_addr and ip_addr == default_ip and _is_wifi_name(_name + " " + desc):
                selected = _name
                break
        if selected is None:
            for _name, _intf, ip_addr in scapy_candidates:
                if ip_addr and ip_addr == default_ip:
                    selected = _name
                    break
    if selected is None and scapy_candidates:
        for _name, _intf, _ip_addr in scapy_candidates:
            desc = str(getattr(_intf, "description", "") or "")
            if _is_wifi_name(_name + " " + desc):
                selected = _name
                break
        if selected is None and len(scapy_candidates) == 1:
            selected = scapy_candidates[0][0]

        if selected is None and scapy_candidates:
            selected = scapy_candidates[0][0]

        if selected is not None:
        # Resolve Scapy's friendly interface name to its Npcap device path.
            win_ifaces = _get_windows_physical_ifaces()

            selected_ip = next((ip for name, _intf, ip in scapy_candidates if name == selected),None ,)

            matched = None

            # Prefer matching by IP address.
            if selected_ip:
                matched = next(
                (entry for entry in win_ifaces
                 if entry["ipv4"] == selected_ip),
                None,
            )

             # Otherwise, match by interface name or description.
            if matched is None:
                matched = next(
                (entry for entry in win_ifaces
                 if selected.lower() in (
                     entry["friendly_name"].lower(),
                     entry["description"].lower(),
                     entry["npcap_name"].lower(),
                 )),
                None,
            )

            if matched:
                selected = matched["npcap_name"]

        logger.info("Auto-selected Scapy interface: %s", selected)
        return selected
    # ── Step 2: Windows IP Helper fallback ────────────────────────────────────
    # get_windows_if_list() uses the Windows IP Helper API and sees adapters
    # even when Npcap's pcap_findalldevs() restricts enumeration.
    win_ifaces = _get_windows_physical_ifaces()
    if not win_ifaces:
        logger.warning("No physical capture interface could be auto-detected.")
        return None

    # ── Step 3: Prefer the Wi-Fi adapter whose IPv4 matches the outbound route ─
    outbound_ip = default_ip
    if not outbound_ip:
        try:
            import socket as _sock
            s = _sock.socket(_sock.AF_INET, _sock.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            outbound_ip = s.getsockname()[0]
            s.close()
            if outbound_ip in ("0.0.0.0", "127.0.0.1"):
                outbound_ip = None
        except Exception:
            outbound_ip = None

    if outbound_ip:
        for entry in win_ifaces:
            if entry["ipv4"] == outbound_ip and _is_wifi_name(entry["friendly_name"] + " " + entry["description"]):
                selected = entry["npcap_name"]
                logger.info(
                    "Auto-selected Wi-Fi interface via Windows IP Helper: "
                    "%s (%s, IP %s)",
                    selected, entry["description"], entry["ipv4"],
                )
                return selected
        for entry in win_ifaces:
            if entry["ipv4"] == outbound_ip:
                selected = entry["npcap_name"]
                logger.info(
                    "Auto-selected physical interface via Windows IP Helper: "
                    "%s (%s, IP %s)",
                    selected, entry["description"], entry["ipv4"],
                )
                return selected

    for entry in win_ifaces:
        if _is_wifi_name(entry["friendly_name"] + " " + entry["description"]):
            selected = entry["npcap_name"]
            logger.info(
                "Auto-selected Wi-Fi Windows IP Helper interface: %s (%s, IP %s)",
                selected, entry["description"], entry["ipv4"],
            )
            return selected

    # Take the first usable Windows IP Helper candidate
    entry = win_ifaces[0]
    selected = entry["npcap_name"]
    logger.info(
        "Auto-selected first Windows IP Helper interface: %s (%s, IP %s)",
        selected, entry["description"], entry["ipv4"],
    )
    return selected


def _resolve_scapy_iface(selected: Optional[str]):
    if selected is None:
        raise ValueError("A capture interface must be selected explicitly.")
    raw = _get_scapy_ifaces_list()
    for _i, iface_obj, desc in raw:
        if isinstance(iface_obj, str):
            if selected in (iface_obj, desc):
                return iface_obj
        else:
            intf_name = getattr(iface_obj, "name", "")
            intf_desc = getattr(iface_obj, "description", "")
            intf_network = getattr(iface_obj, "network_name", "")
            candidates = {intf_name, intf_desc, intf_network, str(iface_obj), desc}
            if selected in candidates:
                return iface_obj

    # Check against Windows IP Helper physical interfaces (friendly name, desc, etc.)
    win_ifaces = _get_windows_physical_ifaces()
    for entry in win_ifaces:
        candidates = {
            entry["npcap_name"],
            entry["friendly_name"],
            entry["description"],
            entry["guid"],
            f"{entry['description']} ({entry['ipv4']})",
        }
        if selected in candidates:
            return entry["npcap_name"]

    # NPF path passthrough: if the caller supplies a \Device\NPF_{GUID} path
    # (returned by _get_windows_physical_ifaces / detect_active_interface), use
    # it directly.  Scapy's sniff() can open an interface by its NPF device path
    # even when pcap_findalldevs() didn't enumerate it in this process.
    if selected and (
        selected.startswith("\\Device\\NPF_") or selected.startswith(r"\Device\NPF_")
    ):
        logger.info(
            "Interface %r not in Scapy IFACES enumeration; using NPF path directly.", selected
        )
        return selected

    available = [desc for _i, _iface, desc in raw]
    if not available:
        raise RuntimeError("Scapy could not enumerate capture interfaces; verify Npcap is installed.")
    raise ValueError(
        "Configured capture interface {!r} was not found. Available interfaces: {}".format(
            selected, ", ".join(available)
        )
    )



def _process_flow(feature_dict: dict):
    feature_dict["_capture_time"] = time.time()

    with _flows_lock:
        live_flows.append(feature_dict)

    with _status_lock:
        capture_status["flows"] += 1
        capture_status["flows_finalized"] += 1



def _run_flush(extractor: FlowExtractor):
    while not _stop_event.is_set():
        time.sleep(FLUSH_INTERVAL_S)
        if _stop_event.is_set():
            break

        try:
            expired = extractor.flush_expired()
        except Exception as exc:
            logger.exception("Flow timeout finalization failed: %s", exc)
            with _status_lock:
                capture_status["errors"] += 1
                capture_status["last_error"] = str(exc)
            expired = []

        n = len(expired)
        if n:
            with _status_lock:
                capture_status["active_flows"] = extractor.active_flow_count()
            for flow_feat in expired:
                _process_flow(flow_feat)


def _run_capture(scapy_iface, extractor: FlowExtractor):
    with _status_lock:
        capture_status["running"] = True
        capture_status["scapy_interface"] = str(scapy_iface)

    def _handle_packet(pkt):
        packet_time = time.time()
        with _status_lock:
            capture_status["packets"] += 1
            capture_status["last_packet_time"] = packet_time
        try:
            from scapy.layers.inet import IP
            if IP in pkt:
                with _status_lock:
                    capture_status["ipv4_packets"] += 1
            result = extractor.add_packet(pkt)
            with _status_lock:
                capture_status["active_flows"] = extractor.active_flow_count()
        except Exception as exc:
            logger.exception("Captured packet could not be added to a flow.")
            with _status_lock:
                capture_status["errors"] += 1
                capture_status["last_error"] = str(exc)
            return
        if result is not None:
            _process_flow(result)

    def _stop_filter(_):
        return _stop_event.is_set()

    sniff_kwargs = dict(
        prn=_handle_packet,
        store=False,
        stop_filter=_stop_filter,
        timeout=1.0,
    )
    if scapy_iface is not None:
        sniff_kwargs["iface"] = scapy_iface

    try:
        from scapy.sendrecv import sniff
        while not _stop_event.is_set():
            sniff(**sniff_kwargs)
    except Exception as exc:
        err_msg = str(exc)
        if "permission" in err_msg.lower() or "admin-only" in err_msg.lower():
            err_msg = "Npcap permission denied: Run CyberGraph as Administrator to capture physical packets."
        logger.exception("Packet capture failed on interface %s: %s", scapy_iface, err_msg)
        with _status_lock:
            capture_status["errors"] += 1
            capture_status["last_error"] = err_msg
    finally:
        with _status_lock:
            capture_status["running"] = False


_capture_thread: Optional[threading.Thread] = None
_flush_thread:   Optional[threading.Thread] = None


def start_capture(iface: Optional[str] = None):
    global _capture_thread, _flush_thread, _extractor

    if _capture_thread and _capture_thread.is_alive():
        raise RuntimeError("Packet capture is already running.")
    _stop_event.clear()
    _extractor = FlowExtractor()

    if iface is None:
        iface = detect_active_interface()
        if iface is None:
            raise RuntimeError("Could not auto-detect a physical capture interface.")

    scapy_iface = _resolve_scapy_iface(iface)
    friendly_name = str(iface)
    try:
        for entry in _get_windows_physical_ifaces():
            if str(iface) in (entry["npcap_name"], entry["friendly_name"], entry["guid"]) or str(scapy_iface) == entry["npcap_name"]:
                friendly_name = f"{entry['description']}"
                break
    except Exception:
        pass

    with _status_lock:
        capture_status["running"] = False
        capture_status["iface"] = iface
        capture_status["selected_interface"] = iface
        capture_status["friendly_name"] = friendly_name
        capture_status["scapy_interface"] = str(scapy_iface)
        capture_status["last_error"] = ""

    _flush_thread = threading.Thread(target=_run_flush, args=(_extractor,), daemon=True, name="FlowFlushThread")
    _flush_thread.start()

    _capture_thread = threading.Thread(target=_run_capture, args=(scapy_iface, _extractor), daemon=True, name="LiveCaptureThread")
    _capture_thread.start()
    logger.info("Live capture thread launched.")



def stop_capture():
    _stop_event.set()

    for t in (_capture_thread, _flush_thread):
        if t and t.is_alive():
            t.join(timeout=10)

    # Do not drain while either thread is still running.
    if any(t and t.is_alive() for t in (_capture_thread, _flush_thread)):
        logger.warning("Capture threads are still running; remaining flows were not drained.")
        return

    if _extractor is not None:
        remaining = _extractor.drain_all()

        if remaining:
            with _status_lock:
                capture_status["active_flows"] = _extractor.active_flow_count()

            for flow_feat in remaining:
                _process_flow(flow_feat)

        logger.info("Capture stopped. Finalized %d remaining flows.", len(remaining))
