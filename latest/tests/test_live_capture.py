import pytest
from scapy.layers.inet import IP, TCP

import live_capture


class _FakeExtractor:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def add_packet(self, packet):
        if self.error:
            raise self.error
        return self.result

    def active_flow_count(self):
        return 0


def _interface(name, description):
    class Interface:
        pass

    interface = Interface()
    interface.name = name
    interface.description = description
    interface.network_name = ""
    interface.__str__ = lambda self: name
    return interface


def test_capture_requires_an_explicit_enumerated_interface(monkeypatch):
    monkeypatch.setattr(live_capture, "_get_scapy_ifaces_list", lambda: [])
    with pytest.raises(ValueError, match="selected explicitly"):
        live_capture._resolve_scapy_iface(None)
    with pytest.raises(RuntimeError, match="Npcap"):
        live_capture._resolve_scapy_iface("Npcap Loopback Adapter")


def test_capture_interface_selection_matches_reported_name(monkeypatch):
    interface = _interface("npcap-guid", "Npcap Loopback Adapter")
    monkeypatch.setattr(
        live_capture,
        "_get_scapy_ifaces_list",
        lambda: [(0, interface, "Npcap Loopback Adapter")],
    )
    assert live_capture._resolve_scapy_iface("Npcap Loopback Adapter") is interface


def test_capture_counts_observed_packets_and_reports_flow_finalization(monkeypatch):
    import scapy.sendrecv

    packet = IP(src="198.51.100.1", dst="203.0.113.1") / TCP(sport=1234, dport=5000)
    finalized = {"_src_ip": "198.51.100.1"}
    extractor = _FakeExtractor(result=finalized)
    def sniff_once(**kwargs):
        kwargs["prn"](packet)
        live_capture._stop_event.set()

    monkeypatch.setattr(scapy.sendrecv, "sniff", sniff_once)
    live_capture._stop_event.clear()
    with live_capture._status_lock:
        live_capture.capture_status.update({
            "running": False,
            "packets": 0,
            "ipv4_packets": 0,
            "flows": 0,
            "flows_finalized": 0,
            "errors": 0,
            "last_error": "",
        })

    live_capture._run_capture("Npcap Loopback Adapter", extractor)
    live_capture._stop_event.clear()
    status = live_capture.get_capture_status()
    assert status["packets"] == 1
    assert status["ipv4_packets"] == 1
    assert status["flows"] == 1
    assert status["flows_finalized"] == 1
    assert status["running"] is False
    assert status["last_error"] == ""


def test_capture_processing_errors_are_visible(monkeypatch):
    import scapy.sendrecv

    packet = IP(src="198.51.100.1", dst="203.0.113.1") / TCP(sport=1234, dport=5000)
    def sniff_once(**kwargs):
        kwargs["prn"](packet)
        live_capture._stop_event.set()

    monkeypatch.setattr(scapy.sendrecv, "sniff", sniff_once)
    live_capture._stop_event.clear()
    with live_capture._status_lock:
        live_capture.capture_status.update({
            "running": False,
            "packets": 0,
            "ipv4_packets": 0,
            "errors": 0,
            "last_error": "",
        })

    live_capture._run_capture("Npcap Loopback Adapter", _FakeExtractor(error=ValueError("test error")))
    live_capture._stop_event.clear()
    status = live_capture.get_capture_status()
    assert status["errors"] == 1
    assert status["last_error"] == "test error"
