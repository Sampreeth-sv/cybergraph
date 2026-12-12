"""Submit canonical synthetic flow records to the admin-only test pipeline."""

import argparse
import os
import random
import time

import requests

from modules.feature_schema_validator import FeatureSchemaValidator
from train_xgboost_ae import FEATURE_COLS


DEFAULT_BASE_URL = os.environ.get("CYBERGRAPH_URL", "http://127.0.0.1:5000").rstrip("/")
ATTACK_CATEGORIES = (
    "DoS",
    "Reconnaissance",
    "Exploit",
    "Backdoor",
    "Fuzzer",
    "Benign",
)


def generate_attack_flow(attack_type="DoS"):
    """Generate a full-schema record; the model, not this function, decides risk."""
    if attack_type not in ATTACK_CATEGORIES:
        raise ValueError("Unsupported synthetic category: {}".format(attack_type))

    if attack_type == "DoS":
        dst_port, packets, byte_count, duration, flags = (
            80, random.randint(100, 500), random.randint(5000, 30000),
            random.randint(10, 100), 2,
        )
    elif attack_type == "Reconnaissance":
        dst_port, packets, byte_count, duration, flags = (
            random.choice((21, 22, 23, 80, 443, 3389)),
            random.randint(1, 5), random.randint(60, 500),
            random.randint(1, 25), 2,
        )
    elif attack_type == "Exploit":
        dst_port, packets, byte_count, duration, flags = (
            445, random.randint(10, 80), random.randint(2000, 20000),
            random.randint(50, 1500), 24,
        )
    elif attack_type == "Backdoor":
        dst_port, packets, byte_count, duration, flags = (
            4444, random.randint(5, 40), random.randint(500, 8000),
            random.randint(100, 5000), 24,
        )
    elif attack_type == "Fuzzer":
        dst_port, packets, byte_count, duration, flags = (
            random.choice((80, 443, 8080)),
            random.randint(20, 120), random.randint(1500, 16000),
            random.randint(20, 900), 24,
        )
    else:
        dst_port, packets, byte_count, duration, flags = (
            443, random.randint(5, 25), random.randint(400, 4000),
            random.randint(50, 1000), 16,
        )

    source_ip = "198.51.100.{}".format(random.randint(10, 250))
    destination_ip = "203.0.113.10"
    source_port = random.randint(49152, 65535)
    outgoing_packets = max(1, packets // 4)
    outgoing_bytes = max(60, byte_count // 4)
    duration_seconds = max(duration / 1000.0, 0.001)
    flow = {feature: 0.0 for feature in FEATURE_COLS}
    flow.update({
        "L4_SRC_PORT": float(source_port),
        "L4_DST_PORT": float(dst_port),
        "PROTOCOL": 6.0,
        "L7_PROTO": 91.0 if dst_port == 443 else (7.0 if dst_port in (80, 8080) else 0.0),
        "IN_BYTES": float(byte_count),
        "IN_PKTS": float(packets),
        "OUT_BYTES": float(outgoing_bytes),
        "OUT_PKTS": float(outgoing_packets),
        "TCP_FLAGS": float(flags),
        "CLIENT_TCP_FLAGS": float(flags),
        "SERVER_TCP_FLAGS": 16.0 if flags == 2 else 0.0,
        "FLOW_DURATION_MILLISECONDS": float(duration),
        "DURATION_IN": float(duration),
        "DURATION_OUT": float(duration / 2),
        "LONGEST_FLOW_PKT": float(max(60, min(1500, byte_count / max(packets, 1)))),
        "SHORTEST_FLOW_PKT": 40.0,
        "MIN_IP_PKT_LEN": 40.0,
        "MAX_IP_PKT_LEN": 1500.0 if attack_type in ("Exploit", "Fuzzer") else 1200.0,
        "SRC_TO_DST_SECOND_BYTES": float(byte_count / duration_seconds),
        "DST_TO_SRC_SECOND_BYTES": float(outgoing_bytes / duration_seconds),
        "RETRANSMITTED_IN_BYTES": 0.0,
        "RETRANSMITTED_IN_PKTS": 0.0,
        "RETRANSMITTED_OUT_BYTES": 0.0,
        "RETRANSMITTED_OUT_PKTS": 0.0,
        "SRC_TO_DST_AVG_THROUGHPUT": float(byte_count * 8 / duration_seconds),
        "DST_TO_SRC_AVG_THROUGHPUT": float(outgoing_bytes * 8 / duration_seconds),
        "NUM_PKTS_UP_TO_128_BYTES": float(packets),
        "NUM_PKTS_128_TO_256_BYTES": 0.0,
        "NUM_PKTS_256_TO_512_BYTES": 0.0,
        "NUM_PKTS_512_TO_1024_BYTES": 0.0,
        "NUM_PKTS_1024_TO_1514_BYTES": 0.0,
        "TCP_WIN_MAX_IN": 65535.0,
        "TCP_WIN_MAX_OUT": 65535.0,
        "SRC_TO_DST_IAT_MIN": 0.1,
        "SRC_TO_DST_IAT_MAX": float(duration / max(packets, 1)),
        "SRC_TO_DST_IAT_AVG": float(duration / max(packets, 1)),
        "SRC_TO_DST_IAT_STDDEV": 0.5,
        "DST_TO_SRC_IAT_MIN": 0.1,
        "DST_TO_SRC_IAT_MAX": float(duration / max(outgoing_packets, 1)),
        "DST_TO_SRC_IAT_AVG": float(duration / max(outgoing_packets, 1)),
        "DST_TO_SRC_IAT_STDDEV": 0.5,
    })
    flow.update({
        "_src_ip": source_ip,
        "_dst_ip": destination_ip,
        "_src_port": source_port,
        "_dst_port": dst_port,
        "_protocol": 6,
        "_byte_count": byte_count,
        "_pkt_count": packets,
        "_duration": duration,
        "_timestamp": time.time() * 1000.0,
        "_source_type": "SYNTHETIC_FLOW",
        "label_enc": 0,
    })

    valid, errors, _ = FeatureSchemaValidator().validate_schema(flow)
    if not valid or errors:
        raise ValueError("Generated flow did not match the canonical schema: {}".format(errors))
    return attack_type, flow


def run_simulation(num_steps=1, category=None, base_url=DEFAULT_BASE_URL):
    if not 1 <= num_steps <= 10:
        raise ValueError("Synthetic test batch size must be between 1 and 10.")
    token = os.environ.get("CYBERGRAPH_ADMIN_TOKEN")
    if not token:
        raise RuntimeError("Set CYBERGRAPH_ADMIN_TOKEN before running synthetic inference.")

    selected = [
        category or random.choice(ATTACK_CATEGORIES)
        for _ in range(num_steps)
    ]
    flows = [generate_attack_flow(attack_type)[1] for attack_type in selected]

    with requests.Session() as session:
        csrf_response = session.get(
            base_url + "/api/auth/csrf",
            timeout=10,
        )
        csrf_response.raise_for_status()
        csrf_token = csrf_response.json()["csrf_token"]
        login = session.post(
            base_url + "/api/auth/login",
            json={"token": token},
            headers={"X-CSRF-Token": csrf_token},
            timeout=10,
        )
        login.raise_for_status()

        csrf_response = session.get(
            base_url + "/api/auth/csrf",
            timeout=10,
        )
        csrf_response.raise_for_status()
        csrf_token = csrf_response.json()["csrf_token"]
        response = session.post(
            base_url + "/api/testing/synthetic_flows",
            json={"flows": flows},
            headers={"X-CSRF-Token": csrf_token},
            timeout=60,
        )
        response.raise_for_status()
        result = response.json()

    print(
        "Submitted {} SYNTHETIC_FLOW record(s); the dashboard shows actual model output.".format(
            result["processed"]
        )
    )
    if result.get("model_results"):
        print("Latest inference:", result["model_results"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1, help="Synthetic records (1-10).")
    parser.add_argument(
        "--category",
        choices=ATTACK_CATEGORIES,
        help="Feature profile; omit to select profiles randomly.",
    )
    parser.add_argument("--url", default=DEFAULT_BASE_URL, help="CyberGraph base URL.")
    args = parser.parse_args()
    run_simulation(num_steps=args.count, category=args.category, base_url=args.url.rstrip("/"))


if __name__ == "__main__":
    main()
