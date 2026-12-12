from modules.online_graph_stream import OnlineGraphStream


def _flow(src, dst, port, byte_count, pkt_count=1):
    return {
        "src_ip": src,
        "dst_ip": dst,
        "dst_port": port,
        "protocol": 6,
        "timestamp": 1_700_000_000_000,
        "byte_count": byte_count,
        "pkt_count": pkt_count,
        "duration": 10,
        "xgb_prob": 0.1,
        "ae_score": 0.2,
        "fusion_score": 0.3,
        "attack_label": 0,
    }


def _stream(window_size):
    return OnlineGraphStream(
        gnn_model=None,
        scalers={
            "host_scaler": None,
            "service_scaler": None,
            "edge_scaler": None,
        },
        window_size=window_size,
    )


def test_stale_edges_nodes_and_observations_leave_the_active_window():
    stream = _stream(window_size=2)
    stream.ingest_flow(_flow("198.51.100.1", "203.0.113.1", 80, 10))
    stale_edge = ("HOST:198.51.100.1", "SERVICE:80/6")
    assert stream.builder.g.has_edge(*stale_edge)

    stream.ingest_flow(_flow("198.51.100.2", "203.0.113.1", 22, 20))
    stream.ingest_flow(_flow("198.51.100.3", "203.0.113.1", 443, 30))

    assert not stream.builder.g.has_edge(*stale_edge)
    assert "HOST:198.51.100.1" not in stream.builder.g
    assert "HOST:198.51.100.2" in stream.builder.g
    assert stream.builder.g.number_of_edges() == 2
    assert stream.edge_observation_counts == {
        ("HOST:198.51.100.2", "SERVICE:22/6"): 1,
        ("HOST:198.51.100.3", "SERVICE:443/6"): 1,
    }


def test_repeated_edge_history_and_aggregates_match_active_flows():
    stream = _stream(window_size=2)
    stream.ingest_flow(_flow("198.51.100.1", "203.0.113.1", 80, 10, 1))
    stream.ingest_flow(_flow("198.51.100.1", "203.0.113.1", 80, 20, 2))
    stream.ingest_flow(_flow("198.51.100.1", "203.0.113.1", 80, 30, 3))

    host = "HOST:198.51.100.1"
    service = "SERVICE:80/6"
    edge = stream.builder.g[host][service]
    assert edge["weight"] == 2
    assert [flow["flow_id"] for flow in edge["flows"]] == [1, 2]
    assert stream.edge_observation_counts[(host, service)] == 2
    assert stream.builder.compute_host_features(host)[1:3] == [50.0, 5.0]
    assert stream.builder.compute_service_features(service)[1:3] == [50.0, 5.0]
    assert stream.builder._seen_flow_ids == {1, 2}


def test_graph_and_builder_memory_are_bounded_by_window_size():
    window_size = 5
    stream = _stream(window_size=window_size)
    for index in range(100):
        stream.ingest_flow(
            _flow(
                f"198.51.100.{index + 1}",
                "203.0.113.1",
                1000 + index,
                index + 1,
            )
        )

    assert len(stream.flow_buffer) == window_size
    assert len(stream.builder._flow_records) == window_size
    assert len(stream.builder._seen_flow_ids) == window_size
    assert sum(
        len(data["flows"])
        for _, _, data in stream.builder.g.edges(data=True)
    ) == window_size
    assert len(stream.builder.host_nodes) == window_size
    assert len(stream.builder.service_nodes) == window_size


def test_reset_clears_graph_and_temporal_state_for_a_source_switch():
    stream = _stream(window_size=2)
    stream.ingest_flow(_flow("198.51.100.1", "203.0.113.1", 80, 10))
    stream.host_states["HOST:198.51.100.1"] = object()
    stream.service_states["SERVICE:80/6"] = object()

    stream.reset()

    assert stream.flow_buffer == []
    assert stream.builder.g.number_of_nodes() == 0
    assert stream.edge_observation_counts == {}
    assert stream.host_states == {}
    assert stream.service_states == {}
    assert stream.next_flow_id == 0
