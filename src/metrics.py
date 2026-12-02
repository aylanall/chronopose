"""Prometheus text exposition: фиксированные имена и только ограниченные метки."""
from src.telemetry import performance_metrics


def render_metrics(report, uptime):
    lines = []

    def metric(name, kind, description, samples):
        lines.extend([f"# HELP {name} {description}", f"# TYPE {name} {kind}"])
        lines.extend(f"{name}{labels} {value}" for labels, value in samples)

    def gauge(name, description, value):
        metric("chronopose_" + name, "gauge", description, [("", value)])

    def counter(name, description, value):
        metric("chronopose_" + name + "_total", "counter", description, [("", value)])

    c = report["components"]
    gauge("ready", "Application ready to serve", int(report["ok"]))
    gauge("degraded", "Application operating in degraded mode", int(report["status"] == "degraded"))
    gauge("uptime_seconds", "Process uptime in seconds", round(uptime, 3))
    for component in ("cameras", "imu"):
        gauge(component + "_configured", "Configured sources", len(c[component]))
        gauge(component + "_healthy", "Healthy sources", sum(x["status"] == "healthy" for x in c[component].values()))
    gauge("storage_healthy", "Storage probe succeeded recently", int(c["storage"]["status"] == "healthy"))
    if c["journal"]["status"] != "not_configured":
        gauge("journal_healthy", "Durable event journal is available", int(c["journal"]["status"] == "healthy"))
        disk = c["journal"].get("disk", {})
        if disk:
            gauge("journal_disk_probe_healthy", "Journal disk probe available", int(disk["status"] != "unknown"))
            if "free_bytes" in disk:
                gauge("journal_disk_free_bytes", "Available bytes on journal filesystem", disk["free_bytes"])
                gauge("journal_disk_free_ratio", "Available fraction of journal filesystem", disk["free_ratio"])
            if "backup_age_s" in disk:
                gauge("journal_backup_age_seconds", "Age of latest published backup; -1 if missing",
                      disk["backup_age_s"])
    if c["bus"]["connected"] is not None:
        gauge("bus_connected", "Configured message bus is connected", int(c["bus"]["connected"]))
    for key in ("accepted", "delivered", "failed", "rejected", "queue_depth", "capacity"):
        kind = "counter" if key in ("accepted", "delivered", "failed", "rejected") else "gauge"
        suffix = "_total" if kind == "counter" else ""
        metric("chronopose_delivery_" + key + suffix, kind, "Delivery sink " + key,
               [(f'{{sink="{sink}"}}', values[key]) for sink, values in sorted(c["delivery"].items())])
    metric("chronopose_outbox_oldest_pending_seconds", "gauge", "Age of oldest pending delivery",
           [(f'{{sink="{sink}"}}', values["oldest_pending_s"])
            for sink, values in sorted(c["delivery"].items()) if "oldest_pending_s" in values])
    metric("chronopose_processing_errors_total", "counter", "Pipeline component failures",
           [(f'{{component="{name}"}}', value) for name, value in sorted(c["processing"]["errors"].items())])
    for key in ("clients", "max_clients", "pending", "ingress_capacity", "client_capacity"):
        gauge("websocket_" + key, "WebSocket " + key, c["websocket"][key])
    for key in ("ingress_rejected", "slow_clients_disconnected", "send_timeouts"):
        counter("websocket_" + key, "WebSocket " + key, c["websocket"][key])
    for key in ("handler_errors", "publish_errors"):
        if key in c["bus"]:
            counter("bus_" + key, "Message bus " + key, c["bus"][key])
    return "\n".join(lines) + "\n" + performance_metrics()
