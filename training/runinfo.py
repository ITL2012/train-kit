"""Run debug banner — system + run stats printed at the top of every run.

Designed for Kaggle TPU sessions but degrades gracefully anywhere: /proc/meminfo
may be absent (falls back to psutil), network may be restricted (IP/geo report
'unavailable'), and every field is individually try/except-guarded so the banner
can never crash a run. The host-RAM stat is called out because it gates Engram
table offloading (a 12B bf16 table needs ~22 GiB of host RAM).
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import shutil
import socket


def _net_geo(timeout: float = 5.0) -> dict:
    """Best-effort external IP + geolocation. Internet-disabled kernels report
    'unavailable'. Never raises. Fallback chain: ipapi.co (HTTPS, ip+geo in one
    call) -> ipify (IP only) -> ip-api.com (free tier is HTTP-only, so http)."""
    import urllib.request
    out = {"ip": "unavailable", "geo": "unavailable"}

    def _get(url):
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())

    # primary: ipapi.co returns ip + city/region/country/org/timezone in one call
    try:
        d = _get("https://ipapi.co/json/")
        if d.get("ip"):
            out["ip"] = d["ip"]
        if d.get("city") or d.get("country_name"):
            out["geo"] = (str(d.get("city", "?")) + ", " + str(d.get("region", "?")) +
                          ", " + str(d.get("country_name", "?")) + " | tz " +
                          str(d.get("timezone", "?")) + " | " + str(d.get("org", "?")))
    except Exception:
        pass
    # fallback IP: ipify
    if out["ip"] == "unavailable":
        try:
            ip = _get("https://api.ipify.org?format=json").get("ip")
            if ip:
                out["ip"] = ip
        except Exception:
            pass
    # fallback geo: ip-api.com (free tier is HTTP-only)
    if out["geo"] == "unavailable" and out["ip"] != "unavailable":
        try:
            g = _get("http://ip-api.com/json/" + out["ip"] +
                     "?fields=status,city,regionName,country,isp,as,timezone")
            if g.get("status") == "success":
                out["geo"] = (str(g.get("city", "?")) + ", " + str(g.get("regionName", "?")) +
                              ", " + str(g.get("country", "?")) + " | tz " +
                              str(g.get("timezone", "?")) + " | " + str(g.get("isp", "?")) +
                              " [" + str(g.get("as", "?")) + "]")
        except Exception:
            pass
    return out


def _host_ram() -> dict:
    """Total / available / used host RAM in GiB. /proc/meminfo -> psutil -> '?'."""
    try:
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    mem[k.strip()] = int(v.strip().split()[0])   # kB
        gib = 1024 * 1024
        tot = mem.get("MemTotal", 0) / gib
        avail = mem.get("MemAvailable", 0) / gib
        return {"total_gib": round(tot, 1), "avail_gib": round(avail, 1),
                "used_gib": round(tot - avail, 1)}
    except Exception:
        pass
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"total_gib": round(vm.total / 1024 ** 3, 1),
                "avail_gib": round(vm.available / 1024 ** 3, 1),
                "used_gib": round(vm.used / 1024 ** 3, 1)}
    except Exception:
        return {"total_gib": "?", "avail_gib": "?", "used_gib": "?"}


def _disk(path: str) -> dict:
    try:
        du = shutil.disk_usage(path)
        return {"free_gib": round(du.free / 1024 ** 3, 1),
                "total_gib": round(du.total / 1024 ** 3, 1)}
    except Exception:
        return {"free_gib": "?", "total_gib": "?"}


def _jax_devices() -> dict:
    try:
        import jax
        devs = jax.devices()
        kinds = {}
        for d in devs:
            kinds[d.device_kind] = kinds.get(d.device_kind, 0) + 1
        return {"version": jax.__version__, "count": len(devs),
                "kinds": ", ".join(str(v) + "x " + k for k, v in kinds.items())}
    except Exception:
        return {"version": "?", "count": "?", "kinds": "?"}


def collect(out_dir: str, kit, n_params=None) -> dict:
    """Gather every stat for the banner. `kit` is a KitConfig; `n_params` optional
    (computed lazily from the model if not supplied)."""
    try:
        import getpass
        user = getpass.getuser()
    except Exception:
        user = "?"
    if n_params is None:
        try:
            import model as M
            n_params = M.param_count(kit.model)
        except Exception:
            n_params = "?"
    mc, tc = kit.model, kit.train
    rows = getattr(mc, "ngram_table_rows", 0) or 0
    dim = getattr(mc, "ngram_dim", 0) or 0
    tbl = rows * dim
    info = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"),
        "hostname": socket.gethostname(),
        "user": user,
        "os": platform.system() + " " + platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "host_ram": _host_ram(),
        "disk": _disk(out_dir),
        "jax": _jax_devices(),
        "network": _net_geo(),
        "run": {
            "model_params": (format(n_params, ",") if isinstance(n_params, int)
                             else str(n_params)),
            "optimizer": tc.optimizer,
            "seq_len": tc.seq_len,
            "global_batch_size": tc.global_batch_size,
            "grad_accum": tc.grad_accum,
            "max_steps": tc.max_steps,
            "matmul_precision": tc.matmul_precision,
            "schedule": tc.schedule,
            "engram_order": getattr(mc, "ngram_order", 0),
            "engram_table_rows": rows,
            "engram_table_params": (format(tbl, ",") if tbl else "off"),
            "engram_offload": ("host-offloaded (" +
                               str(getattr(mc, "ngram_table_backend", "dense")) + ")")
            if getattr(mc, "ngram_table_backend", "dense") != "dense"
            else "dense-in-HBM",
        },
    }
    return info


def banner(info: dict) -> str:
    ram, dk, jx, net, run = (info["host_ram"], info["disk"], info["jax"],
                             info["network"], info["run"])
    bar = "=" * 78
    sub = "-" * 76
    lines = [
        bar,
        "  RUN DEBUG BANNER",
        bar,
        "  time       : " + info["timestamp_utc"],
        "  host       : " + str(info["hostname"]) + "  (user " + str(info["user"]) + ")",
        "  os         : " + str(info["os"]) + "  |  " + str(info["machine"]) +
        "  |  python " + str(info["python"]),
        "  cpu        : " + str(info["cpu_count"]) + " cores",
        "  host RAM   : " + str(ram["total_gib"]) + " GiB total | " +
        str(ram["avail_gib"]) + " GiB avail | " + str(ram["used_gib"]) + " GiB used",
        "  disk       : " + str(dk["free_gib"]) + " GiB free / " + str(dk["total_gib"]) + " GiB",
        "  devices    : " + str(jx["count"]) + " (" + str(jx["kinds"]) + ")  |  jax " +
        str(jx["version"]),
        "  ip         : " + str(net["ip"]),
        "  location   : " + str(net["geo"]),
        "  " + sub,
        "  model      : " + str(run["model_params"]) + " params | optimizer=" +
        str(run["optimizer"]) + " | " + str(run["schedule"]),
        "  train      : seq " + str(run["seq_len"]) + " | gbs " +
        str(run["global_batch_size"]) + " x" + str(run["grad_accum"]) + " | steps " +
        str(run["max_steps"]) + " | " + str(run["matmul_precision"]),
        "  engram     : order " + str(run["engram_order"]) + " | table " +
        str(run["engram_table_params"]) + " (" + str(run["engram_table_rows"]) +
        " rows) | " + str(run["engram_offload"]),
        bar,
    ]
    return "\n".join(lines)


def emit(out_dir: str, kit, n_params=None) -> dict:
    """collect + print banner + write run_info.json. Call at the top of a run."""
    info = collect(out_dir, kit, n_params)
    print(banner(info), flush=True)
    try:
        with open(os.path.join(out_dir, "run_info.json"), "w") as f:
            json.dump(info, f, indent=2)
    except Exception:
        pass
    return info
