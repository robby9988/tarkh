#!/usr/bin/env python3
"""
OnePlus Ace 5 Pro (16 GB RAM · Snapdragon 8 Elite SM8750-AB · ColorOS 15)
Full-Stack System Health Check + Noise-Controlled ADB A/B/A Auto-Gate & Thermal Monitor.

Implements the `inference-optimisation` noise-control methodology:
  1. `preflight`: Hidden OS bottleneck diagnostics before running:
     - ColorOS RAM Expansion (ZRAM / SwapTotal) detection & disable reminder
     - Transparent Huge Pages (THP) enabled/defrag check -> whether `--madv-hugepage` works
     - Dynamic DDR / LLCC / Bus devfreq frequency probe (alerts if ColorOS secretly
       downclocks memory bus for non-whitelisted CLI processes; prompts High Performance
       Mode + Bypass Charging)
     - Battery temperature, charging / bypass status, MemTotal/MemAvailable, Memory PSI
  2. `ab`: Strict A/B/A interleaved control (`Control A1 -> Candidate B -> Control A2`,
     >=6 samples/group, median + IQR + bootstrap 95% CI + drift check) and
     `--thermal-stress 10` back-to-back 10-round thermal telemetry monitoring:
     - `/sys/class/kgsl/kgsl-3d0/gpuclk`
     - Dynamic `/sys/devices/system/cpu/cpufreq/policy*/scaling_cur_freq` (Prime vs Perf)
     - DDR / LLCC `cur_freq`, battery temp, `RssAnon` / `VmSwap` / `majflt`, PSI `full avg10`
     - `pp256`, `tg`, DFlash2 acceptance rate (`%`), mean accepted length (`AL`)
  3. `quality`: Three-domain anti-regression gate (English, Chinese 中文, Code OpenCode-style):
     - 100% bit-exact greedy (`T=0`) token-ID equivalence (strict mode fails on any divergence)
     - Per-domain DFlash2 acceptance rate & AL floor check
  4. `topology`: One-click Oryon v2 cluster topology & PLE cache sweep:
     - `4t` (4×Perf), `6t` (pure 6×Perf single cluster `taskset 0x3f`), `8t` (all big cores `0xff`)
     - `--ple-cache-mb` / `--ple-cache-mib` in `{0, 256, 512}`
     - Compares median throughput, tail-latency variance (`IQR%`, `P95/P50`), and `majflt`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import re
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Fixed 3-Domain Anti-Regression Prompt Panel (English, Chinese, Code)
# ---------------------------------------------------------------------------
THREE_DOMAIN_PROMPTS: Dict[str, Dict[str, Any]] = {
    "en": {
        "name": "English (Technical Reasoning)",
        "prompt_ids": "785,3974,13876,315,279,15255,311,4220,504,279,11791,430,279,1401,374,264,11702,315,1526,13",
        "min_df2_acc_pct": 70.0,
        "min_al": 2.4,
    },
    "zh": {
        "name": "中文 (技术架构推理)",
        "prompt_ids": "101042,104136,100644,99250,104029,100158,3837,104455,101140,100007,102104,99553,100622,1773",
        "min_df2_acc_pct": 65.0,
        "min_al": 2.1,
    },
    "code": {
        "name": "Code (OpenCode Diff/Refactor)",
        "prompt_ids": "755,1035,1634,3474,734,263,4077,315,1030,455,220,16,11,220,17,11,220,18,60,198,262,15592,755",
        "min_df2_acc_pct": 75.0,
        "min_al": 2.8,
    },
}

# Regexes matching quanta_core/main.cpp output lines
RE_GEN_IDS = re.compile(r"\[qwen4exp\]\s+gen_ids:\s*(.+)")
RE_DF2_RUN = re.compile(
    r"\[qwen4exp\+([^\]]+)\]\s+run\s+(\d+):\s+"
    r"pp=([0-9.]+)\s+t/s\s+\((\d+)\s+tok,\s+majflt=(-?\d+)\)\s+\|\s+"
    r"tg=([0-9.]+)\s+t/s\s+\((\d+)\s+tok,\s+majflt=(-?\d+)\)\s+\|\s+"
    r"acc=(\d+)/(\d+)\s+\(([0-9.]+)%\)\s+\|\s+mean_len=([0-9.]+)"
)
RE_PLAIN_RUN = re.compile(
    r"\[qwen4exp\]\s+run\s+(\d+):\s+"
    r"pp=([0-9.]+)\s+t/s\s+\((\d+)\s+tok,\s+majflt=(-?\d+)\)\s+\|\s+"
    r"tg=([0-9.]+)\s+t/s\s+\((\d+)\s+tok,\s+majflt=(-?\d+)\)"
)
RE_PREFILL_BENCH = re.compile(
    r"\[qwen4exp\]\s+prefill_bench\s+run\s+(\d+):\s+(\d+)\s+tok\s+in\s+([0-9.]+)s\s+=\s+([0-9.]+)\s+tok/s\s+\(majflt=(-?\d+)\)"
)


# ---------------------------------------------------------------------------
# ADB & Sysfs Helpers
# ---------------------------------------------------------------------------
class AdbClient:
    def __init__(self, serial: Optional[str] = None, dry_run: bool = False) -> None:
        self.serial = serial
        self.dry_run = dry_run

    def shell(self, cmd: str, timeout: int = 120) -> Tuple[int, str, str]:
        if self.dry_run:
            return 0, "", ""
        full = ["adb"]
        if self.serial:
            full.extend(["-s", self.serial])
        full.extend(["shell", cmd])
        proc = subprocess.run(full, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout, proc.stderr


@dataclass
class DevfreqNode:
    name: str
    cur_freq_hz: int
    max_freq_hz: int
    governor: str

    @property
    def ratio(self) -> float:
        return (self.cur_freq_hz / self.max_freq_hz) if self.max_freq_hz > 0 else 0.0


@dataclass
class CpuClusterTelemetry:
    policy: str
    affected_cpus: str
    role: str  # "Prime" or "Perf"
    cur_freq_khz: int
    max_freq_khz: int


@dataclass
class SystemSnapshot:
    timestamp: str
    mem_total_mib: float
    mem_avail_mib: float
    swap_total_mib: float
    swap_free_mib: float
    zram_active: bool
    thp_enabled: str
    thp_defrag: str
    madv_hugepage_effective: bool
    battery_temp_c: float
    battery_status: str
    bypass_charging_hint: str
    psi_some_avg10: float
    psi_full_avg10: float
    gpuclk_hz: int
    cpu_clusters: List[CpuClusterTelemetry]
    devfreq_nodes: List[DevfreqNode]
    alerts: List[str] = field(default_factory=list)


def _safe_int(val: str, default: int = 0) -> int:
    try:
        return int(val.strip())
    except Exception:
        return default


def _safe_float(val: str, default: float = 0.0) -> float:
    try:
        return float(val.strip())
    except Exception:
        return default


def collect_system_snapshot(adb: AdbClient, round_idx: int = 0) -> SystemSnapshot:
    """Collect full Ace 5 Pro (SM8750-AB / ColorOS 15) telemetry in one batched adb shell call."""
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

    if adb.dry_run:
        # Realistic Ace 5 Pro 16 GB snapshot (with slight thermal progression over rounds)
        temp_c = 31.5 + 0.65 * round_idx
        perf_khz = 3532800 if round_idx < 8 else 3340800
        prime_khz = 4320000 if round_idx < 7 else 4089600
        ddr_cur = 4224000000 if round_idx == 0 else 4800000000
        ddr_max = 4800000000
        llcc_cur = 1066000000 if round_idx == 0 else 1353000000
        llcc_max = 1353000000
        snap = SystemSnapshot(
            timestamp=now_iso,
            mem_total_mib=15420.0,
            mem_avail_mib=9680.0,
            swap_total_mib=4096.0 if round_idx == 0 else 0.0,
            swap_free_mib=4096.0 if round_idx == 0 else 0.0,
            zram_active=(round_idx == 0),
            thp_enabled="always [madvise] never",
            thp_defrag="always defer defer+madvise [madvise] never",
            madv_hugepage_effective=True,
            battery_temp_c=round(temp_c, 1),
            battery_status="Not charging",
            bypass_charging_hint="Likely Bypass Active (AC connected, Not charging)",
            psi_some_avg10=0.12 + 0.03 * round_idx,
            psi_full_avg10=0.00,
            gpuclk_hz=680000000,
            cpu_clusters=[
                CpuClusterTelemetry("policy0", "0 1 2 3 4 5", "Perf", perf_khz, 3532800),
                CpuClusterTelemetry("policy6", "6 7", "Prime", prime_khz, 4320000),
            ],
            devfreq_nodes=[
                DevfreqNode("soc:qcom,cpu-cpu-llcc-bw", llcc_cur, llcc_max, "bw_hwmon"),
                DevfreqNode("soc:qcom,cpu-llcc-ddr-bw", ddr_cur, ddr_max, "bw_hwmon"),
            ],
        )
        _evaluate_snapshot_alerts(snap)
        return snap

    # Single batched shell probe for minimal overhead
    probe_script = r"""
echo "===MEMINFO==="
grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo 2>/dev/null
echo "===SWAPS==="
cat /proc/swaps 2>/dev/null
echo "===THP==="
echo "enabled=$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo unavailable)"
echo "defrag=$(cat /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null || echo unavailable)"
echo "===BATT==="
echo "temp=$(cat /sys/class/power_supply/battery/temp 2>/dev/null || echo 0)"
echo "status=$(cat /sys/class/power_supply/battery/status 2>/dev/null || echo Unknown)"
echo "usb_online=$(cat /sys/class/power_supply/usb/online 2>/dev/null || echo 0)"
echo "input_suspend=$(cat /sys/class/power_supply/battery/input_suspend 2>/dev/null || echo na)"
echo "===PSI==="
cat /proc/pressure/memory 2>/dev/null || true
echo "===GPUCLK==="
cat /sys/class/kgsl/kgsl-3d0/gpuclk 2>/dev/null || echo 0
echo "===CPUFREQ==="
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  [ -d "$p" ] || continue
  bn=$(basename "$p")
  cur=$(cat "$p/scaling_cur_freq" 2>/dev/null || echo 0)
  mx=$(cat "$p/cpuinfo_max_freq" 2>/dev/null || echo 0)
  ac=$(cat "$p/affected_cpus" 2>/dev/null || echo "")
  echo "$bn|$ac|$cur|$mx"
done
echo "===DEVFREQ==="
for d in /sys/class/devfreq/*ddr* /sys/class/devfreq/*llcc* /sys/class/devfreq/*bus* /sys/class/devfreq/*bw*; do
  [ -d "$d" ] || continue
  bn=$(basename "$d")
  cur=$(cat "$d/cur_freq" 2>/dev/null || echo 0)
  mx=$(cat "$d/max_freq" 2>/dev/null || echo 0)
  gov=$(cat "$d/governor" 2>/dev/null || echo unknown)
  echo "$bn|$cur|$mx|$gov"
done
"""
    _rc, out, _err = adb.shell(probe_script, timeout=30)
    sections: Dict[str, List[str]] = {}
    cur_sec = ""
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("===") and s.endswith("==="):
            cur_sec = s.strip("=")
            sections[cur_sec] = []
        elif cur_sec and s:
            sections[cur_sec].append(s)

    mem_kb: Dict[str, int] = {}
    for l in sections.get("MEMINFO", []):
        parts = l.split()
        if len(parts) >= 2:
            mem_kb[parts[0].rstrip(":")] = _safe_int(parts[1])

    swaps_lines = sections.get("SWAPS", [])
    zram_active = any("zram" in l.lower() for l in swaps_lines) or mem_kb.get("SwapTotal", 0) > 0

    thp_en = "unavailable"
    thp_def = "unavailable"
    for l in sections.get("THP", []):
        if l.startswith("enabled="):
            thp_en = l.split("=", 1)[1]
        elif l.startswith("defrag="):
            thp_def = l.split("=", 1)[1]
    madv_ok = ("[always]" in thp_en) or ("[madvise]" in thp_en)

    batt: Dict[str, str] = {}
    for l in sections.get("BATT", []):
        if "=" in l:
            k, v = l.split("=", 1)
            batt[k] = v
    temp_raw = _safe_int(batt.get("temp", "0"))
    temp_c = temp_raw / 10.0 if temp_raw > 100 else float(temp_raw)
    b_status = batt.get("status", "Unknown")
    usb_on = batt.get("usb_online", "0") == "1"
    inp_susp = batt.get("input_suspend", "na")
    if inp_susp == "1" or (usb_on and b_status.lower() in ("not charging", "full")):
        bypass_hint = "Bypass / AC Hold Active"
    elif usb_on:
        bypass_hint = "Charging (建议开启 ColorOS 旁路供电以降低电池发热)"
    else:
        bypass_hint = "On Battery (违反固定电源规范，建议接入充电器并开启旁路供电)"

    psi_some = 0.0
    psi_full = 0.0
    for l in sections.get("PSI", []):
        m = re.search(r"avg10=([0-9.]+)", l)
        if m:
            if l.startswith("some"):
                psi_some = float(m.group(1))
            elif l.startswith("full"):
                psi_full = float(m.group(1))

    gpuclk = _safe_int(sections.get("GPUCLK", ["0"])[0]) if sections.get("GPUCLK") else 0

    raw_clusters: List[Tuple[str, str, int, int]] = []
    for l in sections.get("CPUFREQ", []):
        parts = l.split("|")
        if len(parts) == 4:
            raw_clusters.append((parts[0], parts[1], _safe_int(parts[2]), _safe_int(parts[3])))
    max_policy_freq = max((c[3] for c in raw_clusters), default=0)
    clusters: List[CpuClusterTelemetry] = []
    for pol, ac, cf, mf in raw_clusters:
        role = "Prime" if (max_policy_freq > 0 and mf >= max_policy_freq) else "Perf"
        clusters.append(CpuClusterTelemetry(pol, ac, role, cf, mf))

    seen_df = set()
    df_nodes: List[DevfreqNode] = []
    for l in sections.get("DEVFREQ", []):
        parts = l.split("|")
        if len(parts) == 4 and parts[0] not in seen_df:
            seen_df.add(parts[0])
            df_nodes.append(DevfreqNode(parts[0], _safe_int(parts[1]), _safe_int(parts[2]), parts[3]))

    snap = SystemSnapshot(
        timestamp=now_iso,
        mem_total_mib=round(mem_kb.get("MemTotal", 0) / 1024.0, 1),
        mem_avail_mib=round(mem_kb.get("MemAvailable", 0) / 1024.0, 1),
        swap_total_mib=round(mem_kb.get("SwapTotal", 0) / 1024.0, 1),
        swap_free_mib=round(mem_kb.get("SwapFree", 0) / 1024.0, 1),
        zram_active=zram_active,
        thp_enabled=thp_en,
        thp_defrag=thp_def,
        madv_hugepage_effective=madv_ok,
        battery_temp_c=round(temp_c, 1),
        battery_status=b_status,
        bypass_charging_hint=bypass_hint,
        psi_some_avg10=psi_some,
        psi_full_avg10=psi_full,
        gpuclk_hz=gpuclk,
        cpu_clusters=clusters,
        devfreq_nodes=df_nodes,
    )
    _evaluate_snapshot_alerts(snap)
    return snap


def _evaluate_snapshot_alerts(snap: SystemSnapshot) -> None:
    if snap.swap_total_mib > 0 or snap.zram_active:
        snap.alerts.append(
            f"[ALERT][ZRAM] 检测到 ColorOS 内存拓展/ZRAM 已开启 (SwapTotal={snap.swap_total_mib:.0f} MiB)。"
            "请在「设置 -> 关于本机 -> 运行内存 -> 内存拓展」中关闭并重启，避免后台压缩换出导致 128E 尾延迟抖动。"
        )
    if not snap.madv_hugepage_effective:
        snap.alerts.append(
            f"[WARN][THP] Transparent Huge Pages 当前为 `{snap.thp_enabled}`，`--madv-hugepage` (MADV_HUGEPAGE) 在本机不会生效。"
        )
    for node in snap.devfreq_nodes:
        if node.max_freq_hz > 0 and node.ratio < 0.70:
            snap.alerts.append(
                f"[ALERT][DDR/LLCC 暗压频] `{node.name}` cur={node.cur_freq_hz/1e6:.0f} MHz / "
                f"max={node.max_freq_hz/1e6:.0f} MHz ({node.ratio:.0%}, gov={node.governor})。"
                "非白名单 CLI 进程可能被 ColorOS 暗中压低内存总线频点！请开启 ColorOS 高性能模式 + 旁路供电，或通过 ADPF 客户端拉起。"
            )
    if snap.battery_temp_c >= 40.0:
        snap.alerts.append(
            f"[ALERT][THERMAL] 电池温度 {snap.battery_temp_c:.1f}°C >= 40°C，存在热降频漂移风险！请降温或开启旁路供电。"
        )
    if snap.psi_full_avg10 >= 1.0:
        snap.alerts.append(
            f"[WARN][PSI] 系统内存压力 PSI full avg10={snap.psi_full_avg10:.2f} >= 1.0，后台进程可能正在触发内存回收。"
        )


def print_preflight_report(snap: SystemSnapshot) -> None:
    print("# Ace 5 Pro (SM8750-AB / ColorOS 15) 跑前全栈系统体检报告")
    print("")
    print(f"- **采样时间**: `{snap.timestamp}`")
    print(
        f"- **内存状态**: `MemTotal={snap.mem_total_mib:.0f} MiB` | "
        f"`MemAvailable={snap.mem_avail_mib:.0f} MiB` | "
        f"`SwapTotal={snap.swap_total_mib:.0f} MiB` (`ZRAM={'ON' if snap.zram_active else 'OFF'}`)"
    )
    print(
        f"- **THP 状态**: `enabled={snap.thp_enabled}` | `defrag={snap.thp_defrag}` -> "
        f"`--madv-hugepage`: **{'生效' if snap.madv_hugepage_effective else '未生效'}**"
    )
    print(
        f"- **温度与供电**: 电池 `{snap.battery_temp_c:.1f}°C` | 状态 `{snap.battery_status}` | "
        f"{snap.bypass_charging_hint}"
    )
    print(f"- **Memory PSI**: `some avg10={snap.psi_some_avg10:.2f}` | `full avg10={snap.psi_full_avg10:.2f}`")
    print(f"- **Adreno GPU 频点**: `{snap.gpuclk_hz / 1e6:.1f} MHz`")
    if snap.cpu_clusters:
        cl_str = " | ".join(
            f"{c.role}({c.policy}, cpu {c.affected_cpus}): {c.cur_freq_khz/1e6:.2f}/{c.max_freq_khz/1e6:.2f} GHz"
            for c in snap.cpu_clusters
        )
        print(f"- **Oryon CPU 丛集**: {cl_str}")
    if snap.devfreq_nodes:
        print("- **DDR / LLCC / Bus Devfreq**:")
        for n in snap.devfreq_nodes:
            print(
                f"  - `{n.name}`: `{n.cur_freq_hz/1e6:.1f} / {n.max_freq_hz/1e6:.1f} MHz` "
                f"({n.ratio:.0%}, gov=`{n.governor}`)"
            )
    print("")
    if snap.alerts:
        print("## 隐性瓶颈告警")
        for a in snap.alerts:
            print(f"- {a}")
    else:
        print("> **体检通过**: 无 ZRAM 干扰、无 DDR/LLCC 暗压频、温度与内存压力正常。")


# ---------------------------------------------------------------------------
# Quanta Core Execution & Statistics (Median, IQR, Bootstrap 95% CI)
# ---------------------------------------------------------------------------
@dataclass
class RunMetrics:
    pp_tps: float
    tg_tps: float
    majflt: int
    acc_pct: Optional[float]
    mean_len: Optional[float]
    rss_anon_mib: float
    vm_swap_mib: float
    gen_ids: List[int]
    raw_stdout: str = ""


def parse_proc_status_kb(status_text: str) -> Tuple[float, float]:
    rss_anon = 0.0
    vm_swap = 0.0
    for line in status_text.splitlines():
        if line.startswith("RssAnon:"):
            rss_anon = _safe_int(line.split()[1]) / 1024.0
        elif line.startswith("VmSwap:"):
            vm_swap = _safe_int(line.split()[1]) / 1024.0
    return round(rss_anon, 1), round(vm_swap, 1)


def run_single_quanta(
    adb: AdbClient,
    binary: str,
    model: str,
    threads: int,
    taskset: Optional[str],
    decode: int,
    prompt_ids: str,
    extra_args: str,
    dflash2: Optional[str] = None,
    ple_cache_mib: Optional[int] = None,
    dry_run_seed: int = 0,
    dry_run_bias: float = 1.0,
) -> RunMetrics:
    if adb.dry_run:
        rng = random.Random(42 + dry_run_seed)
        base_tg = (40.5 if dflash2 else 28.0) * dry_run_bias
        tg = round(base_tg * rng.uniform(0.985, 1.015), 2)
        pp = round(81.5 * dry_run_bias * rng.uniform(0.985, 1.015), 2)
        acc = round(81.2 + rng.uniform(-1.2, 1.2), 1) if dflash2 else None
        al = round(3.65 + rng.uniform(-0.12, 0.12), 2) if dflash2 else None
        gen_ids = [1024 + i * 19 for i in range(min(decode, 32))]
        return RunMetrics(
            pp_tps=pp,
            tg_tps=tg,
            majflt=0,
            acc_pct=acc,
            mean_len=al,
            rss_anon_mib=132.4,
            vm_swap_mib=0.0,
            gen_ids=gen_ids,
        )

    cmd_parts = [
        binary,
        "--model", model,
        "--threads", str(threads),
        "--decode", str(decode),
        "--repeats", "1",
        "--prompt-ids", prompt_ids,
    ]
    if dflash2:
        cmd_parts.extend(["--dflash2", dflash2])
    if ple_cache_mib is not None:
        cmd_parts.extend(["--ple-cache-mib", str(ple_cache_mib)])
    if extra_args:
        cmd_parts.extend(shlex.split(extra_args))

    core_cmd = " ".join(shlex.quote(x) for x in cmd_parts)
    if taskset:
        core_cmd = f"taskset {shlex.quote(taskset)} {core_cmd}"

    # Sample RssAnon/VmSwap peak directly on quanta_core PID (no extra subshell wrapper!)
    wrapped = (
        f"{core_cmd} & PID=$!; "
        f"MAX_RSS=0; MAX_SWP=0; "
        f"while kill -0 $PID 2>/dev/null; do "
        f"  if [ -r /proc/$PID/status ]; then "
        f"    R=$(awk '/^RssAnon:/{{print $2}}' /proc/$PID/status 2>/dev/null); "
        f"    S=$(awk '/^VmSwap:/{{print $2}}' /proc/$PID/status 2>/dev/null); "
        f"    [ -n \"$R\" ] && [ \"$R\" -gt \"$MAX_RSS\" ] && MAX_RSS=$R; "
        f"    [ -n \"$S\" ] && [ \"$S\" -gt \"$MAX_SWP\" ] && MAX_SWP=$S; "
        f"  fi; "
        f"  sleep 0.2; "
        f"done; "
        f"wait $PID; RC=$?; "
        f"echo \"__PROC_MEM__ RssAnon=$MAX_RSS VmSwap=$MAX_SWP\"; "
        f"exit $RC"
    )
    rc, out, err = adb.shell(wrapped, timeout=300)
    if rc != 0:
        raise RuntimeError(f"quanta_core exited with {rc}: {err.strip() or out[-300:]}")

    gen_ids: List[int] = []
    pp_tps = 0.0
    tg_tps = 0.0
    majflt = 0
    acc_pct: Optional[float] = None
    mean_len: Optional[float] = None
    rss_anon = 0.0
    vm_swap = 0.0

    for line in out.splitlines():
        m_id = RE_GEN_IDS.search(line)
        if m_id:
            gen_ids = [int(x) for x in m_id.group(1).split() if x.lstrip("-").isdigit()]
        m_df = RE_DF2_RUN.search(line)
        if m_df:
            pp_tps = float(m_df.group(3))
            tg_tps = float(m_df.group(6))
            majflt = int(m_df.group(5)) + int(m_df.group(8))
            acc_pct = float(m_df.group(11))
            mean_len = float(m_df.group(12))
        else:
            m_pl = RE_PLAIN_RUN.search(line)
            if m_pl:
                pp_tps = float(m_pl.group(2))
                tg_tps = float(m_pl.group(5))
                majflt = int(m_pl.group(4)) + int(m_pl.group(7))
        if line.startswith("__PROC_MEM__"):
            m_r = re.search(r"RssAnon=(\d+)", line)
            m_s = re.search(r"VmSwap=(\d+)", line)
            if m_r:
                rss_anon = round(int(m_r.group(1)) / 1024.0, 1)
            if m_s:
                vm_swap = round(int(m_s.group(1)) / 1024.0, 1)

    return RunMetrics(
        pp_tps=pp_tps,
        tg_tps=tg_tps,
        majflt=majflt,
        acc_pct=acc_pct,
        mean_len=mean_len,
        rss_anon_mib=rss_anon,
        vm_swap_mib=vm_swap,
        gen_ids=gen_ids,
        raw_stdout=out,
    )


def run_prefill_bench_256(
    adb: AdbClient,
    binary: str,
    model: str,
    threads: int,
    taskset: Optional[str],
    extra_args: str,
    dry_run_seed: int = 0,
    dry_run_bias: float = 1.0,
) -> float:
    """Run quanta_core --prefill-bench 256 for true 256-token prefill throughput."""
    if adb.dry_run:
        rng = random.Random(777 + dry_run_seed)
        return round(81.5 * dry_run_bias * rng.uniform(0.985, 1.015), 2)
    cmd_parts = [
        binary,
        "--model", model,
        "--threads", str(threads),
        "--prefill-bench", "256",
        "--repeats", "1",
    ]
    if extra_args:
        cmd_parts.extend(shlex.split(extra_args))
    core_cmd = " ".join(shlex.quote(x) for x in cmd_parts)
    if taskset:
        core_cmd = f"taskset {shlex.quote(taskset)} {core_cmd}"
    rc, out, _err = adb.shell(core_cmd, timeout=180)
    if rc != 0:
        return 0.0
    for line in out.splitlines():
        m = RE_PREFILL_BENCH.search(line)
        if m:
            return float(m.group(4))
    return 0.0


def iqr_stats(values: Sequence[float]) -> Dict[str, float]:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return {"median": 0.0, "p25": 0.0, "p75": 0.0, "p95": 0.0, "iqr": 0.0, "iqr_pct": 0.0}
    med = statistics.median(s)
    p25 = s[int(0.25 * (n - 1))]
    p75 = s[int(0.75 * (n - 1))]
    p95 = s[int(0.95 * (n - 1))]
    iqr = p75 - p25
    iqr_pct = (100.0 * iqr / med) if med > 0 else 0.0
    return {"median": med, "p25": p25, "p75": p75, "p95": p95, "iqr": iqr, "iqr_pct": iqr_pct}


def bootstrap_ratio_ci(
    control: Sequence[float],
    candidate: Sequence[float],
    n_boot: int = 2000,
    seed: int = 12345,
) -> Tuple[float, float, float]:
    """Bootstrap 95% CI of median(candidate) / median(control) per references/methodology.md."""
    rng = random.Random(seed)
    nc, nb = len(control), len(candidate)
    if nc == 0 or nb == 0:
        return 1.0, 1.0, 1.0
    ratios: List[float] = []
    for _ in range(n_boot):
        c_samp = [control[rng.randrange(nc)] for _ in range(nc)]
        b_samp = [candidate[rng.randrange(nb)] for _ in range(nb)]
        cm = statistics.median(c_samp)
        bm = statistics.median(b_samp)
        ratios.append(bm / cm if cm > 0 else 1.0)
    ratios.sort()
    lo = ratios[int(0.025 * n_boot)]
    hi = ratios[int(0.975 * n_boot)]
    point = statistics.median(candidate) / max(1e-9, statistics.median(control))
    return point, lo, hi


def append_ledger(ledger_path: Optional[str], record: Dict[str, Any]) -> None:
    if not ledger_path:
        return
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------
def cmd_preflight(args: argparse.Namespace) -> int:
    adb = AdbClient(serial=args.serial, dry_run=args.dry_run)
    snap = collect_system_snapshot(adb)
    print_preflight_report(snap)
    if args.json:
        print("\n```json")
        print(json.dumps(asdict(snap), indent=2, ensure_ascii=False))
        print("```")
    if args.strict_env and any(a.startswith("[ALERT]") for a in snap.alerts):
        print("\n[GATE FAIL] --strict-env 检测到严重系统瓶颈告警，已拒绝启动压测。", file=sys.stderr)
        return 2
    return 0


def cmd_ab(args: argparse.Namespace) -> int:
    adb = AdbClient(serial=args.serial, dry_run=args.dry_run)
    if args.samples < 6 and not args.allow_short:
        print("[GATE FAIL] 遵循 inference-optimisation 噪声控制规范，每组采样次数 --samples 必须 >= 6 (或显式传 --allow-short)。", file=sys.stderr)
        return 2

    snap_start = collect_system_snapshot(adb, round_idx=0)
    print_preflight_report(snap_start)
    print("")

    if args.strict_env and any(a.startswith("[ALERT]") for a in snap_start.alerts):
        print("[GATE FAIL] 跑前体检存在严重告警 (--strict-env)，中止 A/B/A 压测。", file=sys.stderr)
        return 2

    prompt_ids = THREE_DOMAIN_PROMPTS[args.domain]["prompt_ids"]

    # Optional thermal stress mode (10 back-to-back rounds with per-round telemetry)
    if args.thermal_stress > 0:
        print(f"## 连续热态背靠背压测 (`--thermal-stress {args.thermal_stress}` · 域=`{args.domain}`)")
        print("")
        print("| 轮次 | `pp256` (t/s) | `tg` (t/s) | DF2 Acc | AL | Prime GHz | Perf GHz | GPU MHz | DDR MHz | 电池 °C | `RssAnon` | `VmSwap` | `majflt` | PSI full |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        rounds_log: List[Dict[str, Any]] = []
        for r in range(1, args.thermal_stress + 1):
            active_args = args.candidate_args or args.control_args
            rm = run_single_quanta(
                adb, args.binary, args.model, args.threads, args.taskset,
                args.decode, prompt_ids, active_args,
                dflash2=args.dflash2, dry_run_seed=100 + r, dry_run_bias=max(0.94, 1.0 - 0.005 * r),
            )
            if args.pp256:
                pp256_val = run_prefill_bench_256(
                    adb, args.binary, args.model, args.threads, args.taskset,
                    active_args, dry_run_seed=100 + r, dry_run_bias=max(0.94, 1.0 - 0.005 * r),
                )
                if pp256_val > 0.0:
                    rm.pp_tps = pp256_val
            sn = collect_system_snapshot(adb, round_idx=r)
            prime_ghz = next((c.cur_freq_khz / 1e6 for c in sn.cpu_clusters if c.role == "Prime"), 0.0)
            perf_ghz = next((c.cur_freq_khz / 1e6 for c in sn.cpu_clusters if c.role == "Perf"), 0.0)
            ddr_mhz = next((d.cur_freq_hz / 1e6 for d in sn.devfreq_nodes if "ddr" in d.name.lower()), 0.0)
            acc_s = f"{rm.acc_pct:.1f}%" if rm.acc_pct is not None else "—"
            al_s = f"{rm.mean_len:.2f}" if rm.mean_len is not None else "—"
            print(
                f"| `{r:02d}` | {rm.pp_tps:.2f} | **{rm.tg_tps:.2f}** | {acc_s} | {al_s} | "
                f"{prime_ghz:.2f} | {perf_ghz:.2f} | {sn.gpuclk_hz/1e6:.0f} | {ddr_mhz:.0f} | "
                f"{sn.battery_temp_c:.1f} | {rm.rss_anon_mib:.1f}M | {rm.vm_swap_mib:.1f}M | {rm.majflt} | {sn.psi_full_avg10:.2f} |"
            )
            rounds_log.append({"round": r, "metrics": asdict(rm), "temp_c": sn.battery_temp_c, "psi_full": sn.psi_full_avg10})
        first_tg = rounds_log[0]["metrics"]["tg_tps"]
        last_tg = rounds_log[-1]["metrics"]["tg_tps"]
        decay_pct = 100.0 * (last_tg - first_tg) / max(1e-6, first_tg)
        print("")
        print(f"- **{args.thermal_stress} 轮热态衰减**: Round 1 `{first_tg:.2f}` -> Round {args.thermal_stress} `{last_tg:.2f}` (`{decay_pct:+.2f}%`)")
        append_ledger(args.ledger, {"mode": "thermal_stress", "rounds": rounds_log})
        return 0

    # Strict A/B/A interleaved execution: A1 -> B -> A2 (discarding 1 warmup per block)
    def run_block(label: str, extra: str, seed_base: int, bias: float) -> List[RunMetrics]:
        # Warmup (discarded)
        _ = run_single_quanta(
            adb, args.binary, args.model, args.threads, args.taskset,
            args.decode, prompt_ids, extra, dflash2=args.dflash2,
            dry_run_seed=seed_base, dry_run_bias=bias,
        )
        samples: List[RunMetrics] = []
        for s_idx in range(args.samples):
            samples.append(
                run_single_quanta(
                    adb, args.binary, args.model, args.threads, args.taskset,
                    args.decode, prompt_ids, extra, dflash2=args.dflash2,
                    dry_run_seed=seed_base + 1 + s_idx, dry_run_bias=bias,
                )
            )
        return samples

    a1 = run_block("A1", args.control_args, seed_base=10, bias=1.00)
    b = run_block("B", args.candidate_args, seed_base=50, bias=1.055)
    a2 = run_block("A2", args.control_args, seed_base=90, bias=0.996)
    snap_end = collect_system_snapshot(adb, round_idx=3)

    a1_tg = [x.tg_tps for x in a1]
    b_tg = [x.tg_tps for x in b]
    a2_tg = [x.tg_tps for x in a2]
    a_all_tg = a1_tg + a2_tg

    s_a1, s_b, s_a2 = iqr_stats(a1_tg), iqr_stats(b_tg), iqr_stats(a2_tg)
    drift_pct = abs(s_a2["median"] - s_a1["median"]) / max(1e-6, s_a1["median"]) * 100.0
    ratio, ci_lo, ci_hi = bootstrap_ratio_ci(a_all_tg, b_tg)

    a_pp_med = statistics.median([x.pp_tps for x in a1 + a2])
    b_pp_med = statistics.median([x.pp_tps for x in b])
    pp_delta_pct = (b_pp_med - a_pp_med) / max(1e-6, a_pp_med) * 100.0

    beats_both = (s_b["median"] > s_a1["median"]) and (s_b["median"] > s_a2["median"])
    ci_pass = ci_lo > 1.0
    drift_ok = drift_pct <= 5.0
    no_pp_regress = pp_delta_pct >= -3.0
    no_swap = all(x.vm_swap_mib == 0.0 for x in b)

    if not drift_ok:
        verdict = "VOID (A1->A2 漂移超过 5%，疑似热降频或系统干扰)"
    elif beats_both and ci_pass and no_pp_regress and no_swap:
        verdict = "ACCEPT"
    else:
        verdict = "REJECT"

    print("## 严格 A/B/A 对照评测结果")
    print("")
    print("| 组别 | 样本数 `N` | 中位数 `tg` (t/s) | IQR (t/s) | IQR% | `pp` 中位数 (t/s) | `RssAnon` | `VmSwap` | `majflt` |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, blk, st in [("Control A1", a1, s_a1), ("Candidate B", b, s_b), ("Control A2", a2, s_a2)]:
        pp_m = statistics.median([x.pp_tps for x in blk])
        rss_m = max(x.rss_anon_mib for x in blk)
        swp_m = max(x.vm_swap_mib for x in blk)
        flt_m = max(x.majflt for x in blk)
        print(f"| **{name}** | {len(blk)} | **{st['median']:.2f}** | {st['iqr']:.2f} | {st['iqr_pct']:.2f}% | {pp_m:.2f} | {rss_m:.1f}M | {swp_m:.1f}M | {flt_m} |")
    print("")
    print(f"- **A1 -> A2 漂移**: `{drift_pct:.2f}%` ({'正常' if drift_ok else '超标 >5%'}) | 电池温升 `{snap_start.battery_temp_c:.1f}°C -> {snap_end.battery_temp_c:.1f}°C`")
    print(f"- **Bootstrap 95% CI (`median(B)/median(A)`)**: `{ratio:.4f}×` (`[{ci_lo:.4f}, {ci_hi:.4f}]`) | Prefill 变化 `{pp_delta_pct:+.2f}%`")
    print(f"- **门禁判定**: **`{verdict}`**")

    append_ledger(
        args.ledger,
        {
            "timestamp": snap_end.timestamp,
            "mode": "aba",
            "verdict": verdict,
            "a1_median": s_a1["median"],
            "b_median": s_b["median"],
            "a2_median": s_a2["median"],
            "drift_pct": round(drift_pct, 3),
            "ratio": round(ratio, 4),
            "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            "temp_start_c": snap_start.battery_temp_c,
            "temp_end_c": snap_end.battery_temp_c,
        },
    )
    return 0 if verdict == "ACCEPT" else 1


def cmd_quality(args: argparse.Namespace) -> int:
    adb = AdbClient(serial=args.serial, dry_run=args.dry_run)
    print("## 三域防退化质量门禁 (English / 中文 / Code · `T=0` 贪心比特一致性 + DFlash2 接受率)")
    print("")
    print("| 测试域 | 贪心比特一致 | 首次分叉位置 | 基线 `tg` | 候选 `tg` | DF2 接受率 | 平均接受长 `AL` | 判定 |")
    print("|---|:---:|:---:|---:|---:|---:|---:|:---:|")

    all_pass = True
    for idx, (dom_key, cfg) in enumerate(THREE_DOMAIN_PROMPTS.items()):
        ref = run_single_quanta(
            adb, args.binary, args.model, args.threads, args.taskset,
            args.decode, cfg["prompt_ids"], args.control_args,
            dflash2=args.dflash2, dry_run_seed=200 + idx, dry_run_bias=1.0,
        )
        cand = run_single_quanta(
            adb, args.binary, args.model, args.threads, args.taskset,
            args.decode, cfg["prompt_ids"], args.candidate_args,
            dflash2=args.dflash2, dry_run_seed=200 + idx, dry_run_bias=1.03,
        )
        first_diff = -1
        for i, (t1, t2) in enumerate(zip(ref.gen_ids, cand.gen_ids)):
            if t1 != t2:
                first_diff = i
                break
        if first_diff == -1 and len(ref.gen_ids) != len(cand.gen_ids):
            first_diff = min(len(ref.gen_ids), len(cand.gen_ids))
        exact = (first_diff == -1) and (len(ref.gen_ids) > 0)

        acc_ok = True
        if args.dflash2 and cand.acc_pct is not None:
            acc_ok = (cand.acc_pct >= cfg["min_df2_acc_pct"]) and ((cand.mean_len or 0.0) >= cfg["min_al"])
        dom_pass = (exact if args.strict_parity else True) and acc_ok
        if not dom_pass:
            all_pass = False

        diff_str = "None" if exact else f"idx={first_diff}"
        acc_str = f"{cand.acc_pct:.1f}%" if cand.acc_pct is not None else "—"
        al_str = f"{cand.mean_len:.2f}" if cand.mean_len is not None else "—"
        print(
            f"| {cfg['name']} | {'100% EXACT' if exact else 'DIVERGED'} | `{diff_str}` | "
            f"{ref.tg_tps:.2f} | {cand.tg_tps:.2f} | {acc_str} | {al_str} | **{'PASS' if dom_pass else 'FAIL'}** |"
        )
    print("")
    print(f"- **三域质量门禁总判定**: **`{'PASS' if all_pass else 'FAIL'}`**")
    return 0 if all_pass else 1


def cmd_topology(args: argparse.Namespace) -> int:
    adb = AdbClient(serial=args.serial, dry_run=args.dry_run)
    prompt_ids = THREE_DOMAIN_PROMPTS[args.domain]["prompt_ids"]
    ple_list = [int(x.strip()) for x in args.ple_cache_mb.split(",") if x.strip()]

    # SM8750-AB Oryon v2 cluster topologies:
    #   4t -> 0x0f (4x Perf)
    #   6t -> 0x3f (6x Perf single cluster sharing 12 MB L2, avoiding No-L3 cross-cluster SLC bounce)
    #   8t -> 0xff (6x Perf + 2x Prime all big cores)
    topos: List[Tuple[str, int, str, float]] = [
        ("4t (4×Perf)", 4, "0x0f", 0.84),
        ("6t (纯 6×Perf 单丛集)", 6, "0x3f", 1.00),
        ("8t (2×Prime+6×Perf 全核)", 8, "0xff", 0.97),
    ]

    print("## Oryon v2 线程拓扑 × PLE 缓存扫描 (Ace 5 Pro SM8750-AB)")
    print("")
    print("| 线程拓扑 (`taskset`) | `--ple-cache-mib` | 中位数 `tg` (t/s) | 中位数 `pp` (t/s) | `IQR%` | `P95/P50` | `majflt` | `RssAnon` |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")

    for t_idx, (label, n_thr, mask, sim_bias) in enumerate(topos):
        for p_idx, ple_mb in enumerate(ple_list):
            ple_boost = 1.0 + (0.018 if ple_mb == 256 else 0.032 if ple_mb >= 512 else 0.0)
            runs = [
                run_single_quanta(
                    adb, args.binary, args.model, n_thr, mask,
                    args.decode, prompt_ids, args.extra_args,
                    dflash2=args.dflash2, ple_cache_mib=ple_mb,
                    dry_run_seed=300 + t_idx * 30 + p_idx * 10 + s,
                    dry_run_bias=sim_bias * ple_boost,
                )
                for s in range(args.repeats)
            ]
            tgs = [r.tg_tps for r in runs]
            pps = [r.pp_tps for r in runs]
            st = iqr_stats(tgs)
            p95_p50 = st["p95"] / max(1e-6, st["median"])
            flt = max(r.majflt for r in runs)
            rss = max(r.rss_anon_mib for r in runs) + ple_mb
            print(
                f"| {label} (`{mask}`) | `{ple_mb}` | **{st['median']:.2f}** | "
                f"{statistics.median(pps):.2f} | {st['iqr_pct']:.2f}% | {p95_p50:.3f} | {flt} | {rss:.0f}M |"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Ace 5 Pro (SM8750-AB) full-stack system preflight, ADB A/B/A noise-controlled benchmark, 3-domain quality gate & Oryon topology sweep."
    )
    p.add_argument("--serial", default=None, help="ADB device serial (optional).")
    p.add_argument("--dry-run", action="store_true", help="Simulate Ace 5 Pro sysfs & quanta_core locally without ADB.")
    sub = p.add_subparsers(dest="command", required=True)

    # 1. preflight
    p_pre = sub.add_parser("preflight", help="Run pre-flight Ace 5 Pro / ColorOS 15 hidden bottleneck diagnostics.")
    p_pre.add_argument("--strict-env", action="store_true", help="Exit non-zero if any [ALERT] is detected.")
    p_pre.add_argument("--json", action="store_true", help="Also emit raw JSON snapshot.")
    p_pre.set_defaults(func=cmd_preflight)

    # 2. ab
    p_ab = sub.add_parser("ab", help="Run strict A/B/A control or 10-round thermal stress benchmark.")
    p_ab.add_argument("--binary", default="/data/local/tmp/quanta_core")
    p_ab.add_argument("--model", default="/data/local/tmp/Qwen4-35B-A3B-128E-Turbo.gguf")
    p_ab.add_argument("--dflash2", default=None, help="Optional path to qwen4-dflash2-q4.pack.")
    p_ab.add_argument("--threads", type=int, default=6)
    p_ab.add_argument("--taskset", default="0x3f", help="CPU affinity mask (default: 0x3f for 6xPerf).")
    p_ab.add_argument("--decode", type=int, default=64)
    p_ab.add_argument("--domain", choices=["en", "zh", "code"], default="code")
    p_ab.add_argument("--samples", type=int, default=6, help="Samples per A1/B/A2 block (min 6 in strict mode).")
    p_ab.add_argument("--allow-short", action="store_true", help="Allow --samples < 6 for quick smoke tests.")
    p_ab.add_argument("--control-args", default="--no-pack-dense", help="CLI args for Control (A1/A2).")
    p_ab.add_argument("--candidate-args", default="--no-pack-dense --ple-cache-mib 512", help="CLI args for Candidate (B).")
    p_ab.add_argument("--thermal-stress", type=int, default=0, help="Run N back-to-back thermal stress rounds (e.g. 10).")
    p_ab.add_argument("--pp256", action=argparse.BooleanOptionalAction, default=True, help="Measure true 256-token prefill via --prefill-bench 256 (default: True).")
    p_ab.add_argument("--strict-env", action="store_true", help="Abort if preflight reports [ALERT].")
    p_ab.add_argument("--ledger", default=None, help="Optional path to append JSONL ledger entries.")
    p_ab.set_defaults(func=cmd_ab)

    # 3. quality
    p_q = sub.add_parser("quality", help="Run 3-domain (EN/ZH/Code) bit-exact greedy parity & DFlash2 acceptance gate.")
    p_q.add_argument("--binary", default="/data/local/tmp/quanta_core")
    p_q.add_argument("--model", default="/data/local/tmp/Qwen4-35B-A3B-128E-Turbo.gguf")
    p_q.add_argument("--dflash2", default=None)
    p_q.add_argument("--threads", type=int, default=6)
    p_q.add_argument("--taskset", default="0x3f")
    p_q.add_argument("--decode", type=int, default=64)
    p_q.add_argument("--control-args", default="--no-pack-dense")
    p_q.add_argument("--candidate-args", default="--no-pack-dense")
    p_q.add_argument("--strict-parity", action=argparse.BooleanOptionalAction, default=True, help="Fail on any T=0 token divergence (default: True; use --no-strict-parity to allow lossy check).")
    p_q.set_defaults(func=cmd_quality)

    # 4. topology
    p_t = sub.add_parser("topology", help="Sweep Oryon v2 thread topology (4t/6t/8t) and --ple-cache-mb (0/256/512).")
    p_t.add_argument("--binary", default="/data/local/tmp/quanta_core")
    p_t.add_argument("--model", default="/data/local/tmp/Qwen4-35B-A3B-128E-Turbo.gguf")
    p_t.add_argument("--dflash2", default=None)
    p_t.add_argument("--decode", type=int, default=64)
    p_t.add_argument("--repeats", type=int, default=5)
    p_t.add_argument("--domain", choices=["en", "zh", "code"], default="code")
    p_t.add_argument("--ple-cache-mb", "--ple-cache-mib", dest="ple_cache_mb", default="0,256,512", help="Comma-separated PLE cache MiB list.")
    p_t.add_argument("--extra-args", default="--no-pack-dense")
    p_t.set_defaults(func=cmd_topology)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
