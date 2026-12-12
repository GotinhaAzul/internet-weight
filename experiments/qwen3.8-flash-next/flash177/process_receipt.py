"""Best-effort Linux process-group telemetry, off the timed request thread."""
from contextlib import suppress
from pathlib import Path
import threading

PROC = Path("/proc")
# Less frequent than the decode gate: measuring PSS walks page tables.
SAMPLE_INTERVAL_S = 1.0


def members(group):
    for path in PROC.iterdir():
        if not path.name.isdecimal():
            continue
        with suppress(OSError, ValueError, IndexError):
            # Skip comm (which can contain spaces and parentheses).
            tail = (path / "stat").read_text().rsplit(")", 1)[1].split()
            if int(tail[2]) == group and tail[0] not in {"Z", "X"}:
                yield path, int(tail[19]), int(tail[9])


def fields(path, names):
    result = {}
    with suppress(OSError, ValueError):
        for line in path.read_text().splitlines():
            key, _, value = line.partition(":")
            if key in names:
                result[key] = int(value.split()[0])
    return result


def snapshot(group):
    result = {}
    for path, start_ticks, faults in members(group):
        memory = fields(path / "smaps_rollup", {"Rss", "Pss"})
        # Recheck identity if the PID disappeared or was recycled mid-sample.
        io = fields(path / "io", {"read_bytes", "write_bytes"})
        with suppress(OSError, ValueError, IndexError):
            tail = (path / "stat").read_text().rsplit(")", 1)[1].split()
            if (int(tail[2]), int(tail[19])) != (group, start_ticks):
                continue
            result[(int(path.name), start_ticks)] = {
                "rss_kib":memory.get("Rss"), "pss_kib":memory.get("Pss"),
                "read_bytes":io.get("read_bytes"), "write_bytes":io.get("write_bytes"),
                "major_faults":faults,
            }
    return result


class ProcessReceipt:
    """No collection beyond the subprocess and descendants in its private group."""

    def __init__(self, group):
        self.group = group
        self.phase = "load_and_warmup"
        self.finished = threading.Event()
        self.worker = threading.Thread(target=self.run, name="process-receipt", daemon=True)
        self.phases = {}
        self.error = None

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.finished.set()
        # Return even if an OS read is unusually slow; don't affect trial cleanup.
        self.worker.join(timeout=2)

    def run(self):
        previous = {}
        try:
            while not self.finished.is_set():
                phase = self.phase
                current = snapshot(self.group)
                # Do not attribute a sample crossing a phase change to either phase.
                if self.phase == phase and current:
                    self.record(phase, current, previous.get(phase, {}))
                    previous[phase] = current
                self.finished.wait(SAMPLE_INTERVAL_S)
        except OSError as error:
            self.error = type(error).__name__

    def record(self, phase, current, previous):
        walks = self.phases.setdefault(phase, {
            "group_samples":0, "max_group_members":0, "peak_group_pss_sampled_kib":None,
            "peak_group_rss_sampled_kib":None, "sampled_process_counter_deltas":{},
            "comparable_counter_intervals":{},
        })
        walks["group_samples"] += 1
        walks["max_group_members"] = max(walks["max_group_members"], len(current))
        for key in ("pss_kib", "rss_kib"):
            if all(m[key] is not None for m in current.values()):
                peak = "peak_group_" + key.replace("_kib", "_sampled_kib")
                walks[peak] = max(walks[peak] or 0, sum(m[key] for m in current.values()))
        for key in ("read_bytes","write_bytes","major_faults"):
            for ident in current.keys() & previous.keys():
                first, last = previous[ident][key], current[ident][key]
                if first is not None and last is not None and last >= first:
                    sums = walks["sampled_process_counter_deltas"]
                    intervals = walks["comparable_counter_intervals"]
                    sums[key] = sums.get(key, 0) + last - first
                    intervals[key] = intervals.get(key, 0) + 1

    def report(self):
        if self.worker.is_alive():
            return {"status":"sampler_shutdown_timeout"}
        return {
            "status":("partial" if self.error else "sampled" if self.phases else "unavailable"),
            "sampling_period_floor_s":SAMPLE_INTERVAL_S, "phases":self.phases,
            "scope":"Linux private process group only. Sampled host footprint, not a hard cap. "
                    "RSS double counts shared pages. PSS excludes device VRAM and file cache "
                    "not mapped into these processes. Counter deltas omit unsampled intervals.",
        }
