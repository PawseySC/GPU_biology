"""Subprocess timing, GPU inventory, VRAM sampling and environment capture.

Everything here uses the standard library only, so the harness runs inside the BindCraft2
container and the pure-Python parts also run on a bare host.
"""
import json
import os
import platform
import re
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

GIB = 1 << 30
DRM_CLASS = Path('/sys/class/drm')


@dataclass
class Step:
    name: str
    command: list
    returncode: int
    seconds: float
    timed_out: bool = False
    log_offset: int = 0
    log: Path | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def output(self) -> str:
        if self.log is None:
            return ''
        with open(self.log, 'rb') as handle:
            handle.seek(self.log_offset)
            return handle.read().decode(errors='replace')


def run_step(name, command, log: Path, env=None, cwd=None, timeout=None) -> Step:
    """Run one command, append its stdout+stderr to `log`, and time it."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'ab') as handle:
        offset = handle.tell()
        handle.write(f'\n$ [{name}] {" ".join(map(str, command))}\n'.encode())
        handle.flush()
        offset = handle.tell()
        started = time.monotonic()
        process = subprocess.Popen([str(part) for part in command], stdout=handle, stderr=subprocess.STDOUT, env=env, cwd=cwd, start_new_session=True)
        timed_out = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        seconds = time.monotonic() - started
    return Step(name, list(command), process.returncode, seconds, timed_out, offset, log)


def popen_pinned(command, log: Path, env, cwd=None):
    """Start a command in the background (capacity waves); the caller waits on it."""
    handle = open(log, 'ab')
    process = subprocess.Popen([str(part) for part in command], stdout=handle, stderr=subprocess.STDOUT, env=env, cwd=cwd, start_new_session=True)
    return process, handle


def stop_process(process: subprocess.Popen, grace=30) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


# --- GPU inventory and VRAM ---------------------------------------------------------------------

def gpu_inventory() -> list[dict]:
    """GCDs this process may use, via BindCraft's own sysfs reader (never starts a HIP runtime)."""
    try:
        from bindcraft.design_workers import rocm_visible_gpus
        return [dict(gpu) for gpu in rocm_visible_gpus()]
    except Exception:
        return []


def read_vram_gib(render_minor: int):
    device = DRM_CLASS / f'renderD{render_minor}' / 'device'
    try:
        total = int((device / 'mem_info_vram_total').read_text())
        used = int((device / 'mem_info_vram_used').read_text())
    except (OSError, ValueError):
        return None
    return used / GIB, total / GIB


class VramSampler:
    """Poll VRAM used on each listed GCD. `gpus` maps a label to a render minor."""

    def __init__(self, gpus: dict, interval=2.0, csv_path: Path | None = None):
        self.gpus, self.interval, self.csv_path = dict(gpus), interval, csv_path
        self.samples: dict[str, list] = {label: [] for label in self.gpus}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self):
        self.t0 = time.time()
        self.idle = {label: (read_vram_gib(minor) or (0.0, 0.0))[0] for label, minor in self.gpus.items()}
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=10)
        if self.csv_path:
            with open(self.csv_path, 'w') as handle:
                handle.write('time_s,gpu,used_gib\n')
                for label, rows in self.samples.items():
                    for when, used in rows:
                        handle.write(f'{when - self.t0:.1f},{label},{used:.3f}\n')

    def _loop(self):
        while not self._stop.is_set():
            now = time.time()
            for label, minor in self.gpus.items():
                reading = read_vram_gib(minor)
                if reading:
                    self.samples[label].append((now, reading[0]))
            self._stop.wait(self.interval)

    def peak(self, label, since=None, until=None) -> float:
        rows = [used for when, used in self.samples.get(label, ()) if (since is None or when >= since) and (until is None or when <= until)]
        return max(rows, default=0.0)

    def peak_delta(self, label, since=None, until=None) -> float:
        return max(0.0, self.peak(label, since, until) - self.idle.get(label, 0.0))

    def mean_delta(self, label, since=None, until=None) -> float:
        rows = [used for when, used in self.samples.get(label, ()) if (since is None or when >= since) and (until is None or when <= until)]
        return max(0.0, sum(rows) / len(rows) - self.idle.get(label, 0.0)) if rows else 0.0


# --- environment capture --------------------------------------------------------------------------

def _first_line(command) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
    except Exception:
        return ''


def package_version(name: str) -> str:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return ''


def capture_environment() -> dict:
    cpu = ''
    try:
        with open('/proc/cpuinfo') as handle:
            cpu = next((line.split(':', 1)[1].strip() for line in handle if line.startswith('model name')), '')
    except OSError:
        pass
    memory_gib = 0.0
    try:
        with open('/proc/meminfo') as handle:
            memory_gib = next(int(line.split()[1]) for line in handle if line.startswith('MemTotal')) / (1 << 20)
    except (OSError, StopIteration):
        pass
    gpus = gpu_inventory()
    image = os.environ.get('BC2_IMAGE') or os.environ.get('SINGULARITY_CONTAINER') or os.environ.get('APPTAINER_CONTAINER', '')
    return {
        'host': platform.node(),
        'kernel': platform.release(),
        'cpu_model': cpu,
        'cpu_threads_allocated': len(os.sched_getaffinity(0)),
        'host_memory_gib': round(memory_gib, 1),
        'python': platform.python_version(),
        'image': image,
        'image_bytes': os.environ.get('BC2_IMAGE_BYTES', ''),
        'image_mtime': os.environ.get('BC2_IMAGE_MTIME', ''),
        'gpu_names': sorted({gpu.get('name') or '' for gpu in gpus}),
        'gpu_count_visible': len(gpus),
        'jax': package_version('jax'),
        'jaxlib': package_version('jaxlib'),
        'jax_rocm_plugin': package_version('jax-rocm7-plugin'),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID', ''),
        'slurm_array_task_id': os.environ.get('SLURM_ARRAY_TASK_ID', ''),
        'slurm_nodelist': os.environ.get('SLURM_JOB_NODELIST', ''),
        'bindcraft_env': {name: value for name, value in sorted(os.environ.items()) if name.startswith(('BINDCRAFT_', 'XLA_', 'JAX_', 'ROCR_', 'HIP_'))},
    }


def write_json(path: Path, data) -> None:
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + '\n')


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def as_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def pad_to_bucket(length: int, bucket: int = 32) -> int:
    return -(-int(length) // bucket) * bucket


def hostname_short() -> str:
    return re.sub(r'\..*', '', platform.node())
