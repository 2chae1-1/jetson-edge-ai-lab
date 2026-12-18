"""고정 VLM 조건에서 요청 시간, 생성 속도와 시스템 자원을 측정한다."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import signal
from statistics import mean
import subprocess
import tempfile
from threading import Event, Thread
from time import perf_counter_ns

from common import IMAGE_PATH, PROJECT_ROOT, configure_environment, project_path
from inference import (
    initialize_runtime, load_model_and_processor, new_result, read_image, run_request,
)
from smoke_test import PROMPT


RESULT_DIR = PROJECT_ROOT / "results/vlm/benchmark"
INTERVAL_MS = 200
MEMORY_FIELDS = ("rss_bytes", "rss_hwm_bytes", "mem_available_bytes", "swap_used_bytes")


class TokenObserver:
    """Transformers 4.57.6의 Streamer 호출에서 신규 토큰 도달 시각만 기록한다."""

    def __init__(self):
        self.prompt_received = False
        self.count = 0
        self.first_ns = None
        self.last_ns = None

    def put(self, value):
        if not self.prompt_received:
            self.prompt_received = True
            return
        now = perf_counter_ns()
        if self.count == 0:
            self.first_ns = now
        self.last_ns = now
        self.count += value.numel()

    def end(self):
        pass


def elapsed_seconds(start, end):
    if start is None or end is None or end <= start:
        return None
    return (end - start) / 1_000_000_000


def request_metrics(timestamps, count):
    boundaries = {
        "preprocess_s": ("request_start", "preprocess_end"),
        "gpu_transfer_s": ("preprocess_end", "transfer_end"),
        "request_s": ("request_start", "response_end"),
        "ttft_s": ("request_start", "first_token"),
        "generate_s": ("generate_start", "generate_end"),
        "decode_s": ("first_token", "last_token"),
        "response_processing_s": ("generate_end", "response_end"),
        "after_generate_return_s": ("generate_return", "response_end"),
    }
    metrics = {
        name: elapsed_seconds(timestamps.get(start), timestamps.get(end))
        for name, (start, end) in boundaries.items()
    }
    if count is None or count <= 0:
        metrics["ttft_s"] = None
    if count is None or count <= 1:
        metrics["decode_s"] = None
    decode_s = metrics["decode_s"]
    metrics["decode_tokens_per_s"] = (count - 1) / decode_s if decode_s is not None else None
    return metrics


def read_kib_fields(path, names):
    fields = {}
    with Path(path).open() as stream:
        for line in stream:
            name, _, value = line.partition(":")
            if name in names:
                fields[name] = int(value.split()[0]) * 1024
    return fields


def memory_sample():
    process = read_kib_fields("/proc/self/status", ("VmRSS", "VmHWM"))
    system = read_kib_fields("/proc/meminfo", ("MemAvailable", "SwapTotal", "SwapFree"))
    return {
        "monotonic_ns": perf_counter_ns(),
        "utc": datetime.now(timezone.utc).isoformat(),
        "rss_bytes": process["VmRSS"],
        "rss_hwm_bytes": process["VmHWM"],
        "mem_available_bytes": system["MemAvailable"],
        "swap_used_bytes": system["SwapTotal"] - system["SwapFree"],
    }


def parse_gpu_percent(line):
    match = re.search(r"\bGR3D_FREQ\s+(\d+)%", line)
    if match:
        value = int(match.group(1))
        if 0 <= value <= 100:
            return value
    return None


def sample_intervals(samples):
    intervals = [
        (right["monotonic_ns"] - left["monotonic_ns"]) / 1_000_000
        for left, right in zip(samples, samples[1:])
    ]
    return {
        "sample_count": len(samples),
        "first_ns": samples[0]["monotonic_ns"] if samples else None,
        "last_ns": samples[-1]["monotonic_ns"] if samples else None,
        "mean_interval_ms": mean(intervals) if intervals else None,
        "min_interval_ms": min(intervals) if intervals else None,
        "max_interval_ms": max(intervals) if intervals else None,
    }


def resource_summary(memory, gpu, start=None, end=None):
    if start is not None and end is not None:
        memory = [sample for sample in memory if start <= sample["monotonic_ns"] <= end]
        gpu = [sample for sample in gpu if start <= sample["monotonic_ns"] <= end]
    else:
        memory, gpu = [], []
    gpu_values = [sample["gpu_percent"] for sample in gpu if sample["gpu_percent"] is not None]
    return {
        "memory_sampling": sample_intervals(memory),
        "rss_sample_max_bytes": max((s["rss_bytes"] for s in memory), default=None),
        "rss_hwm_sample_max_bytes": max((s["rss_hwm_bytes"] for s in memory), default=None),
        "mem_available_sample_min_bytes": min((s["mem_available_bytes"] for s in memory), default=None),
        "swap_used_sample_max_bytes": max((s["swap_used_bytes"] for s in memory), default=None),
        "gpu_sampling": sample_intervals(gpu),
        "gpu_valid_sample_count": len(gpu_values),
        "gpu_unparsed_sample_count": len(gpu) - len(gpu_values),
        "gpu_mean_percent": mean(gpu_values) if gpu_values else None,
        "gpu_sample_max_percent": max(gpu_values, default=None),
    }


class ResourceMonitor:
    def __init__(self, output):
        self.output = output
        self.stop_event = Event()
        self.memory = []
        self.gpu = []
        self.errors = {}
        self.memory_thread = None
        self.gpu_thread = None
        self.process = None

    def start(self):
        self.memory_thread = Thread(target=self.collect_memory)
        self.memory_thread.start()
        try:
            self.process = subprocess.Popen(
                ["tegrastats", "--interval", str(INTERVAL_MS)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", bufsize=1, cwd=PROJECT_ROOT,
            )
        except OSError as error:
            self.errors["tegrastats"] = str(error)
            (self.output / "tegrastats.log").touch()
            return
        self.gpu_thread = Thread(target=self.collect_gpu)
        self.gpu_thread.start()

    def collect_memory(self):
        try:
            with (self.output / "resource_samples.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("monotonic_ns", "utc", *MEMORY_FIELDS))
                writer.writeheader()
                while not self.stop_event.is_set():
                    sample = memory_sample()
                    self.memory.append(sample)
                    writer.writerow(sample)
                    stream.flush()
                    self.stop_event.wait(INTERVAL_MS / 1000)
        except Exception as error:
            self.errors["memory"] = str(error)

    def collect_gpu(self):
        try:
            with (self.output / "tegrastats.log").open("w", encoding="utf-8") as stream:
                for line in self.process.stdout:
                    received_ns = perf_counter_ns()
                    utc = datetime.now(timezone.utc).isoformat()
                    percent = parse_gpu_percent(line)
                    self.gpu.append({"monotonic_ns": received_ns, "gpu_percent": percent})
                    stream.write(f"{utc}\t{received_ns}\t{line.rstrip()}\n")
                    stream.flush()
        except Exception as error:
            self.errors["tegrastats_reader"] = str(error)

    def stop(self):
        self.stop_event.set()
        try:
            if self.process is not None:
                if self.process.poll() is None:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
                else:
                    self.errors["tegrastats_exit"] = self.process.returncode
                if self.gpu_thread is not None and self.gpu_thread.ident is not None:
                    self.gpu_thread.join()
                self.process.stdout.close()
        finally:
            if self.memory_thread is not None and self.memory_thread.ident is not None:
                self.memory_thread.join()


def cuda_memory(torch, device):
    return {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "max_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "max_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def record_error(result, error):
    result["status"] = "FAIL"
    result["error_type"] = type(error).__name__
    result["error"] = str(error)


def measure_request(torch, device, model, processor, image, result):
    timestamps = result["timestamps_ns"] = {}
    observer = TokenObserver()
    try:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        result["cuda_before"] = cuda_memory(torch, device)
        run_request(torch, device, model, processor, image, PROMPT, result, timestamps, observer)
        if observer.count != result["generated_tokens"]:
            raise RuntimeError("Streamer 관측 토큰 수와 반환된 신규 토큰 수 불일치")
    finally:
        timestamps["first_token"] = observer.first_ns
        timestamps["last_token"] = observer.last_ns
        result["observed_tokens"] = observer.count
        result["metrics"] = request_metrics(timestamps, result.get("generated_tokens"))
        result["ended_at_ns"] = perf_counter_ns()
        # 정상 반환된 입력·출력 Tensor는 공통 요청 함수의 지역 변수 범위를 벗어났다.
        try:
            result["cuda_after"] = cuda_memory(torch, device)
        except Exception as error:
            result["cuda_memory_error"] = str(error)

    ordered = [
        timestamps[name] for name in (
            "request_start", "preprocess_end", "transfer_end", "generate_start",
            "first_token", "last_token", "generate_return", "generate_end", "response_end",
        )
    ]
    required = [value for name, value in result["metrics"].items()
                if name not in ("decode_s", "decode_tokens_per_s")]
    if result["generated_tokens"] > 1:
        required.append(result["metrics"]["decode_tokens_per_s"])
    if (any(value is None for value in required) or None in ordered
            or ordered != sorted(ordered)):
        raise RuntimeError("유효하지 않은 요청 시간 경계")
    if "cuda_memory_error" in result:
        raise RuntimeError(result["cuda_memory_error"])
    result["status"] = "PASS"


def summarize_requests(requests):
    valid = [run for run in requests if run["kind"] == "measurement" and run["status"] == "PASS"]
    metrics = {}
    for run in valid:
        for name, value in run["metrics"].items():
            metrics.setdefault(name, [])
            if value is not None:
                metrics[name].append(value)
    return {
        "valid_measurements": len(valid),
        "attempted_measurements": sum(run["kind"] == "measurement" for run in requests),
        "metrics": {
            name: {
                "count": len(values),
                "mean": mean(values) if values else None,
                "min": min(values, default=None),
                "max": max(values, default=None),
            }
            for name, values in metrics.items()
        },
    }


def benchmark(warmup, runs):
    configure_environment(offline=True)
    project_path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=RESULT_DIR))
    result = new_result(IMAGE_PATH, PROMPT, "Lab 05-E 성능 측정")
    result["instrumentation"] = {
        "clock": "perf_counter_ns",
        "streamer_during_generate": True,
        "resource_sampling_requested": True,
        "timings_instrumented": True,
        "interval_ms": INTERVAL_MS,
        "generated_tokens_include_eos": True,
        "preloaded_rgb": True,
        "warmup": warmup,
        "measurements": runs,
        "tegrastats_command": ["tegrastats", "--interval", str(INTERVAL_MS)],
    }
    result["clock_anchor"] = {"monotonic_ns": perf_counter_ns(), "utc": datetime.now(timezone.utc).isoformat()}
    result["requests"] = []
    loading = result["loading"] = {"timestamps_ns": {}, "status": "FAIL"}
    monitor = ResourceMonitor(output)
    try:
        monitor.start()
        image = read_image(IMAGE_PATH, PROMPT, result)
        torch, device = initialize_runtime(result)
        torch.cuda.reset_peak_memory_stats(device)
        loading["cuda_before"] = cuda_memory(torch, device)
        try:
            model, processor = load_model_and_processor(torch, device, result, loading["timestamps_ns"])
            loading["status"] = "PASS"
        except (Exception, KeyboardInterrupt) as error:
            record_error(loading, error)
            raise
        finally:
            loading["ended_at_ns"] = perf_counter_ns()
            try:
                loading["cuda_after"] = cuda_memory(torch, device)
            except Exception as error:
                loading["cuda_memory_error"] = str(error)
        if "cuda_memory_error" in loading:
            error = RuntimeError(loading["cuda_memory_error"])
            record_error(loading, error)
            raise error
        for index in range(warmup + runs):
            kind = "warmup" if index < warmup else "measurement"
            request = {
                "kind": kind, "index": index + 1, "status": "FAIL",
                "conditions": result["conditions"],
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            result["requests"].append(request)
            result["stage"] = f"{kind} {index + 1}"
            print(f"{result['stage']} 실행", flush=True)
            try:
                measure_request(torch, device, model, processor, image, request)
            except (Exception, KeyboardInterrupt) as error:
                record_error(request, error)
                raise
            print(f"생성 토큰={request['generated_tokens']}, 종료 조건={request['finish_reason']}\n"
                  f"응답={request['response']}", flush=True)
        result["status"] = "PASS"
    except (Exception, KeyboardInterrupt) as error:
        record_error(result, error)
        raise
    finally:
        monitor.stop()
        stamps = loading["timestamps_ns"]
        loading["model_s"] = elapsed_seconds(stamps.get("load_start"), stamps.get("model_loaded"))
        loading["processor_s"] = elapsed_seconds(stamps.get("processor_start"), stamps.get("load_end"))
        loading["total_s"] = elapsed_seconds(stamps.get("load_start"), stamps.get("load_end"))
        loading["resources"] = resource_summary(
            monitor.memory, monitor.gpu, stamps.get("load_start"),
            stamps.get("load_end", loading.get("ended_at_ns")),
        )
        for request in result["requests"]:
            stamps = request.get("timestamps_ns", {})
            request["resources"] = resource_summary(
                monitor.memory, monitor.gpu, stamps.get("request_start"),
                stamps.get("response_end", request.get("ended_at_ns")),
            )
        result["resource_collection"] = {
            "memory_sampling": sample_intervals(monitor.memory),
            "gpu_sampling": sample_intervals(monitor.gpu),
            "errors": monitor.errors,
        }
        result["summary"] = summarize_requests(result["requests"])
        result_path = output / "result.json"
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{result['status']} | 결과: {result_path}", flush=True)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("1 이상의 정수가 필요합니다.")
    return number


def interrupt_on_signal(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=positive_int, default=1, help="Warm-up 횟수 (기본 1)")
    parser.add_argument("--runs", type=positive_int, default=3, help="측정 횟수 (기본 3)")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupt_on_signal)
    benchmark(args.warmup, args.runs)


if __name__ == "__main__":
    main()
