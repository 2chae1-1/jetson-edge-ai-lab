"""고정 VLM 조건에서 요청 시간, 생성 속도와 시스템 자원을 측정한다."""

import argparse
from contextlib import contextmanager, ExitStack, nullcontext
import csv
from datetime import datetime, timezone
import json
from functools import partial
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
    MAX_IMAGE_TOKENS, MAX_NEW_TOKENS, initialize_runtime, load_model_and_processor,
    new_result, read_image, run_request,
)
from smoke_test import PROMPT


RESULT_DIR = PROJECT_ROOT / "results/vlm/benchmark"
INTERVAL_MS = 200
MEMORY_FIELDS = ("rss_bytes", "rss_hwm_bytes", "mem_available_bytes", "swap_used_bytes")


class TokenObserver:
    """Transformers 4.57.6의 Streamer 호출에서 신규 토큰 도달 시각만 기록한다."""

    def __init__(self, phases=None):
        self.prompt_received = False
        self.count = 0
        self.first_ns = None
        self.last_ns = None
        self.phases = phases
        self.token_times_ns = []

    def put(self, value):
        if not self.prompt_received:
            self.prompt_received = True
            return
        now = perf_counter_ns()
        if self.count == 0:
            self.first_ns = now
        self.last_ns = now
        self.count += value.numel()
        if self.phases is not None:
            self.token_times_ns.append(now)
            if len(self.token_times_ns) == 1:
                self.phases.checkpoint("first_token_observed")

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
                try:
                    if self.process.poll() is None:
                        self.process.terminate()
                        try:
                            self.process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            self.process.kill()
                            self.process.wait()
                    else:
                        self.errors["tegrastats_exit"] = self.process.returncode
                finally:
                    if self.process.poll() is None:
                        self.process.kill()
                        self.process.wait()
                    try:
                        if self.gpu_thread is not None and self.gpu_thread.ident is not None:
                            self.gpu_thread.join()
                    finally:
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


class PhaseObserver:
    """동기화된 경계 사이의 비중첩 Allocator peak와 모듈 호출을 기록한다."""

    def __init__(self, torch, device):
        self.torch = torch
        self.device = device

    def begin(self, name):
        self.boundaries = []
        self.segments = []
        self.calls = {name: [] for name in ("model", "vision", "text")}
        self.stack = []
        self.errors = []
        self.tracking = False
        self.finished = False
        try:
            self.torch.cuda.synchronize(self.device)
            self.torch.cuda.reset_peak_memory_stats(self.device)
            memory = cuda_memory(self.torch, self.device)
            self._check_reset(memory)
            self._append_boundary(name, perf_counter_ns(), memory)
            self.tracking = True
            return memory
        except (Exception, KeyboardInterrupt) as error:
            self._record_error(name, error)
            raise

    def _record_error(self, name, error):
        self.tracking = False
        self.errors.append({"boundary": name, "error_type": type(error).__name__, "error": str(error)})

    def _check_reset(self, memory, previous=None):
        for key in ("allocated_bytes", "reserved_bytes"):
            if memory["max_" + key] != memory[key] or (previous is not None and memory[key] != previous[key]):
                raise RuntimeError("CUDA peak 초기화 경계의 현재값 불일치")

    def _append_boundary(self, name, timestamp, memory):
        self.boundaries.append({
            "name": name, "timestamp_ns": timestamp,
            "allocated_bytes": memory["allocated_bytes"], "reserved_bytes": memory["reserved_bytes"],
        })

    def checkpoint(self, name, *, final=False):
        if not self.tracking:
            raise RuntimeError("활성 메모리 관측 구간이 없음")
        try:
            self.torch.cuda.synchronize(self.device)
            now = perf_counter_ns()
            memory = cuda_memory(self.torch, self.device)
            start = self.boundaries[-1]
            end_index = len(self.boundaries)
            self._append_boundary(name, now, memory)
            segment = {"start_boundary": end_index - 1, "end_boundary": end_index, "peak_verified": False}
            self.segments.append(segment)
            for key in ("allocated_bytes", "reserved_bytes"):
                segment[key.replace("_bytes", "_delta_bytes")] = memory[key] - start[key]
                peak = memory["max_" + key]
                segment["max_" + key] = peak if peak >= max(start[key], memory[key]) else None
            if now < start["timestamp_ns"] or any(segment["max_" + key] is None
                                                   for key in ("allocated_bytes", "reserved_bytes")):
                raise RuntimeError("비중첩 메모리 구간의 경계 또는 peak 불일치")
            segment["peak_verified"] = True
            if final:
                self.tracking = False
                self.finished = True
            else:
                self.torch.cuda.reset_peak_memory_stats(self.device)
                self._check_reset(cuda_memory(self.torch, self.device), memory)
            return now
        except (Exception, KeyboardInterrupt) as error:
            self._record_error(name, error)
            raise

    def span(self, start, end):
        result = {
            "start_boundary": start, "end_boundary": end, "elapsed_s": None,
            "allocated_delta_bytes": None, "reserved_delta_bytes": None,
            "max_allocated_bytes": None, "max_reserved_bytes": None, "peak_verified": False,
        }
        if start is None or end is None or not 0 <= start < end < len(self.boundaries):
            return result
        before, after = self.boundaries[start], self.boundaries[end]
        result["elapsed_s"] = elapsed_seconds(before["timestamp_ns"], after["timestamp_ns"])
        for key in ("allocated_bytes", "reserved_bytes"):
            result[key.replace("_bytes", "_delta_bytes")] = after[key] - before[key]
        segments = self.segments[start:end]
        if (len(segments) != end - start or result["elapsed_s"] is None
                or any(s.get("start_boundary") != i or s.get("end_boundary") != i + 1 or not s.get("peak_verified")
                       or s.get("max_allocated_bytes") is None or s.get("max_reserved_bytes") is None
                       for i, s in enumerate(segments, start))):
            return result
        for key in ("max_allocated_bytes", "max_reserved_bytes"):
            result[key] = max(s[key] for s in segments)
        result["peak_verified"] = True
        return result

    def finish(self, name):
        if self.tracking:
            self.checkpoint(name, final=True)
        end = len(self.boundaries) - 1 if self.finished else None
        span = self.span(0, end)
        last = self.boundaries[end] if end is not None else {}
        return {
            "allocated_bytes": last.get("allocated_bytes"), "reserved_bytes": last.get("reserved_bytes"),
            "max_allocated_bytes": span["max_allocated_bytes"], "max_reserved_bytes": span["max_reserved_bytes"],
        }

    def _pre_hook(self, name, module, args, kwargs):
        if name == "vision":
            source = "hidden_states"
            value = args[0] if args else kwargs.get(source)
        else:
            source = "input_ids" if kwargs.get("input_ids") is not None else "inputs_embeds"
            value = kwargs.get(source)
        call = {
            "input_source": source, "input_shape": list(map(int, value.shape)) if value is not None else None,
            "pixel_values_present": kwargs.get("pixel_values") is not None,
            "deepstack_visual_embeds_present": kwargs.get("deepstack_visual_embeds") is not None,
            "start_boundary": None, "end_boundary": None, "parent": None,
        }
        shape = call["input_shape"]
        length_dim = 0 if name == "vision" else 1
        call["input_length"] = shape[length_dim] if shape is not None and len(shape) > length_dim else None
        if self.stack:
            parent, parent_index = self.stack[-1]
            call["parent"] = {"module": parent, "index": parent_index + 1}
        calls = self.calls[name]
        index = len(calls)
        call["index"] = index + 1
        calls.append(call)
        self.stack.append((name, index))
        self.checkpoint(f"{name}.{index + 1}.start")
        call["start_boundary"] = len(self.boundaries) - 1

    def _post_hook(self, name, module, args, kwargs, output):
        if not self.stack or self.stack[-1][0] != name:
            raise RuntimeError("forward hook 호출 순서 불일치")
        _, index = self.stack[-1]
        self.checkpoint(f"{name}.{index + 1}.end")
        self.calls[name][index]["end_boundary"] = len(self.boundaries) - 1
        self.stack.pop()

    @contextmanager
    def hooks(self, model):
        modules = {"model": model, "vision": model.model.visual, "text": model.model.language_model}
        with ExitStack() as stack:
            for name, module in modules.items():
                handle = module.register_forward_pre_hook(partial(self._pre_hook, name), with_kwargs=True)
                stack.callback(handle.remove)
                handle = module.register_forward_hook(partial(self._post_hook, name), with_kwargs=True)
                stack.callback(handle.remove)
            yield

    def report(self):
        end = len(self.boundaries) - 1 if self.finished else None
        return {
            "boundaries": self.boundaries, "segments": self.segments,
            "memory_span": self.span(0, end), "errors": self.errors,
            "unclosed_segment_start_boundary": len(self.boundaries) - 1 if self.boundaries and end is None else None,
            "open_calls": [{"module": name, "index": i + 1} for name, i in self.stack],
            "forward_calls": {
                name: [{**call, **self.span(call["start_boundary"], call["end_boundary"])} for call in calls]
                for name, calls in self.calls.items()
            },
        }


def summarize_forwards(calls):
    times = [call["elapsed_s"] for call in calls]
    valid = bool(calls) and all(call["peak_verified"] for call in calls)
    return {
        "count": len(calls), "sum_s": sum(times) if valid else None,
        "mean_s": mean(times) if valid else None, "min_s": min(times) if valid else None,
        "max_s": max(times) if valid else None,
        "max_allocated_bytes": max(c["max_allocated_bytes"] for c in calls) if valid else None,
        "max_reserved_bytes": max(c["max_reserved_bytes"] for c in calls) if valid else None,
    }


def validate_phases(phases, result, observer):
    report = result["phase_diagnostics"]
    calls = report["forward_calls"]
    count = result["generated_tokens"]
    expected = {"model": count, "vision": 1, "text": count}
    observed = {name: len(entries) for name, entries in calls.items()}
    validation = {"status": "FAIL", "expected_calls": expected, "observed_calls": observed}
    report["validation"] = validation
    if (count < 1 or observed != expected or len(observer.token_times_ns) != count
            or report["open_calls"] or not report["memory_span"]["peak_verified"]
            or any(not call["peak_verified"] for entries in calls.values() for call in entries)):
        raise RuntimeError("단계별 forward 횟수 또는 메모리 구간 검증 실패")

    timestamps = result["timestamps_ns"]
    vision = calls["vision"][0]
    if (result["prompt_tokens"] <= 1
            or vision["input_shape"] != result["input_tensors"]["pixel_values"]["shape"]):
        raise RuntimeError("Vision 입력 형태 불일치")
    first_model, first_text = calls["model"][0], calls["text"][0]
    if (vision["parent"] != {"module": "model", "index": 1}
            or not (first_model["start_boundary"] < vision["start_boundary"] < vision["end_boundary"]
                    < first_text["start_boundary"])):
        raise RuntimeError("첫 멀티모달 forward의 Vision/Text 호출 순서 불일치")

    boundaries = report["boundaries"]
    previous_token = timestamps["generate_start"]
    for index, (model_call, text_call, token_time) in enumerate(
            zip(calls["model"], calls["text"], observer.token_times_ns)):
        expected_length = result["prompt_tokens"] if index == 0 else 1
        text_shape = text_call["input_shape"]
        if (model_call["input_source"] != "input_ids" or model_call["input_shape"] != [1, expected_length]
                or text_call["input_source"] != "inputs_embeds" or text_shape is None
                or len(text_shape) != 3 or text_shape[:2] != [1, expected_length]
                or model_call["pixel_values_present"] != (index == 0)
                or text_call["deepstack_visual_embeds_present"] != (index == 0)):
            raise RuntimeError(f"forward {index + 1}의 입력 길이 또는 이미지 연결 검증 실패")
        start, text_start = model_call["start_boundary"], text_call["start_boundary"]
        end, text_end = model_call["end_boundary"], text_call["end_boundary"]
        if not (model_call["parent"] is None and text_call["parent"] == {"module": "model", "index": index + 1}
                and start < text_start < text_end < end
                and previous_token < boundaries[start]["timestamp_ns"]
                and boundaries[end]["timestamp_ns"] < token_time <= timestamps["generate_end"]):
            raise RuntimeError(f"forward {index + 1}의 호출 및 토큰 관측 순서 불일치")
        previous_token = token_time

    indices = {b["name"]: i for i, b in enumerate(boundaries)}
    phase_summary = {
        "vision_forward": vision, "first_model_forward": first_model, "first_text_forward": first_text,
        "generate_to_first_token_s": elapsed_seconds(timestamps["generate_start"], observer.first_ns),
        "decode_model_forwards": summarize_forwards(calls["model"][1:]),
        "decode_text_forwards": summarize_forwards(calls["text"][1:]),
    }
    for name, start, end in (
        ("preprocess_memory", "request_start", "preprocess_end"),
        ("gpu_transfer_memory", "preprocess_end", "transfer_end"),
        ("generate_to_first_token_memory", "generate_start", "first_token_observed"),
        ("first_token_to_generate_end_memory", "first_token_observed", "generate_end"),
    ):
        phase_summary[name] = phases.span(indices.get(start), indices.get(end))
        if not phase_summary[name]["peak_verified"]:
            raise RuntimeError(f"{name} 구간 메모리 peak 검증 실패")
    report["phase_summary"] = phase_summary
    validation["status"] = "PASS"


def record_error(result, error):
    result["status"] = "FAIL"
    result["error_type"] = type(error).__name__
    result["error"] = str(error)


def measure_request(torch, device, model, processor, image, result, *, phases=None, diagnose=False,
                    prompt=PROMPT, max_image_tokens=MAX_IMAGE_TOKENS, max_new_tokens=MAX_NEW_TOKENS):
    timestamps = result["timestamps_ns"] = {}
    observer = TokenObserver(phases if diagnose else None)
    returned = False
    try:
        if phases is None:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            result["cuda_before"] = cuda_memory(torch, device)
        else:
            result["cuda_before"] = phases.begin("request_begin")
        with phases.hooks(model) if diagnose else nullcontext():
            run_request(torch, device, model, processor, image, prompt, result, timestamps, observer,
                        checkpoint=phases.checkpoint if diagnose else None,
                        max_image_tokens=max_image_tokens, max_new_tokens=max_new_tokens)
        returned = True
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
            if phases is None:
                result["cuda_after"] = cuda_memory(torch, device)
            else:
                result["cuda_after"] = phases.finish("request_return" if returned else "request_failed")
                if result["cuda_after"]["max_allocated_bytes"] is None:
                    result["cuda_memory_error"] = "요청 전체 peak 집계 미확인"
        except Exception as error:
            result["cuda_memory_error"] = str(error)
        finally:
            if phases is not None:
                result.setdefault("cuda_after", dict.fromkeys(("allocated_bytes", "reserved_bytes",
                                                                "max_allocated_bytes", "max_reserved_bytes")))
                report = phases.report()
                report["request_returned"] = returned
                if diagnose:
                    result["phase_diagnostics"] = report
                    report["token_times_ns"] = observer.token_times_ns
                    report["validation"] = {"status": "INCOMPLETE"}
                else:
                    result["phase_memory"] = report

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
    if diagnose:
        validate_phases(phases, result, observer)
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


def benchmark(warmup, runs, diagnose_phases=False, variant=None):
    if variant is not None and diagnose_phases:
        raise ValueError("Lab 06-F 성능 측정과 단계별 진단은 함께 사용할 수 없습니다.")
    configure_environment(offline=True)
    project_path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    prefix = "diagnostic-" if diagnose_phases else "run-"
    if variant is not None:
        prefix = f"compare-{variant}-"
    output = Path(tempfile.mkdtemp(prefix=prefix, dir=RESULT_DIR))
    purpose = "Lab 05-F 단계별 진단 측정" if diagnose_phases else "Lab 05-E 성능 측정"
    if variant is not None:
        purpose = "Lab 06-F BF16 및 전체 down_proj INT4 성능 비교"
    result = new_result(IMAGE_PATH, PROMPT, purpose)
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
    if diagnose_phases:
        result["instrumentation"].update({
            "diagnose_phases": True, "hooks_during_measurement_only": True,
            "phase_timing": "device_synchronized_wall_clock_including_nested_hook_overhead",
            "peak_tracking": "non_overlapping_segments_max",
        })
    if variant is not None:
        result["conditions"]["variant"] = variant
        result["instrumentation"].update({
            "diagnose_phases": False, "module_hooks": False, "finite_checks": False,
        })
        result["replacement"] = {"module_names": [], "module_count": 0}
    result["clock_anchor"] = {"monotonic_ns": perf_counter_ns(), "utc": datetime.now(timezone.utc).isoformat()}
    result["requests"] = []
    loading = result["loading"] = {"timestamps_ns": {}, "status": "FAIL"}
    monitor = ResourceMonitor(output)
    try:
        monitor.start()
        image = read_image(IMAGE_PATH, PROMPT, result)
        if variant is not None:
            from int4_vlm_smoke_test import IMAGE_SHA256

            if result["image_sha256"] != IMAGE_SHA256:
                raise RuntimeError("Lab 05-E bus 이미지 SHA-256 불일치")
        torch, device = initialize_runtime(result)
        phases = PhaseObserver(torch, device) if diagnose_phases else None
        try:
            if phases is None:
                torch.cuda.reset_peak_memory_stats(device)
                loading["cuda_before"] = cuda_memory(torch, device)
            else:
                loading["cuda_before"] = phases.begin("load_begin")
            model, processor = load_model_and_processor(
                torch, device, result, loading["timestamps_ns"], checkpoint=phases.checkpoint if phases else None,
            )
            loading["status"] = "PASS"
        except (Exception, KeyboardInterrupt) as error:
            record_error(loading, error)
            raise
        finally:
            loading["ended_at_ns"] = perf_counter_ns()
            try:
                if phases is None:
                    loading["cuda_after"] = cuda_memory(torch, device)
                else:
                    loading["cuda_after"] = phases.finish("load_return" if loading["status"] == "PASS" else "load_failed")
                    if loading["cuda_after"]["max_allocated_bytes"] is None:
                        loading["cuda_memory_error"] = "로딩 전체 peak 집계 미확인"
            except Exception as error:
                loading["cuda_memory_error"] = str(error)
            finally:
                if phases is not None:
                    loading.setdefault("cuda_after", dict.fromkeys(("allocated_bytes", "reserved_bytes",
                                                                     "max_allocated_bytes", "max_reserved_bytes")))
                    loading["phase_memory"] = phases.report()
        if "cuda_memory_error" in loading:
            error = RuntimeError(loading["cuda_memory_error"])
            record_error(loading, error)
            raise error
        if variant == "int4-all-down-proj":
            from int4_vlm_smoke_test import (
                ALL_TARGETS, GROUP_SIZE, INNER_K_TILES, replace_targets, validate_targets,
            )

            result["conditions"].update({
                "target_modules": list(ALL_TARGETS), "target_module_count": 28,
                "group_size": GROUP_SIZE, "inner_k_tiles": INNER_K_TILES,
            })
            result["stage"] = "INT4 모듈 교체"
            quantization = result["quantization"] = {
                "status": "FAIL", "started_at_ns": perf_counter_ns(),
            }
            replacement = result["replacement"]
            try:
                validate_targets(torch, device, model, ALL_TARGETS, result.setdefault("target_validation", {}))
                replace_targets(torch, device, model, ALL_TARGETS, replacement, quantization)
                if replacement["module_count"] != 28 or set(replacement["module_names"]) != set(ALL_TARGETS):
                    raise RuntimeError("전체 down_proj INT4 교체 대상 이름 또는 개수 불일치")
            except (Exception, KeyboardInterrupt) as error:
                record_error(quantization, error)
                raise
            finally:
                quantization["ended_at_ns"] = perf_counter_ns()
                quantization["total_s"] = elapsed_seconds(
                    quantization["started_at_ns"], quantization["ended_at_ns"],
                )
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
                measure_request(torch, device, model, processor, image, request,
                                phases=phases, diagnose=diagnose_phases and kind == "measurement")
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
        cleanup_error = None
        try:
            monitor.stop()
        except (Exception, KeyboardInterrupt) as error:
            cleanup_error = error
            monitor.errors["cleanup"] = {"error_type": type(error).__name__, "error": str(error)}
            if result["status"] == "PASS":
                record_error(result, error)
        stamps = loading["timestamps_ns"]
        loading["model_s"] = elapsed_seconds(stamps.get("load_start"), stamps.get("model_loaded"))
        loading["processor_s"] = elapsed_seconds(stamps.get("processor_start"), stamps.get("load_end"))
        loading["total_s"] = elapsed_seconds(stamps.get("load_start"), stamps.get("load_end"))
        loading["resources"] = resource_summary(
            monitor.memory, monitor.gpu, stamps.get("load_start"),
            stamps.get("load_end", loading.get("ended_at_ns")),
        )
        if "quantization" in result:
            quantization = result["quantization"]
            quantization["resources"] = resource_summary(
                monitor.memory, monitor.gpu, quantization["started_at_ns"], quantization.get("ended_at_ns"),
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
        if cleanup_error is not None:
            raise cleanup_error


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
    parser.add_argument("--runs", type=positive_int, help="측정 횟수 (기본 일반 3, 진단 1)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnose-phases", action="store_true", help="측정 요청별 동기화된 forward 및 메모리 구간 진단")
    mode.add_argument("--variant", choices=("bf16", "int4-all-down-proj"),
                      help="Lab 06-F 비교 구성 (생략 시 기존 Lab 05-E 성능 측정)")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupt_on_signal)
    runs = args.runs if args.runs is not None else (1 if args.diagnose_phases else 3)
    benchmark(args.warmup, runs, args.diagnose_phases, args.variant)


if __name__ == "__main__":
    main()
