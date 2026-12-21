"""Lab 06-I: 이미지 토큰 예산 비교를 위한 BF16/INT4 품질 기준선 준비."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sys
import tempfile

from benchmark import (
    INTERVAL_MS, ResourceMonitor, interrupt_on_signal, measure_request,
    memory_sample, record_error, resource_summary, sample_intervals, summarize_requests,
)
from common import PROJECT_ROOT, configure_environment, project_path, sha256_file
from inference import initialize_runtime, load_model_and_processor, new_result, read_image
from int4_vlm_smoke_test import (
    ALL_TARGETS, GROUP_SIZE, INNER_K_TILES, SEED, memory_stage, replace_targets, validate_targets,
)

CASE_FILE = PROJECT_ROOT / "docs/labs/lab-06-vlm-optimization/quality_cases.csv"
RESULT_DIR = PROJECT_ROOT / "results/vlm/quality_baseline"
MAX_NEW_TOKENS = 128
VARIANTS = ("bf16", "int4-all-down-proj")
CASE_KEYS = ("item_id", "category", "image_path", "image_sha256", "question")
REFERENCE_KEYS = ("reference_status", "reference", "reviewer", "reference_notes")
CATEGORIES = {"scene", "object", "count", "spatial", "ocr"}
SMOKE_IDS = ("Q01", "Q09")
SCORE_FIELDS = ("fact_accuracy", "instruction_following", "unsupported_claims", "answer_completeness")


def load_cases(path):
    with project_path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != CASE_KEYS + REFERENCE_KEYS:
            raise ValueError("평가표 헤더가 일치하지 않습니다.")
        cases = list(reader)
    if not 8 <= len(cases) <= 12 or len({row["item_id"] for row in cases}) != len(cases):
        raise ValueError("고유 항목 ID 8~12개가 필요합니다.")
    for case in cases:
        if (None in case or any(value is None for value in case.values())
                or any(not case[key].strip() for key in CASE_KEYS)
                or case["category"] not in CATEGORIES):
            raise ValueError(f"잘못된 평가 항목: {case}")
        if case["reference_status"] not in ("pending", "confirmed"):
            raise ValueError(f"정답 상태 오류: {case['item_id']}")
        if case["reference_status"] == "confirmed" and not all(
                (case[key] or "").strip() for key in ("reference", "reviewer")):
            raise ValueError(f"확정 정답과 검토자가 필요합니다: {case['item_id']}")
        image_path = Path(case["image_path"])
        if image_path.is_absolute() or not project_path(PROJECT_ROOT / image_path).is_file():
            raise ValueError(f"프로젝트 내부 이미지가 필요합니다: {image_path}")
        if sha256_file(PROJECT_ROOT / image_path) != case["image_sha256"]:
            raise ValueError(f"이미지 SHA-256 불일치: {case['item_id']}")
    return cases


def select_cases(cases, scope):
    if scope == "full":
        return cases
    if scope != "smoke":
        raise ValueError("평가 범위 오류")
    by_id = {case["item_id"]: case for case in cases}
    return [by_id[item_id] for item_id in SMOKE_IDS]


def read_case_image(case, result):
    image = read_image(PROJECT_ROOT / case["image_path"], case["question"], result)
    if result["image_sha256"] != case["image_sha256"]:
        raise ValueError(f"이미지 SHA-256 불일치: {case['item_id']}")
    return image


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def new_output(prefix):
    project_path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=RESULT_DIR))


def run(args):
    cases = select_cases(load_cases(args.cases), args.scope)
    configure_environment(offline=True)
    os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "0"
    output = new_output(f"{args.scope}-{args.variant}-{args.max_image_tokens}-")
    result = new_result(PROJECT_ROOT / cases[0]["image_path"], cases[0]["question"], "Lab 06-I 품질 기준선")
    del result["image_path"], result["prompt"]
    result.update(scope=args.scope, cases=cases, case_file=str(args.cases), requests=[],
                  case_file_sha256=sha256_file(args.cases), replacement={"module_count": 0, "module_names": []})
    conditions = result["conditions"]
    conditions.update(variant=args.variant, max_image_tokens=args.max_image_tokens,
                      max_new_tokens=MAX_NEW_TOKENS, seed=SEED, temperature=1.0, top_p=1.0, top_k=50,
                      pytorch_tunableop_enabled=False)
    result["instrumentation"] = {"warmup": 1, "measurements_per_item": 1, "interval_ms": INTERVAL_MS,
                                 "generated_tokens_include_eos": True, "preloaded_rgb": True,
                                 "module_hooks": False, "clock": "perf_counter_ns"}
    monitor = ResourceMonitor(output)
    try:
        if Path(sys.prefix).resolve() != (PROJECT_ROOT / ".venv-vlm").resolve():
            raise RuntimeError("프로젝트의 .venv-vlm Python이 필요합니다.")
        # 모델 로딩 전 선택된 원본 이미지의 디코딩까지 확인한다.
        for case in cases:
            read_case_image(case, {})
        monitor.start()
        torch, device = initialize_runtime(result)
        if torch.__version__ != "2.8.0" or result["versions"]["transformers"] != "4.57.6":
            raise RuntimeError("Lab 06-F의 PyTorch 2.8.0 및 Transformers 4.57.6이 필요합니다.")
        torch.manual_seed(SEED)
        with memory_stage(torch, device, result.setdefault("loading", {})):
            model, processor = load_model_and_processor(torch, device, result)
        if any(module.training for module in model.modules()):
            raise RuntimeError("전체 모델의 eval 상태 확인 실패")
        if args.variant == VARIANTS[1]:
            conditions.update(target_modules=list(ALL_TARGETS), target_module_count=len(ALL_TARGETS),
                              group_size=GROUP_SIZE, inner_k_tiles=INNER_K_TILES)
            result["stage"] = "INT4 모듈 교체"
            validate_targets(torch, device, model, ALL_TARGETS, result.setdefault("target_validation", {}))
            replace_targets(torch, device, model, ALL_TARGETS, result["replacement"],
                            result.setdefault("quantization", {}))
            if result["replacement"]["module_count"] != len(ALL_TARGETS):
                raise RuntimeError("전체 down_proj INT4 교체 개수 불일치")
        for index, case in enumerate([cases[0], *cases]):
            kind = "warmup" if index == 0 else "measurement"
            request = new_result(PROJECT_ROOT / case["image_path"], case["question"], result["purpose"])
            request.update(item_id=case["item_id"], category=case["category"], kind=kind, index=index,
                           conditions=conditions)
            result["requests"].append(request)
            result["stage"] = f"{kind} {case['item_id']}"
            print(result["stage"], flush=True)
            try:
                image = read_case_image(case, request)
                request["system_before"] = memory_sample()
                measure_request(torch, device, model, processor, image, request,
                                prompt=case["question"], max_image_tokens=args.max_image_tokens,
                                max_new_tokens=MAX_NEW_TOKENS)
                if request["finish_reason"] == "unknown":
                    raise RuntimeError("생성 종료 사유 미확인")
                request["completeness_status"] = (
                    "limit_reached_unverified" if request["token_limit_reached"] else "human_review_required"
                )
                request["system_after"] = memory_sample()
                print(f"{request['finish_reason']} | {request['response']}", flush=True)
            except (Exception, KeyboardInterrupt) as error:
                record_error(request, error)
                raise
            finally:
                model.model.rope_deltas = None
        result.update(status="PASS", stage="완료")
    except (Exception, KeyboardInterrupt) as error:
        record_error(result, error)
        raise
    finally:
        try:
            monitor.stop()
        except (Exception, KeyboardInterrupt) as error:
            record_error(result, error)
            raise
        finally:
            for request in result["requests"]:
                stamps = request.get("timestamps_ns", {})
                request["resources"] = resource_summary(
                    monitor.memory, monitor.gpu, stamps.get("request_start"),
                    stamps.get("response_end", request.get("ended_at_ns")),
                )
            result["gpu_activity_observed"] = any(
                (request["resources"]["gpu_sample_max_percent"] or 0) > 0
                for request in result["requests"] if request["status"] == "PASS"
            )
            result["resource_collection"] = {"errors": monitor.errors,
                                             "memory_sampling": sample_intervals(monitor.memory),
                                             "gpu_sampling": sample_intervals(monitor.gpu)}
            result["summary"] = summarize_requests(result["requests"])
            result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(output / "result.json", result)
            print(f"{result['status']} | {output / 'result.json'}", flush=True)


def measured_requests(result, variant):
    if result["status"] != "PASS" or result["conditions"]["variant"] != variant:
        raise ValueError(f"완료된 {variant} 결과가 필요합니다.")
    measurements = [request for request in result["requests"] if request["kind"] == "measurement"]
    if ([request["item_id"] for request in measurements] != [case["item_id"] for case in result["cases"]]
            or any(request["status"] != "PASS" for request in measurements)):
        raise ValueError("평가 항목 누락 또는 실패")
    return measurements


def compare_results(bf16, int4, cases):
    shared = ("device", "dtype", "attention", "batch_size", "max_image_tokens", "max_new_tokens",
              "do_sample", "num_beams", "use_cache", "offload", "local_files_only", "seed",
              "temperature", "top_p", "top_k")
    if (any(bf16[key] != int4[key] for key in ("model_id", "model_revision", "scope", "versions", "gpu"))
            or any(bf16["conditions"][key] != int4["conditions"][key] for key in shared)):
        raise ValueError("비교 실행 조건 불일치")
    if (bf16["replacement"]["module_count"] != 0
            or int4["replacement"]["module_count"] != len(ALL_TARGETS)
            or set(int4["replacement"]["module_names"]) != set(ALL_TARGETS)):
        raise ValueError("INT4 교체 범위 불일치")
    expected = select_cases(cases, bf16["scope"])
    for result in (bf16, int4):
        if [[case[key] for key in CASE_KEYS] for case in result["cases"]] != [
                [case[key] for key in CASE_KEYS] for case in expected]:
            raise ValueError("평가 항목 또는 이미지 SHA-256 불일치")
    pairs = []
    reviews = []
    for case, left, right in zip(expected, measured_requests(bf16, VARIANTS[0]),
                                 measured_requests(int4, VARIANTS[1])):
        for request in (left, right):
            if (request["image_sha256"] != case["image_sha256"] or request["prompt"] != case["question"]
                    or request["image_path"] != case["image_path"]):
                raise ValueError(f"요청 입력 불일치: {case['item_id']}")
        if any(left[key] != right[key] for key in ("prompt_tokens", "image_tokens", "eos_token_ids")):
            raise ValueError(f"실제 입력 토큰 또는 EOS 불일치: {case['item_id']}")
        length_equal = left["generated_tokens"] == right["generated_tokens"]
        pairs.append({"item_id": case["item_id"], "category": case["category"],
                      "generated_length_equal": length_equal,
                      "generated_tokens": {"bf16": left["generated_tokens"], "int4": right["generated_tokens"]},
                      "image_tokens": left["image_tokens"], "prompt_tokens": left["prompt_tokens"],
                      "metrics": {"bf16": left["metrics"], "int4": right["metrics"]},
                      "cuda_after": {"bf16": left["cuda_after"], "int4": right["cuda_after"]},
                      "resources": {"bf16": left["resources"], "int4": right["resources"]},
                      "finish_reasons": {"bf16": left["finish_reason"], "int4": right["finish_reason"]}})
        for variant, request in zip(VARIANTS, (left, right)):
            reviews.append({**case, "scope": bf16["scope"],
                            "max_image_tokens": bf16["conditions"]["max_image_tokens"],
                            "variant": variant, "response": request["response"],
                            "finish_reason": request["finish_reason"],
                            "completeness_status": request["completeness_status"],
                            "generated_tokens": request["generated_tokens"],
                            "fact_accuracy": "", "instruction_following": "", "unsupported_claims": "",
                            "answer_completeness": "", "quality_reviewer": "", "review_notes": ""})
    return {"scope": bf16["scope"], "max_image_tokens": bf16["conditions"]["max_image_tokens"],
            "paired_items": len(pairs), "same_generated_length_items": sum(p["generated_length_equal"] for p in pairs),
            "bf16": summarize_requests(bf16["requests"]), "int4": summarize_requests(int4["requests"]),
            "pairs": pairs, "quality_status": "human_review_required"}, reviews


def compare(args):
    cases = load_cases(args.cases)
    with project_path(args.bf16).open(encoding="utf-8") as stream:
        bf16 = json.load(stream)
    with project_path(args.int4).open(encoding="utf-8") as stream:
        int4 = json.load(stream)
    summary, reviews = compare_results(bf16, int4, cases)
    output = new_output("comparison-")
    summary["source_results"] = {variant: {"path": str(path), "sha256": sha256_file(path)}
                                 for variant, path in zip(VARIANTS, (args.bf16, args.int4))}
    write_json(output / "comparison.json", summary)
    with (output / "review.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reviews[0]))
        writer.writeheader()
        writer.writerows(reviews)
    print(output, flush=True)


def summarize_quality(reviews, cases):
    """확정 정답과 양쪽 채점이 있는 항목만 지표별로 집계한다."""
    if not reviews or len({(row["scope"], row["max_image_tokens"]) for row in reviews}) != 1:
        raise ValueError("채점표 평가 범위 또는 이미지 상한 불일치")
    by_id = {case["item_id"]: case for case in select_cases(cases, reviews[0]["scope"])}
    paired = {}
    for row in reviews:
        case = by_id[row["item_id"]]
        if any(row[key] != case[key] for key in CASE_KEYS + REFERENCE_KEYS):
            raise ValueError(f"평가표와 채점표 불일치: {row['item_id']}")
        variants = paired.setdefault(row["item_id"], {})
        variant = row["variant"]
        if variant not in VARIANTS or variant in variants:
            raise ValueError("채점표 구성 중복 또는 오류")
        if any(row[field] not in ("", "0", "1") for field in SCORE_FIELDS):
            raise ValueError("채점값은 빈칸, 0, 1만 허용합니다.")
        if any(row[field] for field in SCORE_FIELDS):
            if case["reference_status"] != "confirmed" or not row["quality_reviewer"].strip():
                raise ValueError("확정 정답과 품질 검토자가 있는 경우에만 채점할 수 있습니다.")
        if (row["finish_reason"] in ("max_new_tokens", "eos_at_token_limit")
                or row["completeness_status"] == "limit_reached_unverified") and row["answer_completeness"]:
            raise ValueError("생성 상한 도달 항목의 완결성은 미확인으로 유지해야 합니다.")
        variants[variant] = row
    if set(paired) != set(by_id) or any(set(variants) != set(VARIANTS) for variants in paired.values()):
        raise ValueError("양쪽 구성의 채점표 행이 필요합니다.")
    summary = {"scope": reviews[0]["scope"], "max_image_tokens": int(reviews[0]["max_image_tokens"]),
               "items": len(paired), "confirmed_reference_items": sum(
        by_id[item_id]["reference_status"] == "confirmed" for item_id in paired), "metrics": {}}
    for field in SCORE_FIELDS:
        valid = [variants for variants in paired.values() if all(variants[v][field] for v in VARIANTS)]
        summary["metrics"][field] = {"paired_count": len(valid), "excluded_count": len(paired) - len(valid)}
        for variant in VARIANTS:
            ones = sum(int(variants[variant][field]) for variants in valid)
            summary["metrics"][field][variant] = {"ones": ones, "rate": ones / len(valid) if valid else None}
    return summary


def score(args):
    with project_path(args.review).open(encoding="utf-8-sig", newline="") as stream:
        reviews = list(csv.DictReader(stream))
    summary = summarize_quality(reviews, load_cases(args.cases))
    summary["review_path"] = str(args.review)
    summary["review_sha256"] = sha256_file(args.review)
    output = new_output("quality-summary-")
    write_json(output / "quality_summary.json", summary)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=CASE_FILE, help="프로젝트 내부 평가표 CSV")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="평가표·이미지 SHA-256 및 RGB 디코딩 CPU 검증")
    execute = commands.add_parser("run", help="선택한 한 구성만 GPU 실행")
    execute.add_argument("--variant", choices=VARIANTS, required=True)
    execute.add_argument("--scope", choices=("smoke", "full"), default="smoke")
    execute.add_argument("--max-image-tokens", type=int, choices=(256, 128, 64), default=256)
    aggregate = commands.add_parser("compare", help="동일 조건의 두 결과 집계 및 사람 채점표 생성")
    aggregate.add_argument("--bf16", type=Path, required=True)
    aggregate.add_argument("--int4", type=Path, required=True)
    scoring = commands.add_parser("score", help="사람이 채점한 항목만 양쪽 구성별 집계")
    scoring.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupt_on_signal)
    if args.command == "validate":
        cases = load_cases(args.cases)
        for case in cases:
            read_case_image(case, {})
        print(f"PASS | {len(cases)}개 이미지·질문, 정답 확정 {sum(c['reference_status'] == 'confirmed' for c in cases)}개")
    elif args.command == "run":
        run(args)
    elif args.command == "compare":
        compare(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
