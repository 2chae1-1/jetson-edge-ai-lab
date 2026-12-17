# Lab 04. PyTorch & YOLO26n Engineering

**상태 · Completed**

Jetson Orin Nano Super에서 PyTorch CUDA 환경을 구축하고, YOLO26n의 CPU·GPU 단일 이미지 추론을 구현했다. 같은 입력 크기, PyTorch 스레드 설정과 FP32 Tensor를 사용해 세 정책의 반복 지연 시간을 비교하고, 별도 실행으로 GPU 정책 간 Raw Output 오차를 확인했다.

| 단계 | 문서 | 주요 결과 |
| --- | --- | --- |
| 04-A | [PyTorch 추론 환경 구축](../../pytorch_inference.md) | Jetson용 PyTorch 설치, NumPy ABI 해결, CUDA 행렬 곱셈 검증 |
| 04-B | [YOLO26n 추론 파이프라인](../../yolo_inference.md) | CPU와 CUDA GPU에서 Person 4개·Bus 1개 탐지, JSON·시각화 저장 |
| 04-C | [통제 FP32 벤치마크](../../yolo_benchmark.md) | 조건별 100회 측정, 동일 IEEE FP32 GPU Speedup 약 20.30×, GPU 정책 간 Raw Output 오차 분석 |

04-B는 원본 비율을 유지하는 `rect=True` 단일 실행이다. 04-C는 `rect=False`로 640 × 640 입력과 측정 경계를 맞췄다. 장치 간 지연 시간 비교에는 04-C의 동일 IEEE FP32 결과를 사용한다.

[Lab 목차](../README.md) · [다음 Lab 05 · VLM 배포](../lab-05-vlm-deployment/README.md)
