# Lab 05. On-Device VLM Deployment

**상태 · Planned**

Jetson Orin Nano Super 8GB에서 이미지와 자연어 질문을 입력받아 답변을 생성하는 VLM을 로컬에 배포할 계획이다. 모델 후보는 Vision Encoder와 LLM의 크기, 이미지당 Vision Token 수, 컨텍스트 길이에 따른 메모리 요구량, ARM64·CUDA Runtime 지원 여부를 기준으로 검토한다. 모델 선정, 다운로드 및 배포는 예정 단계다.

| Sub Lab | 주제 | 실험 계획 |
| --- | --- | --- |
| 05-A | Model Selection | Jetson 8GB의 공유 메모리 예산과 Runtime을 기준으로 경량 VLM 후보 비교 |
| 05-B | Initial Deployment | 로컬 가중치 로드, 실제 모델·Tensor 장치 및 첫 응답 확인 |
| 05-C | Inference Pipeline | 이미지 전처리, 질문 토큰화, Vision Token 결합, 답변 생성까지 구현 |
| 05-D | Model Architecture | Vision Encoder, 연결 모듈, LLM의 입력과 출력 및 메모리 역할 분석 |
| 05-E | Performance Benchmark | TTFT(Time to First Token), 생성 Tokens/sec, RAM, GPU 사용률 측정 |
| 05-F | Bottleneck Analysis | 이미지 처리, Prefill, Decode 구간의 시간 및 메모리 비교 |

예상 파이프라인은 이미지 전처리 → Vision Encoder → LLM 입력 결합 → Prefill → Decode다. 기준선에는 모델·Runtime 버전, 이미지 크기와 해상도 처리 방식, 질문·출력 토큰 수, Warm-up과 반복 횟수를 기록할 계획이다. TTFT는 요청 시작부터 첫 출력 토큰까지로 정의하고, 지속 생성 속도는 Decode 구간을 기준으로 측정한다. Jetson의 공유 RAM과 GPU 사용률은 실행 시간과 대응되도록 수집할 계획이다.

[이전 Lab 04 · YOLO26n](../lab-04-yolo26n/README.md) · [Lab 목차](../README.md) · [다음 Lab 06 · VLM 최적화](../lab-06-vlm-optimization/README.md)
