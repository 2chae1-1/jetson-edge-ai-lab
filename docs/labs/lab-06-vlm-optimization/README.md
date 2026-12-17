# Lab 06. VLM Optimization

**상태 · Planned**

[Lab 05](../lab-05-vlm-deployment/README.md)에서 정할 VLM 기준선에 최적화를 적용하고, Jetson Orin Nano Super에서 메모리·지연 시간·답변 품질의 변화를 비교할 계획이다. 적용 범위는 선정 모델과 Runtime의 연산 지원을 확인한 뒤 결정한다.

| Sub Lab | 기술 | 실험 계획 |
| --- | --- | --- |
| 06-A | FP16 | 지원되는 구간의 Half Precision Inference와 메모리·지연 시간 변화 확인 |
| 06-B | INT8 / INT4 | 가중치 및 활성화의 정밀도 설정별 Quantization 적용 가능성과 품질 변화 비교 |
| 06-C | Vision Token Compression | Vision Token 수를 줄였을 때 Prefill 비용과 이미지 질의응답 품질 비교 |
| 06-D | KV Cache | 컨텍스트·생성 길이가 증가할 때 Cache의 메모리 사용량과 Decode 속도 분석 |
| 06-E | TensorRT | Vision Encoder 또는 LLM 서브그래프의 변환 가능성과 엔진 실행 범위 확인 |
| 06-F | Comparative Benchmark | 같은 이미지, 질문, 생성 조건에서 기준선과 최적화 구성을 반복 측정 |

## π₀.₅ Lightweighting 경험과 연결

이전 π₀.₅ Lightweighting 프로젝트의 W8A8 / INT8 Quantization, Structured FFN Pruning, Vision Token Compression, Vision Feature 분석 경험을 실험 설계에 참고한다. W8A8은 가중치와 활성화에 모두 8비트 정밀도를 적용하는 구성이며, VLM에서 이를 사용할 수 있는지는 연산과 Runtime 지원에 따라 확인한다. Structured FFN Pruning과 Vision Feature 분석은 이전 프로젝트의 경험이다. 표의 항목은 이 저장소의 향후 VLM 실험이다.

동일한 데이터와 생성 조건으로 TTFT, Tokens/sec, RAM과 답변 품질을 비교할 계획이다. 최적화 구성을 한 번에 하나씩 바꿔 효과를 확인하고, 실행 중 자원 관측과 Runtime 로그를 근거로 병목 변화를 해석한다. 적용 결과와 성능 수치는 실험 후 기록한다.

[Lab 목차](../README.md)
