# Project development rules

- Keep implementations minimal, simple, and reusable. Read existing files before making changes.
- Keep source code, models, data, logs, caches, and results inside the project root whenever technically possible. Report any need for storage outside the root and obtain approval before using it, including for Docker images and external model caches.
- Obtain explicit approval before modifying or deleting files outside the project root, using sudo, installing system packages, or changing JetPack, CUDA, TensorRT, drivers, power modes, or system services.
- Isolate Python dependencies in a virtual environment or Docker. Obtain approval before downloading large models or dependencies.
- Run all AI inference locally on the Jetson. Verify actual GPU acceleration for accelerated runs.
- Record commands, dependencies, experimental conditions, and benchmark results.
- Keep credentials, model weights, caches, virtual environments, and large datasets out of Git. Do not commit or push automatically.
- End each task report with verification results, unchecked items, and potential risks.
- 앞으로 모든 작업 보고와 기술 문서는 한국어로 작성한다. 단, 코드 변수명과 함수명은 영어로 유지한다.
- 기술 문서는 실험 목적, 배경 지식, 실험 환경, 구현 방법, 실제 결과, 결과 분석, 트러블슈팅, 한계 및 참고 자료를 중심으로 작성한다. 재현에 필요한 명령어·의존성·실험 조건을 기록하고, 실제 확인한 결과와 해석·미확인 항목을 구분하며 검증하지 않은 성능이나 구현 결과를 사실로 추가하지 않는다.
- 기능 검증 완료 시 변경 내용에 적절한 Conventional Commits 형식(type: 한국어 설명)의 한국어 커밋 메시지를 제안한다. Git 커밋 및 Push는 자동으로 수행하지 않는다.
