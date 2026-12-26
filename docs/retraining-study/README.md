# 재학습 심화 실험

신경호 · 2026년 12월

팀 프로젝트 FraudOps에서 맡은 재학습을 주제 세 가지로 나눠 따로 실험한 기록입니다. 공개 데이터 IEEE-CIS를 쓴 실험 결과이며, 운영 성과가 아닙니다.

| 위치 | 내용 |
| --- | --- |
| [01-retraining-timing](01-retraining-timing/README.md) | 언제 재학습할까. [계획서](01-retraining-timing/PROTOCOL.md), 코드, 결과 |
| [02-model-trust](02-model-trust/README.md) | 새 모델을 믿어도 될까. [계획서](02-model-trust/PROTOCOL.md), 코드, 결과 |
| [03-safe-repeat](03-safe-repeat/README.md) | 반복해도 안전할까. [계획서](03-safe-repeat/PROTOCOL.md), 고친 DAG와 시험 코드, 결과 |
| [study](study) | 세 주제가 함께 쓰는 코드 |
| [RUN.md](RUN.md) | 다시 실행하는 방법과 올리지 않은 파일 |
| [REFACTORING.md](REFACTORING.md) | 실험 뒤에 코드 구조를 정리한 기록과 결과가 같은지 확인한 방법 |

실험은 팀 저장소의 `cb70ab8` 시점 코드로 했습니다. 이 저장소의 재학습 코드는 그 뒤에 [구조를 바꾼 것](../refactoring.md)이라 파일 위치가 다릅니다. 3번 주제의 이력 저장은 실험용 사본에만 있고, 지금의 재학습 코드에는 넣지 않았습니다.
