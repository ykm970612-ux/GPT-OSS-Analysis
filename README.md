# GPT-OSS Analysis

OpenAI의 공개 가중치 언어 모델 GPT-OSS를 대상으로, 실제 PyTorch 구현과 수학적 원리를 연결해서 학습하는 오픈소스 분석 기록이다.

## 분석 목표

- LLM이 입력을 토큰으로 변환하고 벡터 연산으로 처리하는 과정 이해
- RMSNorm과 Mixture of Experts(MoE)의 구조, 설계 목적 및 구현 분석
- 선형대수·확률·통계와 실제 텐서 연산의 연결
- 학습 내용을 문서화하고 후속 탐구 과제를 관리

## 목차

| 단계 | 주제 | 범위 |
|---|---|---|
| 01 | [GPT-OSS 개요 및 저장소 구조](01-model-overview/README.md) | 모델 개요, 파일 구조 |
| 03 | [Tokenization & Embedding](03-tokenization-embedding/README.md) | 토큰 ID, 임베딩 및 출력 개념 |
| 04 | [RMSNorm](04-rmsnorm/README.md) | 수식, 차원, 구현 |
| 06 | [Mixture of Experts](06-moe/README.md) | Router, Top-k, SwiGLU, Expert 가중합 |
| 07 | [Mathematics](07-mathematics/README.md) | 분석에 사용된 수학, 추가 학습 계획 |
| 08 | [Study Log](08-study-log/README.md) | 학습 및 발표 정리 |

02(전체 아키텍처 상세)와 05(Attention 상세)는 현재 분석 범위에서 제외하였다. 번호는 추후 확장을 위해 유지한다.

## 분석 기준과 한계

- 2026년 11~12월 오픈런 활동에서 작성한 구조 및 코드 분석 발표자료를 바탕으로 정리했다.
- 공개된 GPT-OSS PyTorch 참조 구현을 기준으로 하며, 예시는 특별한 표시가 없다면 120B 기본 설정과 단일 프로세스(`world_size=1`)의 차원을 사용한다.
- 공식 코드의 현재 확인된 blob SHA: `9180d4936860cfd2a95447245904a893a6aa607e` (model.py).
- 정적 코드 분석 및 수식 검토 기록이며, 실제 모델 실행이나 성능 측정 결과는 포함하지 않는다. 개별 학습이 끝나지 않은 수학 주제는 07에 별도 표시했다.
- 모델의 원본 가중치와 구현 파일을 복제하지 않고 분석 문서와 공식 링크만 제공한다.

## 참고 자료

- [OpenAI GPT-OSS 공식 저장소](https://github.com/openai/gpt-oss)
- [PyTorch 참조 구현 model.py](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py)
- [GPT-OSS 모델 카드](https://arxiv.org/abs/2508.10925)
- [OpenAI Harmony](https://github.com/openai/harmony)

공식 GPT-OSS 코드 및 가중치의 라이선스는 Apache 2.0이다. 이 저장소는 독립적인 학습 기록이며 공식 프로젝트가 아니다.
