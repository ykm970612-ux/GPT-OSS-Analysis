# 01. GPT-OSS 개요 및 저장소 구조

## GPT-OSS란?

GPT-OSS는 OpenAI가 2025년 8월 공개한 open-weight LLM이다. 전체 학습 데이터와 훈련 파이프라인 전체가 공개된 것이 아니라, 모델 가중치와 참조 구현을 공개한 것이다.

| 모델 | 전체 파라미터 | 토큰당 활성 파라미터 |
|---|---:|---:|
| GPT-OSS-20B | 약 21B | 약 3.6B |
| GPT-OSS-120B | 약 117B | 약 5.1B |

B는 Billion(10억)을 뜻하며 바이트(Byte)가 아니다. 활성 파라미터는 해당 토큰 처리에 사용되는 파라미터 규모를 의미한다. MoE가 모든 Expert를 동시에 실행하지 않는다는 점이 전체 규모와 활성 규모의 차이를 설명한다.

## 저장소 구조

2026년 11~12월 구조 분석 발표자료를 기준으로 조사한 주요 경로이다. 저장소는 이후 변경될 수 있다.

| 경로 | 역할 |
|---|---|
| `gpt_oss/` | 모델과 추론 관련 패키지 |
| `gpt_oss/torch/model.py` | PyTorch 참조 모델, 정규화 및 MoE |
| `gpt_oss/torch/weights.py` | 체크포인트 가중치 관련 처리 |
| `gpt_oss/tokenizer.py` | 토크나이저 관련 코드 |
| `gpt_oss/generate.py` | 생성 실행 흐름 |
| `gpt_oss/triton/`, `gpt_oss/metal/` | 별도의 참조 추론 구현 |
| `docs/`, `examples/` | 설명 및 활용 예제 |
| `tests/` | 테스트 |
| `pyproject.toml` | 패키지 설정 |

## 모델 기본 설정 (120B)

| ModelConfig | 값 |
|---|---:|
| vocab_size | 201,088 |
| hidden_size | 2,880 |
| num_hidden_layers | 36 |
| num_experts | 128 |
| experts_per_token | 4 |
| intermediate_size | 2,880 |

체크포인트 설정에 따라 값은 달라질 수 있으며 20B에 그대로 적용하면 안 된다.

## 분석의 출발점

문자열 → 토큰 ID → Embedding → TransformerBlock 반복 → RMSNorm → Unembedding → logits → 다음 토큰 선택

이번 기록은 모델 전체의 개괄을 바탕으로 Tokenization, Embedding, RMSNorm, MoE에 집중한다. Attention 및 최적화 백엔드 세부 구현은 후속 과제로 남긴다.

## 참고

- [공식 README](https://github.com/openai/gpt-oss)
- [model.py](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py)
- [모델 카드](https://arxiv.org/abs/2508.10925)
