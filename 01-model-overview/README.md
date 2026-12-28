# 01. GPT-OSS 개요 및 저장소 구조

## GPT-OSS란?

GPT-OSS는 OpenAI가 2025년 8월 공개한 open-weight LLM이다.

| 모델 | 전체 파라미터 | 토큰당 활성 파라미터 |
|---|---:|---:|
| GPT-OSS-20B | 약 21B | 약 3.6B |
| GPT-OSS-120B | 약 117B | 약 5.1B |


## 저장소 구조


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


## 분석시작

문자열 → 토큰 ID → Embedding → TransformerBlock 반복 → RMSNorm → Unembedding → logits → 다음 토큰 선택


## 참고자료

- [공식 README](https://github.com/openai/gpt-oss)
- [model.py](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py)
- [모델 카드](https://arxiv.org/abs/2508.10925)
