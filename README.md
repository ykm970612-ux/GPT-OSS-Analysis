# GPT-OSS Analysis

OpenAI의 공개 가중치 언어 모델 GPT-OSS를 대상으로, 실제 PyTorch 구현과 수학적 원리를 연결해서 학습하는 오픈소스 분석 기록이다.

## 분석 목표

- LLM이 입력을 토큰으로 변환하고 벡터 연산으로 처리하는 과정 이해
- RMSNorm과 Mixture of Experts(MoE)의 구조, 설계 목적 및 구현 분석
- 선형대수·확률·통계와 실제 텐서 연산의 연결
- 학습 내용을 문서화하고 후속 관리

## 목차

| 단계 | 주제 | 범위 |
|---|---|---|
| 01 | [GPT-OSS 개요 및 저장소 구조](01-model-overview/README.md) | 모델 개요, 파일 구조 |
| 02 | [Tokenization & Embedding](02-tokenization-embedding/README.md) | 토큰 ID, 임베딩 및 출력 개념 |
| 03 | [RMSNorm](03-rmsnorm/README.md) | 수식, 차원, 구현 |
| 04 | [Mixture of Experts](04-moe/README.md) | Router, Top-k, SwiGLU, Expert 가중합 |
| 05 | [Mathematics](05-mathematics/README.md) | 분석에 사용된 수학, 추가 학습 계획 |


## 발표자료 (Presentation Materials)

| 발표 주제 | 자료 |
|---|---|
| GPT-OSS 구조 분석 | [PDF 열기 및 다운로드](https://drive.google.com/file/d/1OqvM7eW8Kw8dczyKDwwjMstn0TXcNsSQ/view?usp=sharing) |
| GPT-OSS RMSNorm & MoE 분석 | [PDF 열기 및 다운로드](https://drive.google.com/file/d/114_nDPdZRgK0VdzXve6GHVkNEtHL55QG/view?usp=sharing) |

발표자료는 Google Drive에서 관리하며, 링크를 통해 열람 및 다운로드할 수 있다.

## 분석 기준과 한계

- 2026년 11~12월 오픈런 활동에서 작성한 구조 및 코드 분석 발표자료를 바탕으로 정리했다.
- 정적 코드 분석 및 수식 검토 기록이며, 실제 모델 실행이나 성능 측정 결과는 포함하지 않는다. 
- 모델의 원본 가중치와 구현 파일을 복제하지 않고 분석 문서와 공식 링크만 제공한다.

## 참고 자료

- [OpenAI GPT-OSS 공식 저장소](https://github.com/openai/gpt-oss)
- [PyTorch 참조 구현 model.py](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py)
- [GPT-OSS 모델 카드](https://arxiv.org/abs/2508.10925)
- [OpenAI Harmony](https://github.com/openai/harmony)

