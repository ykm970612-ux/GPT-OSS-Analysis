# 04. RMSNorm (Root Mean Square Normalization)

## 1. 개념

RMSNorm은 각 토큰의 feature 벡터를 그 벡터의 제곱 평균의 제곱근에 기초한 크기로 나눈 뒤, 학습 가능한 성분별 배율을 적용한다. 모델에서 표현의 크기를 조절하며 깊은 모델의 수치 안정성에 도움을 주는 정규화 방법이다. LayerNorm과 달리 평균을 빼는 중심화 단계가 없다.

입력 벡터 x의 차원이 d일 때:

$$
r(x) = \sqrt{\frac{1}{d}\sum_{j=1}^d x_j^2+\epsilon}
$$

$$
y_i = \gamma_i\frac{x_i}{r(x)}
$$

- epsilon: 0으로 나누는 문제를 피하기 위한 작은 상수 (기본 1e-5)
- gamma: 학습 가능한 scale 벡터
- scale을 적용하기 전 RMS는 epsilon을 무시하면 1이다. scale 적용 후 반드시 1은 아니다.

### 계산 예시

x = [3,4], scale = [1,1], epsilon 무시:

- 제곱 평균 = (9+16)/2 = 12.5
- RMS = sqrt(12.5) ≈ 3.536
- 정규화 벡터 ≈ [0.849,1.131]

이는 L2 norm 자체로 나누는 연산과 다르다. L2 norm은 5, RMS는 5/sqrt(2)이다.

## 2. 생성자 분석

| 코드 요소 | 의미 |
|---|---|
| `torch.nn.Module` | PyTorch 모듈의 기반 클래스 |
| `num_features` | 마지막 축의 크기 (120B: 2880) |
| `eps` | 분모 안정화 상수 |
| `torch.ones(num_features,...)` | 1로 채운 초기 scale |
| `torch.nn.Parameter` | 모델의 파라미터로 등록, 기본 requires_grad=True |

초깃값은 학습된 체크포인트 가중치를 불러오기 전의 값과 구분해야 한다.

## 3. forward 분석

| 연산 | 의미 | shape (n개 토큰) |
|---|---|---|
| `x.shape[-1]` 검사 | 가장 마지막 축이 num_features인지 확인 | (n,2880) |
| `x.float()` | FP32 연산으로 변환, 원래 dtype 기록 | (n,2880) |
| `t**2` | 모든 원소 제곱 | (n,2880) |
| `mean(..., dim=-1, keepdim=True)` | 각 토큰별 feature 평균 | (n,1) |
| `rsqrt(mean + eps)` | 역제곱근, 정규화 계수 | (n,1) |
| 정규화 계수 곱셈 | broadcasting으로 토큰마다 동일 계수 적용 | (n,2880) |
| scale 곱셈 후 dtype 복원 | 각 feature별 학습 배율 적용 | (n,2880) |

`dim=-1`은 첫 번째 축인 토큰을 평균 내는 뜻이 아니다. feature축을 대상으로 연산한다. `keepdim=True`가 있어 계수 shape이 (n,1)이므로 (n,2880)과 방송할 수 있다.

## 4. 모델 안에서의 위치

RMSNorm은 AttentionBlock 및 MLPBlock 앞에서 입력을 정규화하고, 모든 TransformerBlock을 통과한 후에도 적용된다. MLPBlock의 마지막 residual은 정규화 전 입력을 사용한다.

## 확인할 점

- 모든 성분이 0인 입력에서 epsilon은 어떤 역할을 하는가?
- 1차원 입력과 2차원 입력에서 dim=-1은 각각 어느 축인가?
- scale이 학습된 파라미터라는 말은 무엇인가?

참고: [GPT-OSS RMSNorm 실제 구현](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py), [RMSNorm 논문](https://arxiv.org/abs/1910.07467), [PyTorch RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html)
