# 06. Mixture of Experts (MoE)

## 1. Expert와 Router

Expert는 토큰 벡터의 특징을 변환하는 독립적인 MLP이다. Expert별로 별도의 가중치와 편향이 존재한다. Router는 토큰별로 어떤 Expert를 사용할지 결정할 점수를 만든다. 120B에는 MLPBlock마다 128개의 Expert가 존재하고 각 토큰은 4개를 사용한다.

Expert가 사람이 미리 정한 특정 분야를 담당한다고 단정할 수는 없다. 여러 Expert를 보유하되 일부만 활성화하여 전체 모델 용량과 토큰당 연산량을 구분할 수 있다.

## 2. 초기화 / 가중치 shape

120B, 단일 프로세스 기준:

| 파라미터 | shape | 의미 |
|---|---|---|
| gate.weight | (128,2880) | Expert 점수 변환 |
| gate.bias | (128,) | 점수 편향 |
| mlp1_weight | (128,5760,2880) | Expert마다 독립적인 첫 선형 변환 |
| mlp1_bias | (128,5760) | 첫 편향 |
| mlp2_weight | (128,2880,2880) | 두 번째 선형 변환 |
| mlp2_bias | (128,2880) | 두 번째 편향 |

첫 축은 전체 Expert 번호이다. MLP1이 5760차원인 이유는 SwiGLU가 짝수·홀수 성분의 두 벡터로 나누어 결합하기 때문이다. `torch.empty`는 완성된 학습된 값이 아니라 초기화되지 않은 저장 공간을 준비한다. 체크포인트 로딩과 구분한다.

## 3. Router: 어떤 Expert를 사용할 것인가

정규화한 입력 T ∈ R^(n×d), gate weight W ∈ R^(E×d), bias b ∈ R^E:

$$
G=TW^\top+b
$$

G는 (n,128)이며 각 행은 해당 토큰의 Expert별 점수이다.

`torch.topk(g,k=4,dim=-1,sorted=True)`는 마지막 축에서 가장 큰 4개의 점수와 인덱스를 반환한다. 정렬된 점수에 softmax를 적용한다.

$$
w_{i,j}=\frac{\exp(g_{i,s_{i,j}})}{\sum_{l=1}^{k}\exp(g_{i,s_{i,l}})}
$$

여기서 s는 선택된 Expert 번호이다. softmax는 128개 전체가 아닌 **선택된 4개의 값**에 적용하며, Expert의 출력 가중치가 된다. 선택 자체는 무작위 샘플링이 아니다.

축소 예시: [1,3,0,2] 중 top-2 → 번호 [1,3] (0-based), 점수 [3,2] → 가중치 [0.731,0.269].

## 4. Expert의 연산: MLP1과 SwiGLU

### Advanced Indexing

`mlp1_weight[expert_indices,...]`로 전체 Expert 가중치에서 필요한 것만 조회한다.

- 전체 weight: (128,5760,2880)
- Index: (n,4)
- 조회 weight: (n,4,5760,2880)
- 조회 bias: (n,4,5760)

### Einsum

`einsum("beck,bk->bec", ...)`에서 b는 토큰, e는 선택된 Expert 슬롯, c는 출력 성분, k는 입력 성분이다. 출력에 나타나지 않는 k에 대해 합산한다.

$$
U_{b,e,c}=\sum_{k=1}^{d} W^{(1)}_{b,e,c,k}T_{b,k}+B^{(1)}_{b,e,c}
$$

shape은 (n,4,5760)이다.

### GPT-OSS의 SwiGLU 변형

짝수 인덱스를 a, 홀수 인덱스를 b로 분리한 뒤 a는 상한 7, b는 [-7,7]로 제한한다. 공식 구현의 alpha 기본값은 1.702이다.

$$
h=a\,\sigma(1.702a)(b+1), \qquad \sigma(t)=\frac{1}{1+e^{-t}}
$$

두 개의 2880차원 벡터가 성분별로 결합되어 (n,4,2880)으로 바뀐다. 비선형 활성화와 게이팅이 포함되는 변환이다.

## 5. MLP2와 가중합

같은 Expert 번호로 MLP2 가중치를 조회한 뒤 `einsum("beck,bek->bec", ...)`를 수행한다. MLP1과 달리 입력에도 e축이 있으므로 각 Expert는 자신이 계산한 중간 벡터를 독립적으로 변환한다. 결과는 (n,4,2880).

단일 프로세스의 경우 편향을 더한다. 분산 구현에서는 부분 결과를 `all_reduce`로 합한 뒤 편향을 한 번 더한다(편향 중복 합산 방지). 세부 분산 실행 검증은 제외했다.

`einsum("bec,be->bc", ...)`는 Expert 축 e에 대해 가중합을 수행한다.

$$
Y_b=X_b+\sum_{e=1}^{k}w_{b,e}\,f_{s_{b,e}}(T_b)
$$

예: 0.75 × [2,4] + 0.25 × [6,0] = [3,3]. 여기에 원래 입력을 더하는 residual connection이 최종 단계이다.

## 6. 전체 shape 흐름

| 단계 | shape |
|---|---|
| Input, RMSNorm | (n,2880) |
| Router | (n,128) |
| Top-k indices/weights | (n,4) |
| MLP1 | (n,4,5760) |
| SwiGLU | (n,4,2880) |
| MLP2 | (n,4,2880) |
| Weighted sum / Residual | (n,2880) |

정적 분석 기준이며, 실제 성능 측정 결과가 아니다. PyTorch 참조 구현의 advanced indexing은 선택된 expert 텐서를 직접 구성하므로 최적화된 실행 방식의 효율과 동일하다고 가정할 수 없다.

참고: [MLPBlock / swiglu 공식 구현](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py), [PyTorch einsum](https://docs.pytorch.org/docs/stable/generated/torch.einsum.html), [PyTorch topk](https://docs.pytorch.org/docs/stable/generated/torch.topk.html).
