# 07. Mathematics

이 문서는 기존 코드 분석에서 등장한 수식을 모은 학습 노트이다. 수학 전체를 독립적으로 학습 완료했다는 뜻은 아니다.

## 1. 선형대수

- 벡터: 토큰 하나의 d개 feature.
- 행렬: 여러 토큰을 행으로 나열하거나 선형 변환의 가중치로 사용.
- 고차원 텐서: token × Expert slot × feature 등 여러 축을 가진 배열.

선형 계층(편향 포함, 엄밀히는 affine 변환):

$$
y=Wx+b,\qquad G=XW^\top+b
$$

X는 (n,d), W는 (m,d), G는 (n,m)이다. Router에서는 m=128이고 d=2880이다.

### Inner Product와 Einsum

$$
y_c=\sum_{k=1}^{d} W_{c,k}x_k+b_c
$$

Einsum은 인덱스가 일치하는 원소의 곱과 합산을 나타낼 수 있다. 출력에 없는 반복 인덱스를 합산하는 방식으로 MLP1의 행렬-벡터 곱 및 Expert 가중합을 해석했다.

## 2. RMS, Norm과 broadcasting

$$
\mathrm{RMS}(x)=\sqrt{\frac{1}{d}\sum_i x_i^2}=\frac{\lVert x\rVert_2}{\sqrt{d}}
$$

RMSNorm에서는 epsilon을 추가하여 분모를 안정화한다. (n,1) 계수를 (n,d) 텐서에 곱할 때 같은 행의 모든 feature에 같은 계수가 적용된다.

## 3. 확률적 해석과 Softmax

$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}},\quad \sum_i p_i=1,\quad p_i>0.
$$

MoE는 선택된 Expert의 출력 비율로 이 값을 사용한다. 다음 토큰 생성에서는 후보 logits에 적용할 경우 토큰 선택용 분포로 해석할 수 있다. 같은 softmax 함수라도 문맥상 역할은 다르다.

Temperature T>0:

$$
p_i(T)=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}
$$

T가 작아지면 분포가 더 뾰족해질 수 있으며 큰 T에서는 균등 분포에 가까워진다. T=0은 수식에 그대로 대입하지 않고 greedy decoding으로 별도 처리한다.

## 4. 비선형 함수: Sigmoid와 SwiGLU

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

Sigmoid의 출력 범위는 (0,1)이고 GPT-OSS의 SwiGLU 변형에서는 한 가지 성분을 통과시키는 게이트와 다른 성분의 곱을 사용한다. 단순 선형 계층의 연속만으로는 표현할 수 없는 비선형 변환을 도입한다.

## 5. 후속 학습 계획

- [ ] 미적분: chain rule과 gradient, sigmoid·softmax 미분
- [ ] 확률·통계: 분포, 조건부확률과 cross-entropy
- [ ] 수치해석: 정밀도, FP32/BF16 차이, 안정적인 softmax
- [ ] 작은 텐서를 이용한 RMSNorm·Router·Expert 연산 검증
- [ ] Attention의 선형대수 및 수식 분석 (후속 단계)

## 복습

- L2 norm과 RMS의 차이는?
- Softmax가 선택된 네 Expert에 적용되는 이유는?
- 왜 두 선형 변환 사이에 비선형 함수가 필요한가?
