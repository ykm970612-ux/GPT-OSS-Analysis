# 03. Tokenization & Embedding

## 1. Tokenization

모델은 문자열을 그대로 행렬 연산하지 않는다. 토크나이저는 문자열을 토큰의 시퀀스로 표현하고, 어휘 사전에 정의된 정수 ID로 변환한다. 토큰은 반드시 하나의 단어나 글자에 대응하지 않는다. GPT-OSS 대화 입력에는 Harmony 형식의 특수 토큰 등도 포함될 수 있다.

예를 들어 설명을 위한 가상 토큰 분리가 `"I" | " love" | " Python"`이고 가상 ID가 `[40, 3021, 18450]`이라면 입력은 shape `(3,)`인 1차원 정수 텐서이다. 이 ID는 실제 GPT-OSS tokenizer 실행 결과가 아니다.

벡터와 텐서의 관계: 1차원 텐서는 벡터, 2차원 텐서는 행렬로 볼 수 있다. 토큰 ID 벡터의 값은 인덱스이며 그 크기 자체가 의미의 유사도를 나타내지 않는다.

## 2. Embedding

임베딩은 정수 ID를 학습된 실수 벡터로 바꾸는 과정이다. 어휘 크기를 V, 은닉 차원을 d, 토큰 수를 n이라 하자.

$$
E \in \mathbb{R}^{V\times d}, \quad z_i \in \{0,\ldots,V-1\}, \quad X_{i,:}=E_{z_i,:}.
$$

120B 기준 `E.shape=(201088, 2880)`. 토큰 ID 세 개를 조회하면 실수 텐서 `(3,2880)`이 생성된다. 일반적인 입력 shape 변환은 `(n,) → (n,d)`이다.

Embedding은 매 토큰마다 거대한 행렬을 전부 곱해야 하는 연산이 아니다. ID를 인덱스로 사용해 해당 행을 읽어온다. 개념적으로는 원-핫 벡터와 임베딩 행렬의 곱과 같지만, 실제 조회가 더 직접적이다.

## 3. model.py에서 연결되는 부분

- `Transformer.__init__`: `torch.nn.Embedding(config.vocab_size, config.hidden_size)`로 테이블을 정의한다.
- `Transformer.forward`: 임베딩을 가장 먼저 호출하고 이어서 블록들을 반복 실행한다.
- 각 토큰은 처음에는 같은 ID에 대해 같은 임베딩 행을 가져오지만, 이후 문맥을 반영한 내부 표현은 위치와 입력에 따라 달라질 수 있다.

## 4. Unembedding 및 출력에 대한 개괄

마지막 은닉 상태가 `(n,d)`라면 선형 출력 계층은 `(n,V)`의 logits를 생성한다. logits는 확률 자체가 아닌 비정규화 점수이다. 다음 토큰 선택에서는 마지막 위치의 logits를 사용한다. Temperature가 양수일 때 logits를 temperature로 나눈 뒤 softmax로 분포를 만들 수 있고, 0이면 greedy 선택을 사용한다. 세부 생성 알고리즘 분석은 이 문서 범위 외이다.

## 학습 질문

- 토큰 ID의 정수값과 임베딩 벡터의 실수값은 무엇이 다른가?
- 같은 토큰이 두 번 등장하면 Embedding 단계의 벡터는 같은가?
- 세 토큰이 입력되면 출력 shape은 무엇인가?

참고: [model.py](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py), [PyTorch Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html), [Harmony](https://github.com/openai/harmony)
