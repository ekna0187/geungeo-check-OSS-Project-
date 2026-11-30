# IMDB 영화 리뷰 감성 분석 (Keras)

Colab과 Keras를 활용해 영화 리뷰의 **긍정/부정**을 분류하는 모델을 학습하고, 직접 입력한 문장으로 추론하는 실습입니다.

## 개요

- **과제**: 이진 감성 분류 (긍정 = 1, 부정 = 0)
- **데이터셋**: IMDB 영화 리뷰 50,000개 (학습 25,000 / 테스트 25,000)
- **환경**: Google Colab, TensorFlow / Keras
- **개발 방식**: LLM을 활용한 바이브 코딩

## 모델 구조

| 층 | 설명 |
|---|---|
| Embedding (10000, 32) | 단어 인덱스를 32차원 벡터로 변환 |
| GlobalAveragePooling1D | 문장 내 단어 벡터를 평균 |
| Dense (16, ReLU) | 은닉층 |
| Dropout (0.3) | 과적합 방지 |
| Dense (1, Sigmoid) | 긍정 확률 출력 |

- 어휘 크기: 상위 10,000 단어
- 리뷰 길이: 200 단어로 패딩/자르기
- 손실 함수: binary crossentropy / 옵티마이저: Adam
- EarlyStopping(patience=2)으로 검증 성능이 떨어지기 전에 학습 종료

## 결과

- 테스트 정확도: **약 87~88%**

## 사용 방법

1. `imdb_sentiment.ipynb`를 Colab에서 엽니다.
2. 셀을 위에서부터 순서대로 실행합니다.
3. 마지막 셀의 입력창에 **영어**로 영화 리뷰를 입력하고 **감성 분석** 버튼을 누르면 결과가 표시됩니다.

```
입력: This movie was absolutely amazing, the acting was brilliant!
결과: 긍정 😊
긍정 확률: 9x.x%
```

> 입력창(ipywidgets)은 Colab에서 실행할 때만 표시되며, GitHub 미리보기에서는 보이지 않습니다.
> 영어 데이터로 학습했기 때문에 한국어 입력은 올바르게 분류되지 않습니다.

## 데이터셋 출처

- IMDB Large Movie Review Dataset (Maas et al., ACL 2011), `keras.datasets.imdb`로 불러옴
- A. L. Maas et al., "Learning Word Vectors for Sentiment Analysis," *Proceedings of ACL 2011*.
