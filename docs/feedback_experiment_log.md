# Posture Feedback Experiment Log

## 1. Objective

숫자 1~12 수어 학습 과정에서 사용자의 손 모양을
평가하고 구체적인 자세 교정 피드백을 제공한다.

기존 LSTM 분류 모델과 독립적으로 동작하는
Rule-based Feedback Engine을 구현한다.

## 2. Reference Dataset

- AI Hub 수어 영상 Training Dataset
- 숫자 1~12
- Signer: 17명
- Class별 영상: 17개
- 전체 Reference 영상: 204개

## 3. Geometric Features

Joint Angle Features:

- Thumb Angle
- Index Angle
- Middle Angle
- Ring Angle
- Pinky Angle

Finger Distance Features:

- Thumb-Index Distance
- Index-Middle Distance
- Middle-Ring Distance
- Ring-Pinky Distance

총 9개의 Feature를 추출한다.

손가락 사이의 거리는 손 크기를 기준으로 정규화한다.
클래스별 안정성이 확보된 Feature 중 일부를 평가에 사용한다.

## 4. Feedback Engine Versions

### v1

- Reference Profile 기반 양방향 평가
- 각도 및 거리 기준 적용
- 과도한 자세 교정 발생 확인

### v2

- One-sided Rule 적용
- 허용 범위 완화
- 불필요한 거리 평가 제한
- 가장 우선순위가 높은 교정 문구 1개 출력

### v4

- v2의 기본 구조 유지
- 숫자 1의 Index Angle 하한: 174 degrees
- 숫자 10의 Thumb-Index Distance 상한: 0.220
- 기존 Reference Profile 유지

숫자 1과 10의 Threshold는 추가 시연 영상의
Feature 측정 결과를 바탕으로 조정하였다.

## 5. External Evaluation

External Test v3:

- 전체 영상: 48개
- Signer 01: 36개
- Signer 02: 12개

| Version | Within Reference | Correction Needed |
|---|---:|---:|
| v1 | 7/48 | 41/48 |
| v2 | 47/48 | 1/48 |
| v4 | 47/48 | 1/48 |

v4 기준:

- Within Reference: 97.92%
- Correction Needed: 2.08%
- Insufficient Landmarks: 0
- Not Evaluated: 0

이 수치는 자세 교정 Accuracy가 아닌
기준 충족 및 교정 발생 비율이다.

## 6. Diagnostic Video Experiments

Class 1:

- 구부린 검지에 대한 교정 피드백 출력
- 0.23s: 검지 손가락을 더 펴세요.
- 5.30s: 뚜렷한 손 모양 교정 사항이 없습니다.

Class 7 (v2):

- 새끼손가락 굽힘 교정 기능 확인
- 해당 클래스의 규칙은 v4에서 변경하지 않음

Class 10:

- 엄지와 검지 사이 거리 교정 기능 확인
- 1.57s: 엄지와 검지를 더 가까이 붙이세요.
- 5.03s: 뚜렷한 손 모양 교정 사항이 없습니다.

위 실험은 녹화된 영상 기반의 개발 검증이며,
실제 웹서비스 Webcam 통합 실험은 아니다.

## 7. Integrated AI Service

LSTM v9와 Feedback Engine v4를 통합하였다.

External Test v3 재현 검증:

- Recognition matched: 48/48
- Feedback matched: 48/48
- Mismatches: 0
- Recognition Accuracy: 33/48 (68.75%)
- JSON Serialization: PASS
- Invalid Input Handling: PASS
- No Hand Handling: PASS

GPU 통합 모듈 처리 시간:

- Mean: 44.50 ms
- Median: 44.32 ms
- P95: 48.84 ms
- Max: 50.67 ms

## 8. HTTP API Evaluation

CPU 기반 FastAPI 로컬 서버 테스트 결과:

| Endpoint | Mean | Median | P95 | Max |
|---|---:|---:|---:|---:|
| /recognize | 47.31 | 46.97 | 50.41 | 53.08 |
| /feedback | 5.49 | 5.45 | 5.75 | 6.01 |
| /analyze | 50.09 | 47.87 | 50.56 | 109.90 |

Unit: milliseconds

Endpoint별 Warm-up 3회, 측정 30회.
84개 Frame의 Landmark Sequence를 사용하였다.

- Health Check: PASS
- Recognition API: PASS
- Feedback API: PASS
- Integrated Analysis API: PASS
- Posture Mismatch Test: PASS
- No Hand Test: PASS
- Invalid Input Test: PASS

## 9. Limitations and Future Work

- 동일한 External Dataset을 반복적인 개발 평가에 사용함
- 독립적인 자세 오류 Annotation Dataset 부재
- 시연 영상에 기반한 클래스별 Threshold 조정
- 새로운 Signer에 대한 일반화 검증 필요
- MediaPipe Landmark 및 깊이 추정 오차의 영향
- 손의 방향, 신체 상대 위치 및 동작 전체 평가 제한
- 실제 Webcam 및 브라우저 연동 테스트 필요
- Unknown Class 판별 및 Confidence Calibration 필요

현재 버전은 실제 웹서비스 연동 및
발표 시연을 위한 Prototype으로 사용한다.
