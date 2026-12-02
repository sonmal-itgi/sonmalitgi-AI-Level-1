# Sonmalitgi AI API

손말잇기 웹서비스 연동을 위한 AI Backend입니다.

## 1. Components

- Recognition: LSTM v9 Medium Mirror
- Posture Feedback: Feedback Engine v4
- Supported Classes: 숫자 1~12
- Backend: FastAPI
- Input: Raw MediaPipe Hand Landmark Sequence

## 2. Installation

저장소 루트에서 실행합니다.
기존 실험 환경은 Python 3.12 기반입니다.

    python -m venv .venv-api
    source .venv-api/bin/activate
    python -m pip install -r api/requirements.txt

Windows 환경에서는 다음 명령어로 가상환경을 활성화합니다.

    .venv-api\Scripts\activate

## 3. Start Server

저장소 루트에서 실행합니다.

    python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

Linux/WSL에서 CPU 실행을 강제하려면:

    CUDA_VISIBLE_DEVICES=-1 python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

모델은 서버 시작 시 한 번만 로드됩니다.

- Base URL: http://127.0.0.1:8000
- Health Check: http://localhost:8000/health
- Swagger UI: http://localhost:8000/docs

루트 경로(/)는 구현하지 않았습니다.

## 4. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | 서버 준비 상태 확인 |
| POST | /recognize | 수어 동작 인식 |
| POST | /feedback | 자세 교정 |
| POST | /analyze | 동작 인식 및 자세 교정 |

POST 요청은 application/json 형식을 사용합니다.

## 5. Landmark Input Format

입력 데이터의 Shape은 (T, 128)입니다.

T는 시간순으로 정렬된 Frame 수이며,
API 요청당 1~300개 Frame을 허용합니다.

| Index | Description |
|---|---|
| 0~62 | Left Hand Landmark: 21 x 3 |
| 63~125 | Right Hand Landmark: 21 x 3 |
| 126 | Left Hand Presence Mask |
| 127 | Right Hand Presence Mask |

각 손의 Landmark는 MediaPipe 순서에 따라
x0, y0, z0, x1, y1, z1, ..., x20, y20, z20
형태로 구성합니다.

MediaPipe의 normalized image landmarks를 사용합니다.
World Landmarks는 사용하지 않습니다.

손이 검출되면 해당 Presence Mask를 1로 설정합니다.
손이 검출되지 않으면 해당 좌표 63개와 Mask를 0으로 설정합니다.

NaN 및 Infinity는 허용하지 않습니다.

입력 영상은 Mirror 방향을 기준으로 합니다.
CSS로 화면만 반전하는 것은 AI 입력의 반전과 다릅니다.

이미 Mirror 처리된 영상은 다시 반전하지 않습니다.

브라우저 MediaPipe의 Handedness 및 좌표 출력이
기존 Python MediaPipe의 학습 데이터 구성과
일치하는지 반드시 확인해야 합니다.

Wrist Centering, Scaling, Resampling,
Normalization 등은 Frontend에서 수행하지 않습니다.

LSTM의 전처리는 Backend 내부에서 수행됩니다.
Feedback Engine에는 Raw Landmark를 전달해야 합니다.

## 6. Request Format

POST /recognize:

    {
        "landmarks": [...]
    }

POST /feedback 및 POST /analyze:

    {
        "target": 1,
        "landmarks": [...]
    }

landmarks에는 실제 (T, 128) 배열을 전달합니다.
target은 1~12 사이의 정수입니다.

## 7. Response Format

### Recognition

주요 응답 필드:

- status
- prediction
- confidence
- probabilities
- raw_frames
- active_frames
- valid_frames
- num_windows

prediction은 1~12 사이의 예측 클래스입니다.
probabilities는 클래스 1~12 순서로 정렬됩니다.

confidence는 최대 평균 Softmax 확률이며,
보정된 정답 확률을 의미하지 않습니다.

status:

- recognized
- insufficient_landmarks

유효한 Right Hand Frame이 8개 미만이면
prediction과 confidence는 null입니다.

### Feedback

주요 응답 필드:

- target
- status
- valid_frames
- checked_features
- feedback
- details

feedback은 문자열 배열입니다.

status:

- correction_needed
- within_reference
- insufficient_landmarks
- not_evaluated

Frontend에서는 feedback[0]을 표시할 수 있습니다.

within_reference는 평가한 Feature에서
뚜렷한 교정 사항이 발견되지 않았다는 의미입니다.
수어 자세 전체가 완벽하다는 의미는 아닙니다.

### Integrated Analysis

/analyze는 다음 구조를 반환합니다.

    {
        "target": 1,
        "recognition": {...},
        "posture": {...}
    }

recognition.matches_target은 예측 클래스와
Target Class의 일치 여부입니다.

추론이 보류되면 null입니다.

## 8. Error Handling

잘못된 입력은 HTTP 422를 반환합니다.

손이 검출되지 않은 정상적인 요청은
HTTP 200과 insufficient_landmarks 상태를 반환합니다.

## 9. CORS

기본 허용 Origin:

- http://localhost:3000
- http://127.0.0.1:3000
- http://localhost:5173
- http://127.0.0.1:5173

다른 Frontend Origin을 사용하는 경우:

    AI_ALLOWED_ORIGINS=http://localhost:8080 python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

여러 Origin은 쉼표로 구분합니다.

## 10. Realtime Integration

자세 교정 권장 초기 설정:

- 최근 약 1초의 Landmark Buffer
- 약 250ms 간격으로 /feedback 요청
- 최소 8개 유효 Right Hand Frame
- Buffer 내 Right Hand 검출 비율 80% 이상
- 현재 Frame에서 Right Hand 검출 여부 확인

위 Buffer 관리 및 검출 비율 조건은
Frontend에서 구현해야 합니다.

동작 인식은 충분한 동작 구간을 확보한 뒤
/recognize 또는 /analyze를 호출합니다.

이전 요청이 완료되기 전에 같은 Endpoint의
요청을 반복하여 누적하지 않도록 합니다.

Target 변경, Webcam 종료, 손 미검출 시에는
기존 Buffer와 오래된 결과를 초기화하도록 권장합니다.

자세 교정의 기준은 예측 클래스가 아닌
현재 학습 중인 Target Class입니다.

## 11. Performance

CPU 기반 로컬 HTTP 테스트:

| Endpoint | Mean | P95 |
|---|---:|---:|
| /recognize | 47.31 ms | 50.41 ms |
| /feedback | 5.49 ms | 5.75 ms |
| /analyze | 50.09 ms | 50.56 ms |

84개 Frame의 저장된 Landmark를 사용한
Endpoint별 30회 순차 요청 결과입니다.

Webcam 추출 및 브라우저 처리 시간은 포함하지 않습니다.

## 12. Limitations

- 숫자 1~12만 지원합니다.
- 현재 숫자 자세 교정은 오른손 중심입니다.
- 새로운 사용자에 대한 인식 성능은 추가 검증이 필요합니다.
- 지원하지 않는 수어에 대한 Unknown Class 판별은 없습니다.
- 자세 교정 기준은 일부 시연 영상에 맞춰 조정되었습니다.
- 실제 브라우저 MediaPipe 연동은 별도 검증이 필요합니다.
- 인증 및 HTTPS가 없는 로컬 개발/시연용 API입니다.
- 외부 네트워크에 그대로 공개하지 않는 것을 권장합니다.
