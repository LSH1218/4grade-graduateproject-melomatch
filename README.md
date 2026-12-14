# 🎵 MeloMatch

> 멀티모달 감정 인식 기반 개인 맞춤형 음악 추천 시스템  
> Personalized Music Recommendation System Using Multimodal Emotion Recognition

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📌 프로젝트 개요

**MeloMatch**는 **컴퓨터 비전**, **자연어 처리**, **음성 분석**을 결합한 멀티모달 감정 인식 기술을 기반으로 사용자의 현재 감정 상태를 분석하고, 그에 맞는 음악을 추천하거나 AI가 직접 작곡하는 개인 맞춤형 음악 추천 시스템입니다.

**2024년 동양미래대학교 자동화공학과 졸업 프로젝트**로 개발되었으며, 얼굴로 나이대·성별을, 음성과 텍스트로 감정을 인식해 그에 맞는 음악을 추천하거나 생성합니다.

### 🎯 핵심 가치

- **멀티모달 인식**: 얼굴로 나이대·성별을, 음성과 텍스트로 감정을 인식
- **실시간 처리**: 웹캠과 마이크를 통한 즉각적인 데이터 수집 및 분석
- **개인화된 음악 경험**: 나이, 성별, 감정 상태에 최적화된 음악 추천
- **AI 작곡**: 감정에 맞춘 실시간 MIDI 음악 생성
- **사용자 피드백 반영**: 만족 여부에 따라 감정별 검색 가중치 조정

---

## 🌟 주요 기능

### 1️⃣ 멀티모달 감정 분석
- **얼굴 분석** (MTCNN + DeepFace): 얼굴 검출 후 나이, 성별 추정
  - 최종 GUI의 감정 결합에는 얼굴 표정을 사용하지 않음 (1학기 표정 감정 모델은 아래 '사용 모델' 참고)
- **음성 분석** (Wav2Vec2): 16kHz 음성 파형을 입력으로 7가지 감정 분류
- **텍스트 분석** (KcELECTRA): 음성을 텍스트로 변환 후 7가지 감정 분류
  - 감정 카테고리: 행복(happy), 슬픔(sad), 화남(angry), 중립(neutral), 놀람(surprise), 두려움(fear), 혐오(disgust)

### 2️⃣ 가중치 기반 감정 통합
```
최종 감정 = softmax((텍스트 logits × 0.9) + (음성 logits × 0.1))
```
- 두 모델의 softmax 전 점수(logits)를 9:1로 더한 뒤 softmax로 확률을 구해 가장 높은 감정을 선택
- 텍스트 모델의 높은 안정성을 기반으로 주 역할 부여
- 음성 모델은 미묘한 감정 신호 보완
- 결합 전후 정확도를 같은 테스트 세트로 비교한 기록은 없음 (향후 과제)

### 3️⃣ YouTube 음악 추천
- YouTube Data API 활용
- 감정 + 나이대별 맞춤 검색어 자동 생성
- Selenium을 통한 자동 재생

### 4️⃣ AI 음악 작곡
- MIDIUtil 기반 실시간 MIDI 작곡
- 감정별 악기, 템포, 스케일 자동 매핑
- 예시:
  - **행복**: 피아노, 바이올린 / 장조(C Major) / 120-140 BPM
  - **슬픔**: 첼로, 플루트 / 단조(A Minor) / 60-80 BPM
  - **화남**: 전자기타, 드럼, 베이스 / 단조(E Minor) / 140-160 BPM

### 5️⃣ 피드백 기반 학습
- 사용자 만족도 입력 → 감정별 가중치 자동 조정
- 긍정 피드백: +0.1 증가
- 부정 피드백: -0.1 감소 (최솟값 0.1)
- JSON 파일에 저장되어 지속적 학습

---

## 🏗️ 시스템 아키텍처

### 핵심 기술 구조

![Core Technology](./assets/core-technology.png)

시스템은 3계층 구조로 설계되었습니다:

1. **자연어 처리** (상단): 사용자의 목소리를 인식해 감정을 분석
2. **음악 추천 과 AI음악 생성** (중단): 인식된 데이터에 맞는 음악 선별 및 생성
3. **컴퓨터 비전을 활용한 얼굴인식** (하단): 사용자의 얼굴을 인식하여 성별, 나이 인식

### 전체 시스템 구조도

![System Architecture](./assets/system-architecture.png)

#### 시스템 구성 요소

시스템은 크게 **4개의 주요 모듈**로 구성됩니다:

**1️⃣ 입력부 (Input Module)**
- 👥 **사용자**: 웹캠과 마이크를 통한 데이터 입력
- 🎤 **음성 수집**: 실시간 음성 녹음
- 📷 **영상 수집**: 실시간 얼굴 인식

**2️⃣ 메인 모듈 (Main Processing Module)**
- 🖥️ **노트북**: 중앙 처리 장치
- 📊 **데이터 처리**:
  - Kaggle: 학습 데이터셋
  - Python: 데이터 전처리
  - TensorFlow: 딥러닝 모델 학습
  - Selenium: 웹 자동화
- 🔄 **이미지 처리와 나이·성별 분석**: 
  - OpenCV, MTCNN, DeepFace
  - 나이, 성별 추출

**3️⃣ API 모듈 (API Module)**
- 🎬 **YouTube API**: 음악 검색 및 추천
- 🗣️ **Google Cloud Speech-to-Text**: 음성 → 텍스트 변환
- ☁️ **데이터 통신**: 클라우드 기반 실시간 처리

**4️⃣ 출력부 (Output Module)**
- 🎵 **음악 재생**: YouTube 음악 또는 AI 작곡 MIDI
- 🔊 **스피커**: 오디오 출력

#### 데이터 흐름 (상세)

```
사용자 입력 (얼굴 + 음성)
    │
    ▼
[입력 데이터 수집]
    │
    ├─► 영상 → OpenCV → 얼굴 인식 → DeepFace → 나이/성별
    │
    └─► 음성 → Google STT → 텍스트 → KcELECTRA → 감정
              └─► Wav2Vec2 → 음성 특징 → 감정
    │
    ▼
[멀티모달 통합]
    │
    ├─► 텍스트 감정 (0.9 가중치)
    └─► 음성 감정 (0.1 가중치)
    │
    ▼
[최종 감정 결정]
    │
    ├─► YouTube API → 음악 검색 → 재생
    │
    └─► AI 작곡 → MIDI 생성 → 재생
    │
    ▼
[사용자에게 출력]
    │
    ▼
[피드백 수집 → 가중치 업데이트]
```

### ASCII 아트 상세 흐름도

```
┌─────────────────┐
│   입력부        │
│ - 웹캠 (얼굴)   │
│ - 마이크 (음성) │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────┐
│      데이터 전처리              │
│ - Google Speech-to-Text API     │
│ - OpenCV 영상 처리              │
│ - 음성 16kHz 리샘플링           │
└────────┬────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────┐
│         감정 분석 모델                   │
│  ┌──────────┐  ┌──────────┐  ┌─────────┐│
│  │ DeepFace │  │Wav2Vec2  │  │KcELECTRA││
│  │(나이성별)│  │(음성감정)│  │(텍스트) ││
│  └─────┬────┘  └─────┬────┘  └────┬────┘│
│        │              │             │     │
│        └──────────────┴─────────────┘     │
│                   │                       │
│         ┌─────────▼─────────┐             │
│         │ Weighted Fusion   │             │
│         │  (0.9:0.1)        │             │
│         └─────────┬─────────┘             │
└───────────────────┼───────────────────────┘
                    │
         ┌──────────▼──────────┐
         │   최종 감정 출력    │
         └──────────┬──────────┘
                    │
      ┌─────────────┴─────────────┐
      │                           │
      ▼                           ▼
┌─────────────┐          ┌─────────────┐
│YouTube 추천 │          │  AI 작곡    │
│ - API 검색  │          │ - MIDI 생성 │
│ - 자동 재생 │          │ - 실시간 연주│
└──────┬──────┘          └──────┬──────┘
       │                        │
       └────────┬───────────────┘
                ▼
        ┌───────────────┐
        │  PyQt5 GUI    │
        │ - 결과 시각화  │
        │ - 사용자 제어  │
        └───────────────┘
```

### 데이터 흐름

1. **입력**: 웹캠 → 얼굴 이미지 / 마이크 → 음성
2. **전처리**: 
   - 음성 → Google STT → 텍스트
   - 이미지 → 224×224 정규화
   - 음성 → 16kHz 리샘플링 후 Wav2Vec2 입력
3. **분석**: 
   - DeepFace: 나이, 성별 (나이는 연령대로 변환)
   - Wav2Vec2: 7가지 감정 확률
   - KcELECTRA: 7가지 감정 확률
4. **통합**: 가중치 기반 최종 감정 계산
5. **출력**: YouTube 추천 또는 AI 작곡 → 재생

---

## 🛠️ 기술 스택

### Core Technologies
| 분야 | 기술 |
|------|------|
| **언어** | Python 3.10 |
| **딥러닝** | PyTorch 2.0+, TensorFlow 2.0+ |
| **컴퓨터 비전** | OpenCV, MTCNN, DeepFace, VGG16·MobileNetV2 (TensorFlow/Keras) |
| **자연어 처리** | Transformers (HuggingFace), KcELECTRA |
| **음성 처리** | Wav2Vec2, Torchaudio, Google Cloud Speech-to-Text |
| **GUI** | PyQt5 |
| **음악** | MIDIUtil, Pygame |
| **웹 자동화** | Selenium, WebDriver Manager |

### 사용 모델

<details>
<summary>📦 모델 상세 정보 (클릭)</summary>

#### 1. 나이 예측 모델
- **모델**: VGG16 (전이 학습)
- **데이터셋**: UTKFace
- **분류**: 6개 연령대 (0-9세, 10-19세, 20-29세, 30-39세, 40-59세, 60세 이상)
- **테스트 정확도**: 76.2% (학습:검증:테스트 = 6:2:2)
- **손실 함수**: CrossEntropyLoss
- **최적화**: Adam

#### 2. 성별 예측 모델
- **모델**: VGG16 (전이 학습)
- **데이터셋**: UTKFace
- **분류**: 2개 클래스 (남성, 여성)
- **테스트 정확도**: 87.3% (학습:검증:테스트 = 6:2:2)
- **손실 함수**: Binary CrossEntropy
- **특징**: Dropout 레이어로 과적합 방지

#### 3. 텍스트 감정 분석 모델
- **모델**: KcELECTRA (한국어 특화)
- **데이터셋**: AIHub 감정 데이터셋 (단발성 + 연속적 문장 통합)
- **분류**: 7개 감정
- **테스트 정확도**: 약 56% (학습:테스트 = 8:2, 별도 검증 세트 없이 테스트 손실로 조기 종료)
- **불균형 처리**: 처음에는 오버샘플링을 적용했으나 실제 문장에서 결과가 불안정해, 최종 모델은 중립 데이터 언더샘플링과 클래스별 손실 가중치(중립 0.5, 나머지 1.5) 사용

#### 4. 음성 감정 분석 모델
- **모델**: Wav2Vec2 (24 Transformer 레이어)
- **데이터셋**: AIHub 대화 음성 데이터셋
- **입력**: 16kHz 음성 파형 (Wav2Vec2 processor)
- **분류**: 7개 감정
- **테스트 정확도**: 약 55~56% (학습:테스트 = 8:2, 감정별 최대 1,000개 샘플링 + balanced 손실 가중치)
- **조기 종료**: 테스트 손실 기준

#### 5. 얼굴 표정 감정 모델 (1학기)
- **모델**: MobileNetV2 (전이 학습, 라즈베리파이 실시간 처리를 고려한 경량 모델)
- **데이터셋**: Kaggle 얼굴 표정 데이터셋
- **분류**: 3개 감정 (행복, 슬픔, 화남)
- **검증 정확도**: 약 70% (학습 그래프 기준, 학습 코드는 보존되지 않음)

#### 6. 최종 GUI의 얼굴 분석
- **MTCNN**: 얼굴 검출
- **DeepFace**: 나이, 성별 추정 (최종 감정 결합에는 텍스트·음성만 사용)

</details>

### API & 서비스
- **YouTube Data API v3**: 음악 검색 및 추천
- **Google Cloud Speech-to-Text**: 음성 → 텍스트 변환

---

## 📊 성능 평가

### 모델별 정확도

| 모델 | 작업 | 정확도 | 특징 |
|------|------|--------|------|
| VGG16 (나이) | 6개 연령대 분류 | **76.2%** | 테스트 세트 |
| VGG16 (성별) | 2개 클래스 분류 | **87.3%** | 테스트 세트 |
| KcELECTRA | 7가지 감정 (텍스트) | **약 56%** | 테스트 세트 (검증 세트 미분리) |
| Wav2Vec2 | 7가지 감정 (음성) | **약 55~56%** | 테스트 세트 (검증 세트 미분리) |
| MobileNetV2 (1학기) | 3가지 표정 감정 | 약 70% | 검증 세트, 그래프 기준 |
| 멀티모달 통합 | 최종 감정 분류 | 미측정 | 텍스트·음성 logits 9:1 결합 |

> 2024 최종보고서에는 '단일 모델 대비 12% 향상'과 '사용자 만족도 85%'가 기재되어 있으나, 측정 조건과 기록이 남아 있지 않아 이 문서에서는 제외했습니다. 텍스트·음성 정확도는 최종 학습 노트북(`src/training`)의 출력 기준으로 다시 정리했습니다.


---

## 🚀 설치 및 실행

### 1. 환경 요구사항

- **Python**: 3.10 이상
- **GPU**: 권장 (CUDA 지원)
- **OS**: Windows 10/11, macOS, Linux (Ubuntu 20.04+)
- **웹캠 & 마이크**: 필수

### 2. 저장소 클론

```bash
git clone https://github.com/LSH1218/4grade-graduateproject-melomatch.git
cd 4grade-graduateproject-melomatch
```

### 3. 의존성 설치

```bash
pip install torch torchaudio tensorflow transformers opencv-python deepface mtcnn imutils google-cloud-speech google-api-python-client PyQt5 midiutil pygame selenium webdriver-manager numpy pandas matplotlib
```
> `requirements.txt`는 아직 정리하지 않았습니다.

<details>
<summary>📦 주요 패키지 목록 보기</summary>

```
# 딥러닝 프레임워크
torch>=2.0.0
torchaudio>=2.0.0
tensorflow>=2.0.0
transformers>=4.30.0

# 컴퓨터 비전
opencv-python>=4.8.0
deepface>=0.0.79
mtcnn>=0.1.1
imutils>=0.5.4

# 음성 처리
google-cloud-speech>=2.21.0

# GUI
PyQt5>=5.15.9

# 음악 생성
midiutil>=1.2.1
pygame>=2.5.0

# 웹 자동화
selenium>=4.11.0
webdriver-manager>=3.9.0

# 기타
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
```

</details>

### 4. Google Cloud API 설정

#### Google Speech-to-Text API 활성화

1. [Google Cloud Console](https://console.cloud.google.com/) 접속
2. 새 프로젝트 생성
3. **Speech-to-Text API** 활성화
4. 서비스 계정 생성 및 JSON 키 다운로드
5. 환경 변수 설정:

```bash
# Windows (PowerShell)
$env:GOOGLE_APPLICATION_CREDENTIALS="C:\path\to\your\key.json"

# macOS / Linux
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/your/key.json"
```

### 5. 실행

```bash
python src/final_gui.py
```

---

## 💻 사용 방법

### GUI 인터페이스

![MeloMatch GUI](./assets/gui-screenshot.png)
*PyQt5 기반 데스크톱 애플리케이션 - 실시간 감정 분석 및 음악 추천*

#### GUI 구성 요소

```
┌─────────────────────────────────────────────────────────┐
│  MeloMatch - 개인 맞춤형 음악 추천 시스템              │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌──────────────┐    ┌────────────────────────────┐    │
│  │  웹캠 화면   │    │   분석 결과                │    │
│  │              │    │  • 나이: 20대              │    │
│  │  [실시간     │    │  • 성별: 여성              │    │
│  │   얼굴 인식] │    │  • 결합 비율: 9:1          │    │
│  │              │    │  • 음성 감정: 행복         │    │
│  │              │    │  • 텍스트 감정: 기쁨       │    │
│  └──────────────┘    │  • 최종 감정: 행복 (87%)   │    │
│                      └────────────────────────────┘    │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  음성 입력 상태                                 │   │
│  │  🔴 녹음 중... "오늘 날씨가 정말 좋아요!"       │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  추천 음악 / AI 작곡                            │   │
│  │  [YouTube 추천]  [AI 작곡]                      │   │
│  │                                                  │   │
│  │  🎵 추천곡: "Happy - Pharrell Williams"          │   │
│  │  ▶️ 재생 중...                                    │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  피드백                                         │   │
│  │  이 음악이 마음에 드시나요?                     │   │
│  │  [✅ 좋아요]  [❌ 싫어요]                        │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  [분석 시작]  [중지]  [초기화]  [설정]              │
└─────────────────────────────────────────────────────────┘
```

### 1단계: 프로그램 실행
```bash
python src/final_gui.py
```

### 2단계: 데이터 입력
- 웹캠이 자동으로 활성화됩니다
- 마이크를 통해 음성을 입력합니다
- 화면에 얼굴이 인식되면 자동으로 분석이 시작됩니다

### 3단계: 감정 분석 확인
GUI 화면에서 실시간으로 다음 정보를 확인할 수 있습니다:
- 📸 **얼굴 인식 결과**: 나이, 성별
- 🗣️ **음성 감정**
- 📝 **텍스트 감정**
- 🎯 **최종 감정** (멀티모달 통합 결과)

### 4단계: 음악 선택
두 가지 옵션 중 선택:
1. **YouTube 음악 추천**: 감정에 맞는 기존 음악 검색 및 재생
2. **AI 작곡**: 감정에 맞춘 새로운 MIDI 음악 생성 및 재생

### 5단계: 피드백 제공
- 음악 재생 후 만족도를 입력합니다
- ✅ 만족: 해당 감정의 가중치 증가
- ❌ 불만족: 해당 감정의 가중치 감소
- 피드백은 자동으로 저장되어 다음 추천에 반영됩니다

### 주요 기능

| 버튼 | 기능 |
|------|------|
| **분석 시작** | 웹캠과 마이크 활성화, 실시간 감정 분석 시작 |
| **중지** | 분석 일시 정지 |
| **초기화** | 모든 데이터 초기화 및 재시작 |
| **설정** | API 키, 가중치, 모델 경로 등 설정 변경 |
| **YouTube 추천** | 감정 기반 음악 검색 및 자동 재생 |
| **AI 작곡** | 감정에 맞는 MIDI 음악 생성 및 재생 |

---

## 📁 프로젝트 구조

```
4grade-graduateproject-melomatch/
│
├── src/
│   ├── final_gui.py                      # 메인 GUI 프로그램 (추론·결합·추천)
│   └── training/                         # 학습 노트북
│       ├── train_age.ipynb               # 나이대 분류 (VGG16, UTKFace)
│       ├── train_gender.ipynb            # 성별 분류 (VGG16, UTKFace)
│       ├── train_text_kcelectra.ipynb    # 텍스트 감정 (KcELECTRA)
│       ├── train_audio_ser.ipynb         # 음성 감정 (Wav2Vec2)
│       └── train_multimodal.ipynb        # 텍스트·음성 결합 추론
│
├── report/                               # 2024 최종보고서, 발표자료
├── assets/, images/                      # 학습 그래프, 구조도
├── README.md
└── LICENSE
```
> 학습된 모델 가중치 파일과 데이터셋은 용량 문제로 저장소에 포함하지 않았습니다.

---

## 🎓 학습 과정

### 데이터셋

| 모델 | 데이터셋 | 출처 | 크기 |
|------|----------|------|------|
| 나이/성별 | UTKFace | Kaggle | 23,708장 |
| 텍스트 감정 | AIHub 감정 데이터셋 | AIHub | 단발성 + 연속적 문장 통합 |
| 음성 감정 | AIHub 대화 음성 | AIHub | 한국어 대화 음성 |

### 학습 환경

- **플랫폼**: Google Colab (GPU: Tesla T4/V100)
- **개발 도구**: PyCharm 2023, Jupyter Notebook
- **버전 관리**: Git/GitHub

### 학습 결과 그래프

#### 📊 성별 예측 모델

![Gender Training Results](./assets/gender-training.png)

<details>
<summary>상세 분석 보기 (클릭)</summary>

**왼쪽 그래프 - 예측 확률 분포**:
- X축: 0은 남자, 1은 여성
- Y축: 각 확률 구간의 예측 값들의 빈도
- **결과**: 0(남성)과 1(여성)으로 예측 확률이 양극단에 몰려 있어 모델이 높은 신뢰도로 성별 구분

**중간 그래프 - 훈련 vs. 검증 손실**:
- 훈련 손실과 검증 손실이 함께 감소
- 과적합 없이 안정적 학습

**오른쪽 그래프 - 훈련 vs. 검증 정확도**:
- **최종 검증 정확도**: 약 87%
- **최종 훈련 정확도**: 약 89%
- **테스트 정확도**: 87.3%
- 안정적인 성능 유지

**주요 특징**:
- Binary CrossEntropy Loss 사용
- Dropout 레이어로 과적합 방지
- 시그모이드 활성화 함수로 확률값 계산

</details>

#### 📊 나이 예측 모델

![Age Training Results](./assets/age-training.png)

<details>
<summary>상세 분석 보기 (클릭)</summary>

**왼쪽 그래프 - 훈련 vs. 검증 손실**:
- 훈련 손실과 검증 손실 모두 지속적으로 감소
- 과적합 징후 없음

**오른쪽 그래프 - 훈련 vs. 검증 정확도**:
- **최종 테스트 정확도**: 76.2%
- 꾸준한 정확도 향상

**주요 특징**:
- UTKFace 얼굴 이미지로 나이대 분류 (최종 GUI에서는 DeepFace로 대체)
- 6개 연령대 카테고리로 분류 (0-9세, 10-19세, 20-29세, 30-39세, 40-59세, 60세 이상)
- VGG16 전이 학습 적용
- 15 에포크 동안 안정적 학습

</details>

#### 📊 텍스트 감정 분석 모델

![Text Emotion Training Results](./assets/text-emotion-training.png)

<details>
<summary>상세 분석 보기 (클릭)</summary>

**모델 정보**:
- KcELECTRA 기반 7가지 감정 분류 (기쁨, 슬픔, 화남, 중립, 놀람, 두려움, 혐오)
- AIHub 단발성 및 연속적 대화 데이터 병합 사용

**학습 과정**:
- 처음에는 오버샘플링을 적용했으나, 최종 모델은 중립 언더샘플링과 클래스별 손실 가중치로 변경
- 초기 종료를 사용하여 과적합 방지
- 훈련 손실과 검증 손실이 안정적으로 감소

**성능**:
- **테스트 정확도**: 약 56% (최저 테스트 손실 에포크 기준)
- 훈련 정확도와 검증 정확도가 꾸준히 증가
- 한국어 텍스트 감정 분석에 특화

</details>

#### 📊 음성 감정 분석 모델

![Audio Emotion Training Results](./assets/audio-emotion-training.png)

<details>
<summary>상세 분석 보기 (클릭)</summary>

**모델 정보**:
- Wav2Vec2 기반 음성 데이터 감정 인식
- 16kHz 음성 파형을 Wav2Vec2에 입력해 감정 분류

**구현 세부사항**:
- 음성 데이터를 Wav2Vec2로 처리하여 감정 분석
- 7가지 감정 분류

**학습 결과**:
- 초기 종료를 사용하여 과적합 방지
- 훈련 손실과 검증 손실이 안정적으로 감소
- **테스트 정확도**: 약 55~56%
- 훈련 정확도와 검증 정확도가 꾸준히 증가

**특징**:
- 결합에서는 보조 입력(가중치 0.1)으로 사용
- 실제 기여도는 따로 측정하지 못함

</details>

#### 📊 멀티모달 감정 통합

![Multimodal Fusion](./assets/multimodal-fusion.png)

<details>
<summary>상세 분석 보기 (클릭)</summary>

**가중치 기반 병합 (Weighted Fusion)**:
- 각 데이터 유형에 가중치를 부여하여 감정 병합
- **현재 설정**: 텍스트 0.9, 음성 0.1

**설정 이유**:
- 텍스트 모델의 높은 안정성을 반영하여 비중을 높게 설정
- 음성 데이터는 보조적인 역할을 하며, 언어로 표현되지 않는 미묘한 감정 신호를 보완
- 보다 풍부한 감정 해석 제공

**병합 공식**:
```
최종 감정 확률 = softmax(0.9 × 텍스트 logits + 0.1 × 음성 logits)
```
- 확률이 아니라 softmax 전 점수(logits)를 섞으므로, 두 모델의 점수 크기에 따라 실제 영향력은 정확히 9:1이 아닐 수 있음

**검증 상태**:
- 결합 전후 정확도를 같은 테스트 세트로 비교한 기록은 없음
- 음성 모델이 최종 판단에 실제로 얼마나 기여하는지 확인하는 것은 향후 과제

</details>

---

## 💡 핵심 알고리즘

### 1. 멀티모달 감정 통합

```python
def multimodal_emotion_fusion(text_emotion, audio_emotion, weights=(0.9, 0.1)):
    """
    텍스트와 음성 감정을 가중치 기반으로 통합
    
    Args:
        text_emotion: 텍스트 모델 출력 logits (softmax 전 점수, 7차원)
        audio_emotion: 음성 모델 출력 logits (softmax 전 점수, 7차원)
        weights: (텍스트 가중치, 음성 가중치) = (0.9, 0.1)
    
    Returns:
        final_emotion: 최종 감정 확률 분포 (7차원)
    """
    combined = (text_emotion * weights[0]) + (audio_emotion * weights[1])
    final_emotion = torch.softmax(combined, dim=1)
    return final_emotion
```

**가중치 설정 이유:**
- **텍스트 0.9**: 높은 안정성과 정확도로 주요 역할
- **음성 0.1**: 미묘한 감정 신호 보완

### 2. 감정별 악기 매핑 (AI 작곡)

```python
EMOTION_INSTRUMENTS = {
    'happy': {
        'instruments': ['피아노', '바이올린'],
        'scale': 'C Major',
        'tempo_range': (120, 140),
        'midi_programs': [0, 40]  # Acoustic Grand Piano, Violin
    },
    'sad': {
        'instruments': ['첼로', '플루트'],
        'scale': 'A Minor',
        'tempo_range': (60, 80),
        'midi_programs': [42, 73]  # Cello, Flute
    },
    'angry': {
        'instruments': ['전자기타', '드럼', '베이스'],
        'scale': 'E Minor',
        'tempo_range': (140, 160),
        'midi_programs': [29, 128, 33]  # Electric Guitar, Drums, Bass
    },
    # ... 기타 감정
}
```

### 3. 피드백 기반 가중치 업데이트

```python
def update_weights(emotion, feedback, alpha=0.1):
    """
    사용자 피드백을 기반으로 감정별 가중치 업데이트
    
    Args:
        emotion: 추천된 음악의 감정 ('happy', 'sad', etc.)
        feedback: 사용자 피드백 ('yes' or 'no')
        alpha: 학습률 (기본값 0.1)
    
    Returns:
        updated_weights: 업데이트된 가중치 딕셔너리
    """
    if feedback == 'yes':
        weights[emotion] += alpha
    else:
        weights[emotion] -= alpha
    
    # 최솟값 0.1 유지 (final_gui.py 기준)
    weights[emotion] = max(0.1, round(weights[emotion], 2))
    
    # JSON 파일에 저장
    save_weights_to_json(weights)
    
    return weights
```

---

## 🔬 실험 결과

### 테스트 환경

- **장소**: 학교 (다양한 조도 및 소음 환경)
- **조건**: 
  - 밝은 실내
  - 약간 어두운 환경
  - 주변 소음 존재 (일반 대화 소음 및 환경 잡음)

### 주요 발견 사항

#### ✅ 성공적인 부분
1. **시연 환경 동작**: 밝은 실내, 약간 어두운 환경, 대화 소음이 있는 교내 시연에서 인식 → 결합 → 추천·재생 흐름이 동작함을 확인
2. 조도·소음 조건별 정확도와 추론 시간은 정량 측정하지 않음

#### ⚠️ 개선 필요 부분
1. **부정적 감정 표현**: 화남, 혐오 감정의 음악 생성 완성도 낮음
2. **멜로디 단조로움**: AI 작곡에서 복잡한 멜로디 생성 한계
3. **YouTube 추천 편향**: 인기 음악 위주로 추천되는 경향
4. **확장성 제한**: 로컬 환경에서만 실행 가능 (다중 사용자 동시 사용 불가)

---

## 🔧 졸업 후 점검 (2026)

- **음성 분류층 로드 오류 수정**: 추론 코드에서 학습한 음성 분류층(1024→7) 가중치가 로드되지 않고 있던 문제를 발견했습니다. 가중치 이름 충돌로 생긴 로드 오류를 피하려고 분류층을 지운 것이 원인이었고, 백본과 분류층을 나눠 불러오고 누락된 키를 `assert`로 확인하도록 수정했습니다 (`src/final_gui.py`).
- **문서 정리**: 정확도는 학습 노트북 출력 기준으로 다시 확인했고, 측정 기록이 남아 있지 않은 수치는 문서에서 제외했습니다.

---

## ⚠️ 한계점 및 개선 방향

### 현재 한계점

<details>
<summary>📌 상세 내용 보기 (클릭)</summary>

#### 1. 확장성의 제한
- **문제**: 로컬 환경에서만 실행, 다중 사용자 동시 사용 불가
- **원인**: 단일 사용자 기준 최적화
- **영향**: 실제 서비스 확장 어려움

#### 2. 접근성의 제한
- **문제**: 다른 디바이스(모바일, 태블릿)에서 사용 불가
- **원인**: 데스크톱 PyQt5 기반 GUI
- **영향**: 사용자 접근성 낮음

#### 3. AI 작곡의 표현력 한계
- **문제**: 
  - 단조로운 멜로디
  - 부정적 감정 표현 어려움
  - 창의성 부족
- **원인**: 기본 코드 진행만 제공
- **영향**: 사용자 만족도 저하

#### 4. YouTube 추천의 편향성
- **문제**: 인기 음악/최신 음악 위주 추천
- **원인**: YouTube API의 검색 알고리즘 특성
- **영향**: 다양한 장르 추천 부족

</details>

### 향후 개선 방향

<details>
<summary>🚀 개선 계획 상세 보기 (클릭)</summary>

#### 1. 클라우드 기반 서비스 구현
- **목표**: 웹/모바일 어디서나 접근 가능한 서비스
- **방법**:
  - Flask/FastAPI 백엔드 구축
  - React/Vue.js 프론트엔드 개발
  - AWS/GCP 클라우드 배포
- **기대 효과**: 다중 사용자 동시 사용, 접근성 향상

#### 2. AI 작곡 알고리즘 고도화
- **목표**: 더 창의적이고 복잡한 음악 생성
- **방법**:
  - **GAN (Generative Adversarial Network)** 도입
  - **MuseNet** 또는 **MusicVAE** 활용
  - 강화학습 기반 멜로디 생성
- **기대 효과**: 부정적 감정 표현력 향상, 만족도 증가

#### 3. 하이브리드 추천 알고리즘 개발
- **목표**: YouTube 추천의 편향성 해소
- **방법**:
  - 협업 필터링 (Collaborative Filtering) 적용
  - 콘텐츠 기반 필터링 (Content-Based Filtering) 결합
  - 사용자 검색 기록, 선호 장르 반영
- **기대 효과**: 더 다양하고 개인화된 음악 추천

#### 4. 다중 모달 확장
- **목표**: 더 정밀한 감정 분석
- **방법**:
  - 심박수, 체온 등 생체 신호 통합
  - 표정 미세 변화 추적 (마이크로 익스프레션)
  - 제스처 인식 추가
- **기대 효과**: 감정 분석 정확도 추가 향상

#### 5. 다양한 응용 분야 확장
- **정신 건강 관리**: 감정 데이터 기반 심리 상담 추천
- **버추얼 휴먼 생성**: 감정 표현하는 가상 인간 개발
- **사용자 프로파일링**: 개인화 광고/서비스 제공
- **HCI (Human-Computer Interaction)**: 감정 기반 인터페이스 개발

</details>

---

## 📚 참고 문헌

1. 한국콘텐츠진흥원, "음악 이용자 실태조사", 2023
2. 김주희, "음성과 텍스트를 이용한 멀티모달 감정 인식", 상명대학교 대학원, 석사학위논문, 2021
3. 이동훈 외, "얼굴 영상과 다차원 감정 기반의 텍스트를 이용한 멀티모달 감정 인식", 한국지능정보시스템학회, 2022
4. 박성진, "인공지능 기반 작곡 프로그램의 비교분석과 앞으로의 방향", 한국음악학회, 2023
5. 최영민, "감정 분석 기반의 음악 추천 알고리즘 연구", 한국정보과학회, 2023

---

## 📄 라이선스

### 프로젝트 라이선스
이 프로젝트는 **MIT 라이선스** 하에 배포됩니다. 자세한 내용은 [LICENSE](LICENSE) 파일을 참조하세요.

### 제3자 라이선스

<details>
<summary>📜 사용된 오픈소스 라이브러리 라이선스 보기</summary>

| 라이브러리 | 라이선스 | 사용 목적 |
|-----------|----------|-----------|
| DeepFace | MIT | 얼굴 인식, 나이·성별 추정, 감정 분석 |
| MTCNN | MIT | 실시간 얼굴 검출 |
| Transformers (HuggingFace) | Apache 2.0 | KcELECTRA, Wav2Vec2 모델 로딩 및 학습 |
| PyTorch / Torchaudio | BSD-style | 모델 학습 및 추론 |
| Google Cloud Speech | Apache 2.0 | 음성 → 텍스트 변환 |
| OpenCV | Apache 2.0 | 실시간 영상 처리 및 카메라 제어 |
| PyQt5 | GPL/LGPL | 데스크톱 GUI 제작 |
| Selenium / WebDriver Manager | Apache 2.0 | YouTube 자동 검색 및 재생 제어 |
| imutils | MIT | 영상 전처리 유틸리티 |
| MIDIUtil / Pygame | MIT | 감정 기반 실시간 MIDI 작곡 및 재생 |

</details>

---

## 👥 개발팀

### 연구자
- **이석현** (Lee Seokhyun) - 동양미래대학교 자동화공학과
  - 역할: 입력부 전체, 멀티모달 감정 분석, GUI 개발
  - Email: sukhyun1218@gmail.com
  - GitHub: [@LSH1218](https://github.com/LSH1218)

- **김해현** (Kim Haehyun) - 동양미래대학교 자동화공학과
  - 역할: AI 음악 작곡, YouTube 추천 시스템

### 지도교수
- **황일규** 교수님 - 동양미래대학교 자동화공학과

---

## 🙏 감사의 말

본 프로젝트는 **2024년 동양미래대학교 자동화공학과 졸업 프로젝트**로 진행되었습니다.

- 지도해주신 **황일규 교수님**께 깊은 감사를 드립니다.
- **AIHub**에서 제공한 한국어 데이터셋에 감사드립니다.
- **HuggingFace**, **DeepFace** 등 오픈소스 커뮤니티에 감사드립니다.

---

## 📞 문의

프로젝트에 대한 문의사항이나 제안이 있으시면 아래로 연락주세요:

- **Email**: sukhyun1218@gmail.com
- **GitHub Issues**: [이슈 등록하기](https://github.com/LSH1218/4grade-graduateproject-melomatch/issues)

---

**⚡ 주의사항**:
- 본 시스템은 **학습 및 연구 목적**으로 개발되었습니다.
- Google Cloud API 사용 시 **비용이 발생**할 수 있습니다.
- 웹캠과 마이크 접근 권한이 필요합니다.
- 개인정보 보호를 위해 수집된 영상/음성 데이터는 **로컬에만 저장**되며 외부로 전송되지 않습니다.

---

<div align="center">

**Made with ❤️ by 이석현 & 김해현**

**© 2024 Dongyang Mirae University - Department of Automation Engineering**

</div>
