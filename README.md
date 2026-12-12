<div align="center">

# Doorway Detection & Clearance Estimation

### RGB-D Perception for Indoor UAV Exploration

**건물 탐사를 위한 문틀·개구부 인식 및 통과 여유 폭 추정 시스템**

![Python](https://img.shields.io/badge/Python-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8)
![RealSense](https://img.shields.io/badge/RGB--D-RealSense%20D435i-0071C5)
![Release](https://img.shields.io/badge/Release-v12-2E8B57)

**2026 · Artificial Intelligence Systems · Undergraduate Individual Project**

[🇰🇷 한국어](#한국어)　|　[🇺🇸 English](#english)　|　[📦 Download v12](https://github.com/KWONhyeokjin02/doorway-detection/releases/tag/v12)

</div>

---

<div align="center">

## Demo Video / 실제 시연 영상

<video src="https://github.com/user-attachments/assets/68ac01a4-200b-4679-8547-6333c243572f" width="720" controls></video>

</div>

---

## 한국어

### 초록

본 프로젝트는 건물 내부를 탐사하는 무인항공기의 원격 조종 과정에서 문이나 열린 공간을 영상만으로 판단하기 어렵다는 문제에서 출발하였다. Intel RealSense D435i의 RGB-D 데이터를 활용하여 문틀(`doorway`)과 개구부(`opening`)를 인식하고, 깊이 정보를 이용해 개구부의 실제 폭과 거리를 추정하는 시스템을 개발하였다.

직접 촬영하고 라벨링한 영상으로 Faster R-CNN MobileNetV3-Large 320 FPN 모델을 반복적으로 학습하였으며, 최종 V12 모델과 깊이 기반 측정·시각화 프로그램을 통합하였다. 실시간 영상의 탐지 결과, 통과 여유 폭에 대한 안내 및 MP4 기록 기능을 구현하였다.

### 1. 프로젝트 개요

| 항목 | 내용 |
| :--- | :--- |
| 개발 목적 | 실내 탐사 중 조종자의 문 통과 판단을 보조하는 비전 인식 시스템 |
| 핵심 기능 | 문틀·개구부 탐지, 폭·거리 추정, 통과 여유 판단 시각화 |
| 객체 탐지 모델 | Faster R-CNN MobileNetV3-Large 320 FPN |
| 센서 | Intel RealSense D435i RGB-D |
| 연산 장치 | NVIDIA Jetson Orin Nano Super 8GB (프로젝트 구성 기준) |
| 개발 도구 | Python, PyTorch, torchvision, OpenCV, LabelMe, pyrealsense2 |
| 최종 버전 | V12 |
| 프로젝트 유형 | 인공지능 시스템 기말 개인 프로젝트 (권혁진) |

> 비행 제어 자체를 구현하는 프로젝트가 아니라, **객체 인식과 깊이 기반 공간 측정을 결합하여 조종자에게 유용한 인지 정보를 제공하는 것**을 목표로 한다.

### 2. 데이터셋 및 객체 인식 모델

#### 2.1 데이터 수집과 라벨링

RGB 영상을 직접 촬영하여 문이 닫힌 상태부터 일부 또는 완전히 열린 상태까지 다양한 개방 조건을 데이터에 포함하였다. LabelMe를 이용하여 문틀과 개구부를 각각 바운딩 박스로 라벨링하였다.

| 클래스 | 의미 |
| :--- | :--- |
| `doorway` | 문틀 및 문 영역 |
| `opening` | 문틀 안의 열린 공간 |

```mermaid
flowchart TD
    A["RGB 촬영"] --> B["LabelMe<br/>라벨링"]
    B --> C["PyTorch<br/>학습"]
    C --> D["가중치 저장<br/>.pth"]
    D --> E["영상 인식<br/>결과 확인"]
    E --> F["오탐·미탐<br/>데이터 보강"]
    F --> B
```

#### 2.2 모델 선정

| 구성 | 역할 |
| :--- | :--- |
| Faster R-CNN | 후보 영역을 탐색한 뒤 객체 종류 및 바운딩 박스를 예측하는 2단계 탐지 구조 |
| MobileNetV3-Large | 비교적 경량의 특징 추출 백본 |
| 320 | 모델의 입력 이미지 크기를 조정하는 설정 |
| FPN | 여러 크기의 특징 정보를 결합하여 거리와 화면 크기가 다른 객체의 탐지를 지원 |

COCO 사전학습 가중치를 기반으로 두 개의 대상 클래스를 학습하는 전이학습(Transfer Learning)을 적용하였다.

#### 2.3 반복 학습 및 개선

| 버전 | 학습 이미지 수 | 학습 과정 |
| :---: | ---: | :--- |
| V1 | 5장 | 초기 20 epoch 학습 |
| V5 | 64장 | 데이터 보강 후 40 epoch 학습 |
| V12 | 411장 | 오탐·미탐 사례를 계속 보강한 최종 모델 |

위 수치는 2026년 기말발표 자료에 기록된 학습 과정이다. 이미지 수와 학습 횟수는 정확도나 mAP를 의미하지 않는다. 별도의 독립 검증 데이터에 대한 정량 탐지 성능은 현재 확인되지 않았다.

### 3. RGB-D 인식 및 폭 추정

```mermaid
flowchart TD
    A["RealSense<br/>D435i"] --> B["RGB 영상"]
    A --> C["Depth 영상"]
    B --> D["객체 인식<br/>Faster R-CNN"]
    C --> E["RGB 좌표<br/>정렬"]
    D --> F["개구부 선택"]
    E --> G["깊이 기반<br/>경계 보정"]
    F --> G
    G --> H["폭·거리<br/>추정"]
    H --> I["화면 안내<br/>및 녹화"]
```

#### 3.1 처리 방식

1. RGB 영상에서 Faster R-CNN을 이용해 문틀과 열린 공간을 검출한다.
2. 탐지된 열린 영역 중 문틀과 일관된 영역을 측정 대상으로 선택한다.
3. Depth 영상을 RGB 좌표에 정렬하고, 문 표면과 개구부 뒤편의 깊이 차이를 이용해 개구부의 좌우 경계를 보정한다.
4. 유효한 깊이와 카메라 내부 파라미터를 이용해 픽셀 단위 경계 간격을 실제 폭으로 추정한다.
5. 개구부의 폭과 카메라 중심 기준 좌우 여유를 표시하여 조종자의 판단을 보조한다.

개구부의 폭과 거리를 함께 확인하는 이유는 영상의 바운딩 박스 크기만으로는 실제 물리적 폭을 알 수 없기 때문이다.

#### 3.2 통과 여유 표시

| 화면 상태 | 의미 |
| :--- | :--- |
| `FORWARD WIDTH CLEAR` | 측정된 개구부의 수평 폭과 카메라 중심 기준 여유가 설정 조건을 충족 |
| `ALIGNMENT NEEDED` | 폭은 확보되었으나 카메라 중심 기준 좌우 여유가 불균형 |
| `OPENING TOO NARROW` | 측정된 수평 개구부 폭이 설정한 기준보다 좁음 |
| `MEASUREMENT UNCERTAIN` | 유효한 경계 또는 깊이 정보를 충분히 확보하지 못함 |

기본 요구 폭은 **50 cm**이며, 설정값은 실행 시 변경할 수 있다. 프로젝트의 기체 너비는 발표자료 기준 약 463 mm였다. 근거리(약 1 m 이내)에서 표시하는 폭 판단 상태는 수평 여유에 대한 추정으로, 비행 중 모든 장애물과 기체 자세에 대한 안전을 보장하지 않는다.

### 4. 구현 결과 및 한계

- [x] 문틀·개구부 객체 탐지
- [x] V1~V12 반복 학습 및 데이터 보강
- [x] RGB-D 정렬 및 깊이 기반 경계 보정
- [x] 폭·거리 및 수평 여유 상태 표시
- [x] 실시간 영상 및 주석이 포함된 MP4 녹화
- [x] 실제 문 개구부를 대상으로 프로젝트 시연
- [ ] 독립 검증 데이터의 mAP·Precision·Recall 측정
- [ ] 다양한 거리·각도·조명 조건에서의 폭 추정 오차 검증

기말발표에서는 **폭 880 mm의 문을 대상으로 통과 시험**을 시연하였다. 다만 별도의 정량적인 정확도, 처리속도 또는 비행 성공률을 보고한 것은 아니다.

이 프로젝트의 핵심 성과는 직접 수집한 데이터로 객체 인식 모델을 반복 개선하고, 인식 결과를 깊이 센서 기반 공간 정보와 결합하여 실제 환경에 적용 가능한 인지 프로토타입을 구현한 데 있다.

### 5. 프로그램 다운로드

[**Doorway Detection v12 릴리스**](https://github.com/KWONhyeokjin02/doorway-detection/releases/tag/v12)에서 Assets의 `doorway-v12-complete.zip`을 다운로드한다.

압축을 푼 후 `doorway-deploy` 폴더에서 다음 주요 파일을 확인한다.

```text
doorway-deploy/
├── run.sh
├── doorway_clearance.py
└── runs/
    └── v12/
        └── doorway_model.pth
```

| 파일 | 역할 |
| :--- | :--- |
| `run.sh` | 프로그램 실행용 스크립트 |
| `doorway_clearance.py` | 객체 인식, 깊이 기반 폭 측정 및 화면 표시 |
| `doorway_model.pth` | V12 학습 가중치 |

이 저장소는 실행 프로그램과 가중치를 GitHub **Release** 형태로 배포한다. 위 구조는 릴리스 패키지의 주요 실행 파일 기준이다.

### 6. 실행 방법

#### 6.1 환경 준비

Python, PyTorch, torchvision, OpenCV, NumPy, pyrealsense2가 준비된 환경을 사용한다. 이미 설정한 환경이 있다면 활성화하고 다음 단계로 이동한다.

**일반 Ubuntu PC (Intel/AMD, CPU 실행)** — `doorway-deploy`에서 터미널을 열고 실행:

```bash
sudo apt update
sudo apt install python3-venv libgl1 libglib2.0-0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install opencv-python numpy pyrealsense2
```

- CPU 실행에는 별도의 GPU 설정이 필요하지 않으며, 실제 처리속도는 하드웨어에 따라 달라진다.
- CUDA GPU를 사용하는 PC는 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)를 참고한다.
- NVIDIA Jetson은 [PyTorch for Jetson 안내](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)를 참고하여 JetPack에 맞는 PyTorch와 호환 torchvision을 준비한다. OpenCV, NumPy, [pyrealsense2](https://pypi.org/project/pyrealsense2/)도 같은 환경에 설치한다.

#### 6.2 카메라 연결 및 실행

RealSense D435i를 USB로 연결하고, 카메라를 사용하는 다른 프로그램을 종료한다. `doorway-deploy` 폴더에서 명령을 실행한다.

```bash
bash run.sh
```

다른 요구 폭(예: 60 cm)을 설정하려면:

```bash
bash run.sh --required-width-cm 60
```

실행 후 화면에서 문틀과 개구부 검출 및 유효한 깊이 정보를 확인한다. 종료하려면 영상 창을 클릭한 뒤 `q` 또는 `Esc`를 누른다.

#### 6.3 MP4 녹화

```bash
bash run.sh --save-video "doorway_demo_$(date +%Y%m%d_%H%M%S).mp4"
```

종료 시 `Video saved:`가 터미널에 표시되면 탐지 화면이 포함된 MP4가 저장된 것이다.

#### 6.4 문제 해결

| 증상 | 확인 사항 |
| :--- | :--- |
| `run.sh: No such file or directory` | `doorway-deploy` 폴더에서 실행했는지 확인 |
| `ModuleNotFoundError` | 패키지를 설치한 Python 환경을 활성화 |
| `weights not found` | 릴리스 ZIP 및 `runs/v12/doorway_model.pth` 경로 확인 |
| 카메라 연결 오류 | 다른 카메라 프로그램 종료, USB 연결 확인 |

카메라 연결 전 가중치 경로와 체크섬을 확인하려면:

```bash
bash run.sh --check-weights
```

### 7. 프로젝트 정보

**권혁진 (Hyeokjin Kwon)** — 데이터 촬영 및 라벨링, 객체 인식 모델 학습·보강, RGB-D 인식 및 개구부 폭 추정 구현, 실시간 화면과 최종 시연을 수행한 학부 개인 프로젝트.

**과목:** 인공지능 시스템 (2026년 기말 프로젝트)

[↑ 언어 선택으로 돌아가기](#doorway-detection--clearance-estimation) · [English version ↓](#english)

---

## English

### Abstract

This project addresses the difficulty of assessing whether an indoor exploration UAV has sufficient doorway clearance when a remote pilot relies on camera imagery. An Intel RealSense D435i provides RGB-D data for detecting doorways and open passages and estimating their physical width and distance.

A Faster R-CNN MobileNetV3-Large 320 FPN detector was iteratively trained on personally captured and annotated images. The final V12 model was integrated with depth-based measurement and visualization software, including live detection, horizontal-clearance indicators, and annotated MP4 recording.

### 1. Project Overview

| Item | Description |
| :--- | :--- |
| Objective | Perception support for a pilot assessing doorway openings during indoor exploration |
| Main features | Doorway and opening detection, width and distance estimation, clearance visualization |
| Object detector | Faster R-CNN MobileNetV3-Large 320 FPN |
| Sensor | Intel RealSense D435i RGB-D |
| Compute platform | NVIDIA Jetson Orin Nano Super 8GB (project configuration) |
| Development tools | Python, PyTorch, torchvision, OpenCV, LabelMe, pyrealsense2 |
| Final version | V12 |
| Project type | Artificial Intelligence Systems final individual project (Hyeokjin Kwon) |

> The project focuses on perception and depth-based spatial measurement for operator assistance, not the implementation of autonomous flight control.

### 2. Dataset and Object Detection Model

#### 2.1 Data Collection and Annotation

RGB images were personally captured under various doorway-opening conditions, from closed doors to partially and fully open doors. LabelMe was used to annotate the doorway and the opening as separate bounding-box classes.

| Class | Meaning |
| :--- | :--- |
| `doorway` | Door frame and doorway region |
| `opening` | Open passage within the doorway |

```mermaid
flowchart TD
    A["RGB capture"] --> B["LabelMe<br/>annotation"]
    B --> C["PyTorch<br/>training"]
    C --> D["Save weights<br/>.pth"]
    D --> E["Check<br/>detections"]
    E --> F["Collect error<br/>cases"]
    F --> B
```

#### 2.2 Model Selection

| Component | Role |
| :--- | :--- |
| Faster R-CNN | Two-stage object detection with region proposals, classification, and bounding-box refinement |
| MobileNetV3-Large | Relatively lightweight feature-extraction backbone |
| 320 | Model input-size configuration |
| FPN | Multi-scale feature representation for objects at different apparent sizes |

Transfer learning was performed using COCO-pretrained weights and the two target object classes.

#### 2.3 Iterative Training

| Version | Training Images | Training Process |
| :---: | ---: | :--- |
| V1 | 5 | Initial training for 20 epochs |
| V5 | 64 | Expanded dataset and training for 40 epochs |
| V12 | 411 | Final model after iterative enrichment with false-positive and missed-detection cases |

These figures are from the 2026 final project presentation. Dataset size and training iterations are not accuracy or mAP measurements. Quantitative detection results on a separate independent validation dataset have not been established.

### 3. RGB-D Perception and Width Estimation

```mermaid
flowchart TD
    A["RealSense<br/>D435i"] --> B["RGB image"]
    A --> C["Depth image"]
    B --> D["Object<br/>detection"]
    C --> E["Align depth<br/>to RGB"]
    D --> F["Select<br/>opening"]
    E --> G["Refine<br/>edges"]
    F --> G
    G --> H["Estimate<br/>width / range"]
    H --> I["Display<br/>and record"]
```

#### 3.1 Processing Approach

1. Detect doorway and open-passage bounding boxes in the RGB image using Faster R-CNN.
2. Select an opening consistent with the detected doorway for measurement.
3. Align depth data to RGB coordinates and refine the left and right opening boundaries using depth differences between the doorway surface and the background.
4. Convert the pixel separation into an estimated physical width using valid depth measurements and camera intrinsics.
5. Display estimated width, distance, and lateral clearance relative to the camera center to assist the remote pilot.

A bounding box alone indicates image-space size, which is why depth information is required to estimate physical dimensions.

#### 3.2 Horizontal-Clearance Indicators

| Display State | Interpretation |
| :--- | :--- |
| `FORWARD WIDTH CLEAR` | Estimated horizontal opening and lateral clearance meet the configured condition |
| `ALIGNMENT NEEDED` | Opening is wide enough, but lateral clearance is uneven relative to the camera center |
| `OPENING TOO NARROW` | Estimated horizontal opening is narrower than the configured requirement |
| `MEASUREMENT UNCERTAIN` | Insufficient valid depth or boundary evidence |

The default required width is **50 cm**, which can be changed at runtime. The project aircraft was approximately 463 mm wide according to the final presentation. The close-range (approximately within 1 m) clearance status is a horizontal-width estimate; it does not guarantee obstacle clearance or safe flight for the full vehicle under all attitudes and conditions.

### 4. Implementation Results and Limitations

- [x] Doorway and opening object detection
- [x] Iterative training and dataset enrichment from V1 to V12
- [x] RGB-D alignment and depth-based boundary refinement
- [x] Width, distance, and horizontal-clearance status display
- [x] Live annotated display and MP4 recording
- [x] Project demonstration using a physical doorway
- [ ] Quantitative mAP, precision, and recall on independent validation data
- [ ] Width-estimation error evaluation across distances, viewing angles, and lighting conditions

The final presentation included a **passage test involving an 880 mm-wide doorway**. No independently verified numerical detection accuracy, processing speed, or flight-success rate is claimed.

The key result is the integration of a detector trained on a personally collected dataset with depth-based spatial information in a practical perception prototype.

### 5. Download the Program

Download `doorway-v12-complete.zip` under Assets on the [**Doorway Detection v12 release page**](https://github.com/KWONhyeokjin02/doorway-detection/releases/tag/v12).

Extract the ZIP and find the `doorway-deploy` folder. Its main execution files are:

```text
doorway-deploy/
├── run.sh
├── doorway_clearance.py
└── runs/
    └── v12/
        └── doorway_model.pth
```

| File | Purpose |
| :--- | :--- |
| `run.sh` | Application launcher |
| `doorway_clearance.py` | Object detection, depth-based width estimation, and display |
| `doorway_model.pth` | Trained V12 model checkpoint |

The application and trained weights are distributed through the repository's GitHub Release. The tree above shows the major execution files of that release package.

### 6. Running the Program

#### 6.1 Environment Setup

Use a Python environment with PyTorch, torchvision, OpenCV, NumPy, and pyrealsense2. If a compatible environment is already installed, activate it and proceed to the next step.

**Ubuntu PC (Intel/AMD, CPU inference)** — open a terminal in `doorway-deploy`:

```bash
sudo apt update
sudo apt install python3-venv libgl1 libglib2.0-0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install opencv-python numpy pyrealsense2
```

- CPU inference requires no GPU configuration; processing speed depends on hardware.
- For CUDA on a desktop PC, see the [PyTorch installation guide](https://pytorch.org/get-started/locally/).
- On NVIDIA Jetson, follow the [PyTorch for Jetson guide](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html) for a PyTorch and torchvision environment compatible with the installed JetPack. Make sure OpenCV, NumPy, and [pyrealsense2](https://pypi.org/project/pyrealsense2/) are available in the same Python environment.

#### 6.2 Connect the Camera and Run

Connect the RealSense D435i via USB and close any application already using the camera. Run from the `doorway-deploy` folder:

```bash
bash run.sh
```

For a different required width (for example, 60 cm):

```bash
bash run.sh --required-width-cm 60
```

Point the camera toward a doorway to view detections and available depth-based measurements. Click the video window and press `q` or `Esc` to stop.

#### 6.3 Record an MP4

```bash
bash run.sh --save-video "doorway_demo_$(date +%Y%m%d_%H%M%S).mp4"
```

When `Video saved:` appears in the terminal, the annotated MP4 has been saved.

#### 6.4 Troubleshooting

| Symptom | What to check |
| :--- | :--- |
| `run.sh: No such file or directory` | Confirm that the terminal is in the `doorway-deploy` folder |
| `ModuleNotFoundError` | Activate the Python environment containing the dependencies |
| `weights not found` | Check the release ZIP and `runs/v12/doorway_model.pth` path |
| Camera connection issue | Close other camera applications and check the USB connection |

To verify the selected model checkpoint path and checksum before connecting the camera:

```bash
bash run.sh --check-weights
```

### 7. Project Information

**Hyeokjin Kwon** — An individual undergraduate project covering data capture and annotation, object-detector training and iterative improvement, RGB-D perception and clearance-estimation implementation, live visualization, and final demonstration.

**Course:** Artificial Intelligence Systems (2026 final project)

[↑ Back to language selection](#doorway-detection--clearance-estimation) · [한국어 버전 ↑](#한국어)

---

<div align="center">

**From Object Detection to Spatial Perception**

*An undergraduate individual project exploring RGB-D vision for indoor UAV exploration.*

</div>

