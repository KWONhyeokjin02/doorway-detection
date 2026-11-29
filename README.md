# doorway-detection

# Doorway Detection v12

## 시연 영상 / Demo video

https://github.com/user-attachments/assets/68ac01a4-200b-4679-8547-6333c243572f

## 한국어

Intel RealSense D435i의 RGB 영상에서 문틀과 열린 틈을 탐지합니다. Depth 영상으로 열린 틈의 폭과 거리를 계산하고, 탐지 표시가 들어간 화면을 MP4로 녹화할 수 있습니다.

### 1. 프로그램 받기

1. [v12 릴리스 페이지](https://github.com/KWONhyeokjin02/doorway-detection/releases/tag/v12)를 엽니다.
2. 페이지 아래 **Assets**에서 **`doorway-v12-complete.zip`**을 클릭합니다. 실행 코드와 학습된 v12 가중치가 들어 있는 파일입니다.
3. 다운로드한 ZIP의 압축을 풉니다. 압축을 푼 폴더 안에서 `run.sh`가 들어 있는 **`doorway-deploy` 폴더**를 찾습니다.
4. 해당 폴더의 빈 곳을 우클릭하고 **터미널에서 열기**를 선택합니다. 위치가 맞는지 확인하려면 `ls`를 입력하세요. `run.sh`와 `doorway_clearance.py`가 보이면 맞습니다.

### 2. 처음 한 번만 실행 환경 준비하기

이미 PyTorch, torchvision, OpenCV, NumPy, pyrealsense2가 설치된 파이썬 환경이 있다면, 그 환경을 활성화하고 3단계로 넘어가세요.

**일반 Ubuntu PC(Intel/AMD, CPU 실행)**에서 처음 설치한다면, `doorway-deploy` 폴더에서 연 터미널에 아래 명령을 순서대로 입력합니다. CPU 실행은 GPU 설정 없이 시작할 수 있으며, PC 성능에 따라 화면 갱신 속도가 달라집니다.

```bash
sudo apt update
sudo apt install python3-venv libgl1 libglib2.0-0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install opencv-python numpy pyrealsense2
```

`.venv`는 이 프로그램에 필요한 패키지를 따로 설치하는 폴더입니다. 설치는 처음 한 번만 하면 됩니다. Ubuntu PC에서 CUDA GPU를 사용하려면 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)에서 장비에 맞는 설치 명령을 확인하세요.

**NVIDIA Jetson**에서는 먼저 [NVIDIA Jetson용 PyTorch 안내](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)에 따라 JetPack 버전에 맞는 PyTorch와 호환되는 torchvision 환경을 준비합니다. OpenCV, NumPy와 JetPack에 맞는 [pyrealsense2](https://pypi.org/project/pyrealsense2/)도 같은 파이썬 환경에서 사용할 수 있어야 합니다. 준비한 환경을 활성화한 뒤 아래 실행 단계로 넘어가세요.

### 3. 카메라 연결하고 실행하기

1. D435i를 USB로 연결합니다. RealSense Viewer처럼 카메라를 사용 중인 프로그램이 열려 있다면 닫습니다.
2. `doorway-deploy` 폴더에서 다음 명령을 실행합니다.

```bash
bash run.sh
```

3. 영상 창이 열리면 카메라를 문 쪽으로 향하게 합니다. 문틀과 열린 틈이 탐지되면 박스가 표시되고, 유효한 Depth 데이터가 있으면 폭과 거리가 표시됩니다.
4. 끝나면 영상 창을 클릭한 뒤 `q` 또는 `Esc`를 누릅니다.

기본 통과 기준 폭은 **50 cm**입니다. 기준을 60 cm로 바꿔 실행하려면 `bash run.sh --required-width-cm 60`을 사용하세요.

### 4. 화면을 MP4로 녹화하기

실시간 창을 닫은 뒤 아래 명령으로 실행합니다. 화면이 나오면 촬영을 시작하고, 끝나면 `q` 또는 `Esc`를 누릅니다.

```bash
bash run.sh --save-video "doorway_demo_$(date +%Y%m%d_%H%M%S).mp4"
```

터미널에 `Video saved:`가 표시되면 저장이 끝난 겁니다. MP4는 `doorway-deploy` 폴더에 생기며 탐지 박스와 화면에 표시된 폭·거리도 함께 저장됩니다.

### 실행이 안 될 때

| 증상 | 확인할 것 |
|---|---|
| `run.sh: No such file or directory` | `ls`를 입력해 `run.sh`가 있는 `doorway-deploy` 폴더인지 확인합니다. |
| `ModuleNotFoundError` | 패키지를 설치한 파이썬 환경을 활성화한 뒤 다시 실행합니다. |
| `weights not found` | **`doorway-v12-complete.zip`**을 받았는지 확인합니다. 정상 압축을 풀면 `runs/v12/doorway_model.pth`가 들어 있습니다. |
| 카메라를 찾지 못함 | 다른 카메라 프로그램을 닫고 D435i를 다시 연결합니다. 가능하면 USB 3 포트를 사용합니다. |

카메라를 연결하기 전에 가중치 경로만 확인하려면 `bash run.sh --check-weights`를 실행하세요.

---

## English

Doorway Detection v12 detects door frames and open passages in the RGB stream from an Intel RealSense D435i. It uses depth data to estimate opening width and distance and can save the annotated view as an MP4.

### 1. Download the program

1. Open the [v12 release page](https://github.com/KWONhyeokjin02/doorway-detection/releases/tag/v12).
2. Under **Assets**, download **`doorway-v12-complete.zip`**. It contains both the application code and the trained v12 model weights.
3. Extract the ZIP and find the **`doorway-deploy` folder** containing `run.sh`.
4. Right-click an empty area in that folder and choose **Open in Terminal**. To check your location, type `ls`. You should see `run.sh` and `doorway_clearance.py`.

### 2. Set up Python once

If you already have a Python environment with PyTorch, torchvision, OpenCV, NumPy, and pyrealsense2, activate it and skip to step 3.

**On an Intel/AMD Ubuntu PC using CPU inference**, run these commands in the `doorway-deploy` folder. This setup requires no GPU configuration. The frame rate depends on the PC.

```bash
sudo apt update
sudo apt install python3-venv libgl1 libglib2.0-0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install opencv-python numpy pyrealsense2
```

The `.venv` folder keeps the program's Python packages together. You only need to install them once. For CUDA on a desktop Ubuntu PC, see the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

**On NVIDIA Jetson**, follow the [NVIDIA PyTorch for Jetson guide](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html) to set up PyTorch and a compatible torchvision version for your JetPack release. Make sure OpenCV, NumPy, and the appropriate [pyrealsense2](https://pypi.org/project/pyrealsense2/) are available in the same Python environment. Activate that environment before continuing.

### 3. Connect the camera and run

1. Plug in the D435i over USB. Close any application already using it, such as RealSense Viewer.
2. From the `doorway-deploy` folder, run:

```bash
bash run.sh
```

3. Point the camera at a doorway. The window shows boxes around detected door frames and openings. Width and distance appear when valid depth data is available.
4. To stop, click the video window and press `q` or `Esc`.

The default required clearance width is **50 cm**. To use 60 cm, run `bash run.sh --required-width-cm 60`.

### 4. Record an MP4

Close the live window, then run the following command. Once the window appears, record your walkthrough. Press `q` or `Esc` when finished.

```bash
bash run.sh --save-video "doorway_demo_$(date +%Y%m%d_%H%M%S).mp4"
```

When the terminal displays `Video saved:`, the MP4 is ready in the `doorway-deploy` folder. It includes the detection boxes and any width and distance readings shown on screen.

### Troubleshooting

| Symptom | What to check |
|---|---|
| `run.sh: No such file or directory` | Type `ls` and check that your terminal is in the folder containing `run.sh`. |
| `ModuleNotFoundError` | Activate the Python environment where you installed the packages and try again. |
| `weights not found` | Verify that you downloaded **`doorway-v12-complete.zip`**. It contains `runs/v12/doorway_model.pth`. |
| Camera not found | Close other camera applications and reconnect the D435i. Use a USB 3 port if available. |

To verify the model weights path before connecting the camera, run `bash run.sh --check-weights`.
