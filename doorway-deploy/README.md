# Doorway Clearance

D435i의 RGB 영상으로 문틀과 열린 틈을 탐지하고, 같은 화면에 Depth 기반 폭·거리와 1m 이내 직진 가로 여유 판정을 표시합니다.

## 실행

터미널에서 `cd ~/doorway-deploy` 후 아래 명령 중 하나를 실행합니다.

```bash
bash run.sh
bash run.sh --recording /절대경로/녹화.db3
bash run.sh --save-video "data/videos/doorway_v12_$(date +%Y%m%d_%H%M%S).mp4"
```

첫 번째 명령은 연결된 D435i를 사용합니다. 두 번째 명령은 녹화 파일을 읽습니다. 영상 창에서 `q` 또는 `Esc`로 종료합니다. 기본 판정 폭은 시연용 50cm입니다. `--required-width-cm 55`처럼 변경할 수 있습니다.

`--save-video`를 주면 화면에 표시된 RGB 영상, 탐지 박스, 폭·거리 및 통과 여유가 MP4에 함께 저장됩니다. 화면이 뜨면 촬영을 시작하고, `q` 또는 `Esc`로 종료하면 MP4 저장이 완료됩니다. 기존 프로젝트에서 `doorway_clearance.py`를 직접 실행할 때도 같은 옵션을 사용할 수 있습니다.

기본 가중치는 v12의 40에폭 최종 파일인 `runs/v12/doorway_model.pth`입니다. 배포 폴더에 해당 파일이 없으면 `~/doorway-detection/runs/v12/doorway_model.pth`를 찾아 사용합니다.

`bash run.sh --check-weights`를 실행하면 카메라 연결 없이 선택된 가중치의 절대 경로와 SHA-256을 확인할 수 있습니다. 원본 v12 파일의 SHA-256과 같으면 동일한 파일입니다. 다른 가중치를 지정했다면 점검할 때도 같은 `--weights /절대경로/doorway_model.pth`를 전달하세요.

문틀과 열린 틈 모두 신뢰도가 0.70 이상인 탐지만 사용합니다. 같은 클래스의 박스가 겹칠 때 교차 면적이 작은 박스 면적의 20% 이상이면 큰 박스만 남깁니다. 면적이 같으면 신뢰도가 높은 박스를 우선합니다.

`doorway_clearance.py`만 기존 프로젝트 폴더에 넣어서 실행할 수도 있습니다.

```bash
cd ~/doorway-detection
.venv/bin/python doorway_clearance.py --required-width-cm 50
```

## Jetson으로 옮기기

PC에서 다음 명령을 실행한 뒤 `doorway-deploy` 폴더를 Jetson 홈 폴더로 복사합니다.

```bash
mkdir -p ~/doorway-deploy/runs/v12
cp ~/doorway-detection/runs/v12/doorway_model.pth ~/doorway-deploy/runs/v12/
```

Jetson에서 PyTorch, torchvision, NumPy, OpenCV와 pyrealsense2가 설치된 파이썬 환경을 활성화합니다. 파이썬 경로를 직접 고르려면 `DOORWAY_PYTHON=/절대경로/bin/python bash run.sh`를 사용합니다. 녹화를 재생할 경우 그 `.db3` 파일도 함께 옮깁니다.

현재 검증에 사용한 모델 생성 방식을 그대로 사용합니다. 해당 파이썬 환경에 기본 torchvision 모델 캐시가 없으면 첫 실행에서 다운로드를 시도합니다. 인터넷 없이 실행하려면 PC의 기본 모델 캐시도 `torch-cache/hub/checkpoints/`에 함께 복사합니다. PC에서 원래 캐시 위치는 `python -c 'import torch; print(torch.hub.get_dir())'`로 확인할 수 있습니다.
