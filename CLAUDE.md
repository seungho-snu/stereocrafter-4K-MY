# CLAUDE.md — stereocrafter-4K

운영 규칙과 맥락. 이 레포에서 작업할 때 이 파일부터 읽고 시작.

## 이 레포의 정체성

**Hi-res fusion의 reference implementation**. 비디오 입력(4K)을 받아서
half-width SBS 3840×2160을 만드는 파이프라인.

여기서 검증된 모든 패턴이 [`stereocrafter-3d-photo-4K`](https://github.com/seungho-snu/stereocrafter-3d-photo-4K)로 포팅됐음.
fusion 알고리즘이나 핵심 패턴을 바꿀 때 이 레포가 **source of truth**이므로,
여기 변경 후 3d-photo-4K에도 반영해야 함. 반대는 아님.

원본 StereoCrafter (TencentARC)의 fork이지만 upstream 파일 (`inpainting_inference.py`,
`depth_splatting_inference.py`)은 **수정 금지**. 그 대신 별도의 hi-res fusion 스크립트
레이어를 위에 쌓았음.

## 레포 위치 관계

```
TencentARC/stereocrafter (upstream)
        │ fork
        ▼
seungho-snu/stereocrafter  ← batch 기능만 추가
        │ copy
        ▼
seungho-snu/stereocrafter-4K  ← 이 레포. hi-res fusion 파이프라인 추가
        │ shared modules ported to
        ▼
seungho-snu/stereocrafter-3d-photo-4K  ← 이미지 입력 버전
```

`stereocrafter-3d-photo` (원본 안정판)는 별도 계보. 4K 관련 없음.

## 파이프라인 (3-stage split)

```
4K video
    ↓
stage12_depth_splat.py       [GPU: DepthCrafter + Forward_Warp]
    │   또는
stage12_depth_v2.py          [GPU: pluggable depth (DAv2/external) + Forward_Warp]
    ↓ (process exits, CUDA context released)
stage3_grid_inpaint.py       [GPU: StereoCrafter inpaint as subprocess]
    ↓ (process exits)
stage456_fusion_sbs.py       [CPU: upsample + feather fuse + half-width SBS]
    ↓
<stem>_final_sbs_halfwidth.mp4
```

각 stage가 **독립 Python 프로세스**. `run_hires_fusion.sh`가 순차 호출.

`--depth_model` 디스패치:
- `depthcrafter` (default) → `stage12_depth_splat.py` (frozen 원본 경로). 캐시 호환.
- `dav2` / `external`     → `stage12_depth_v2.py` (provider 추상화 + `_dm{name}` suffix).

`stage3` / `stage456`는 동일한 `--depth_model`을 받아 매칭되는 upstream 파일 찾음.

## 확정된 검증 패턴 — 변경 금지

### 1. Grid quadrant는 반드시 128-multiple로 반올림
`stage3_grid_inpaint.py`의 `_compose_grid()`에서:
```python
h = round(H * scale / 128) * 128
w = round(W * scale / 128) * 128
```
이유: StereoCrafter Stage 2 UNet이 latent space에서 3-level downsample. VAE 8× +
UNet 3 halvings = 64×. **픽셀 기준 64-multiple로는 부족함** — 두 번 halving 후
홀수가 나오면 skip connection dim mismatch (`Expected size 20 got 19`).
128-multiple이면 latent가 16-multiple → 세 번 halving까지 깔끔.

### 2. Subprocess stderr는 live tee + 로그 파일
`subprocess.call(cmd)` 금지. `subprocess.Popen` + `stdout=PIPE, stderr=STDOUT,
bufsize=1, text=True` + 라인 단위 print + 로그 파일 쓰기. `python -u` 와
`PYTHONUNBUFFERED=1` 둘 다 설정. 슈퍼컴 터미널에서 child stderr가 삼켜지는 현상
방지. 실패 시 마지막 60줄을 RuntimeError 메시지에 포함.

### 3. Pipeline은 독립 Python 프로세스로 쪼갬
한 프로세스에서 CUDA-heavy 단계 체이닝하지 말 것. 슈퍼컴 exclusive-compute GPU에서
parent context가 child GPU 접근 차단 → `CUDA error: CUDA-capable device(s)
is/are busy or unavailable`. `torch.cuda.empty_cache()`는 caching allocator만 비움.
driver context는 프로세스 종료 전까지 유지됨.

### 4. 중간 mp4는 ffmpeg libx264 yuv420p로 저장
`write_video_ffmpeg()`가 담당. OpenCV `VideoWriter_fourcc(*"mp4v")` 사용 금지.
OpenCV mp4v는 4K 이상에서 깨진 mp4 만들고 decord가 `cannot find video stream with
wanted index: -1` 에러.

### 5. 비기본 파라미터만 파일명 suffix에 인코딩
`hires_utils.py::build_param_suffix()`. 기본값이면 빈 suffix → clean한 이름.
스위프 시 clobber 방지. 현재 인코딩:
`_md{disp}_dr{depth_res}_up{upscale[:3]}_tn{tile_num}_zd{zero_depth*100}_sf{scale_factor}_dd{depth_dilate}_pd{mask_dilate}_bk{blur_ksize}_bs{blur_sigma}_sd{soft_mask_dilate}`

현재 default 값 (이 값일 때 해당 bit이 suffix 에서 생략됨):
`max_disp=20, depth_res=1920, upscale=bicubic, tile_num=2, zero_depth=0,
scale_factor=1, depth_dilate=0, mask_dilate=5, blur_ksize=21, blur_sigma=7,
soft_mask_dilate=0`

`build_param_suffix_v2(depth_model, dav2_size, depth_path, **kwargs)`는 위 함수를
래핑하면서 `_dm{name}` bit을 맨 앞에 붙임 (depth-source identity). `depth_model
='depthcrafter'`(default)일 때 dm-bit이 비어 있어 결과 suffix가 legacy 출력과
byte-equal — 기존 캐시 그대로 재사용. **기존 `build_param_suffix` 시그니처는
변경 금지** (3d-photo-4K가 복사해서 사용 중) — 새 파라미터 추가 시 반드시
keyword-only로 default 갖고 들어가야 함 (zd/sf가 이 패턴의 reference example).

## 환경 설정 (슈퍼컴 `.venv` 기준)

프로젝트 루트에 `env.sh`:
```bash
source .venv/bin/activate
export TORCH_CUDA_ARCH_LIST="7.0;8.0;9.0"   # Forward-Warp multi-arch
export HF_HUB_OFFLINE=1                      # 모델 재다운로드 방지
export TRANSFORMERS_OFFLINE=1
```

xformers 이슈 (H100에서 `sm50 built` 에러) 시:
```bash
pip uninstall -y xformers
```
`XFORMERS_DISABLED=1`은 diffusers가 무시하는 경우가 있어 신뢰 불가.

상세는 [`seungho-snu/linux-dev-notes/cuda/xformers-sm-mismatch.md`](https://github.com/seungho-snu/linux-dev-notes/blob/main/cuda/xformers-sm-mismatch.md).

## 파일 구조

```
hires_utils.py              suffix 인코딩, stage 경로 lookup, video I/O
                            (build_param_suffix_v2 = depth-model-aware wrapper)
fusion.py                   alpha-feather blending. self-test 포함.
depth_providers.py          DepthProvider ABC + DepthCrafter/DAv2/External
                            providers + make_provider() factory
stage12_depth_splat.py      Stage 1-2 (DepthCrafter + 4K forward warp). 원본, frozen.
stage12_depth_v2.py         Stage 1-2 v2 dispatcher (--depth_model)
stage3_grid_inpaint.py      Stage 3 (1920 grid + StereoCrafter subprocess)
stage456_fusion_sbs.py      Stage 4-6 (upsample + fuse + half-width SBS)
run_hires_fusion.sh         단일 비디오 orchestrator
batch_hires_fusion.sh       폴더 batch (per-video 기본)

# upstream StereoCrafter (수정 금지):
inpainting_inference.py
depth_splatting_inference.py

# 기존 batch 모드 (hi-res fusion과 별개):
batch_inference.py
batch_run.sh
```

## Depth-to-disparity mapping (Stage 1-2)

`stage12_depth_splat.py::_run_splat_4k()` 와 `stage12_depth_v2.py::_run_splat_4k()`
에서 normalized depth → 4K disparity 매핑:

```
disp = (d − zero_depth) × scale_factor × max_disp
```

**현재 default**: `zero_depth=0.0, scale_factor=1.0` → `disp = d × max_disp`, 범위
`[0, max_disp]`. depth=0 (farthest) 픽셀이 화면 평면에 놓이고 나머지는 모두
앞으로 튀어나옴 (pure pop-out). max_disp 가 literal cap 역할.

**Legacy `(d × 2 − 1) × max_disp`**: 명시적으로 `--zero_depth 0.5 --scale_factor 2.0`
지정 필요. 그러면 suffix `_zd50_sf2` 가 붙어 캐시 file로 분리됨.

> ⚠️ **Default 변경 이력**: 초기 zd/sf 도입 시 default 는 `zero_depth=0.5,
> scale_factor=2.0` 이었음 (legacy 와 numerical byte-equal). 이후 default를
> `zero_depth=0, scale_factor=1` 로 변경. **그 사이에 suffix 없이 저장된 파일은
> 옛 legacy default 로 만들어진 것**이므로, 새 default 하에서 같은 suffix 없는
> 파일과 의미가 다름. clean state 원하면 outputs_hires_fusion/ 비우고 재생성.

세 파라미터의 역할:
- `max_disp`: disparity scale knob (4K 픽셀 단위). 새 default 에서는 literal cap.
- `zero_depth`: convergence plane (disp=0이 되는 depth value). 올리면 push-back↑.
- `scale_factor`: `(d − zero_depth)`에 곱하는 게인. `max_disp`와 곱셈으로
  redundant — disp 출력만 보면 `scale_factor × max_disp` product만 중요.
  legacy 재현 때만 명시적으로 2.0 으로 올림. 평소엔 default 1.0 유지.

**민감도**: static convergence 조정은 stereo SW 표준 (well-known prior art),
공개 OK. monocular depth 분포 skew 보정의 **adaptive** 버전 (saliency 또는 frame
center depth median 기반 자동 zero-plane 추정) 은 patent 후보로 분리 보존.

## 새 작업 시 주의

### 하면 됨
- `fusion.py`에 새 blending strategy 추가 (frequency-aware 등). 기존 `fuse_video()`
  시그니처 유지하며 새 함수로 parallel 추가.
- `hires_utils.py`에 새 helper 추가. 기존 함수 시그니처는 **절대 변경 금지** —
  `stereocrafter-3d-photo-4K`가 복사해 쓰고 있음.
- 새 stage 스크립트 추가 (예: 다른 inpainting 모델 실험용). 기존 stage는 그대로.

### 하면 안 됨
- Upstream `inpainting_inference.py` / `depth_splatting_inference.py` 수정.
  필요하면 orchestrator 쪽에서 전처리/후처리로 해결.
- Pipeline을 다시 monolithic으로 합치기. 3-stage split은 의도적 설계.
- Grid quadrant 반올림을 128에서 64로 되돌리기.
- `subprocess.call(cmd)` 단독 사용.

## 파라미터 튜닝 워크플로

`skip_existing=True` 기본 동작 활용:
```bash
# 전체 실행
bash run_hires_fusion.sh video.mp4

# Stage 5 (feather fusion) 파라미터만 바꿔 재실행
rm outputs_hires_fusion/*_stage5_*.mp4 outputs_hires_fusion/*_final_*.mp4
bash run_hires_fusion.sh video.mp4 --mask_dilate_size 7 --blur_sigma 10
# Stage 1-2-3는 기존 결과 재활용됨
```

또는 `--only_stage 456` 으로 명시적 지정.

### zero_depth sweep
`zero_depth` 변경은 Stage 1-2 (warp)부터 다시 돌아야 함 (disparity field
자체가 달라짐). suffix가 자동 분리되므로 같은 디렉토리에 공존:
```bash
# 새 default 기준 sweep (default = 0 → pure pop-out, 올릴수록 push-back 추가)
for zd in 0.0 0.2 0.3 0.5; do
  bash run_hires_fusion.sh video.mp4 --zero_depth $zd
done
# → outputs_hires_fusion/video_final_sbs_halfwidth.mp4         (zd=0, default)
#   outputs_hires_fusion/video_final_sbs_halfwidth_zd20.mp4
#   outputs_hires_fusion/video_final_sbs_halfwidth_zd30.mp4
#   outputs_hires_fusion/video_final_sbs_halfwidth_zd50.mp4

# Legacy 동작 재현 (symmetric ±max_disp)
bash run_hires_fusion.sh video.mp4 --zero_depth 0.5 --scale_factor 2.0
# → outputs_hires_fusion/video_final_sbs_halfwidth_zd50_sf2.mp4
```

## 특허/연구 민감도

Hi-res fusion 아이디어 자체 (asymmetric resolution cascade: 4K geometry + 1920
diffusion + detail-preserving fusion) 는 **특허 후보**. `splat-inpaint-frequency-fusion`
topic과 직결. Public commit/push 시 novel 방법의 detail을 너무 구체적으로 commit
메시지/README에 적지 말 것. 현재 alpha feathering까지는 baseline이므로 공개 OK.
Frequency-aware variant 구현 시 민감도 재평가 필요.

Disparity mapping (`zero_depth`, `scale_factor`) 의 **static** 형태는 stereo
표준 기능 (convergence/IPD 조정) 이라 공개 OK. 단 **adaptive** 형태 — saliency
또는 frame center depth median 기반 자동 zero-plane 결정 — 는 monocular depth
정규화의 영상별 일관성 문제를 해결하는 system claim 후보이므로 patent
filing 전까지는 별도 branch / private 으로 두고 구현·평가만 진행.

## 관련 문서

### 이 레포 안 (docs/)
- [`docs/STEREO_DEPTH_CONTROL.md`](docs/STEREO_DEPTH_CONTROL.md) — depth-to-disparity 매핑 종합. 수식, `d` 정의, **부호 규약 (코드 변수 vs 학계)**, default 변경 이력, 튜닝 레시피, 한계 (relative inverse-depth, frame violation, vergence). 입체감 관련 질문 받으면 먼저 여기 참조.
- [`docs/SUFFIX_ENCODING.md`](docs/SUFFIX_ENCODING.md) — 파라미터 → 파일명 인코딩 규칙. `zd{N}` 등 양방향 변환표, full mode, 구현 노트 (`build_param_suffix` signature 변경 금지 룰 포함).
- [`docs/PARAMETER_TUNING.md`](docs/PARAMETER_TUNING.md) — 어떤 파라미터가 어느 stage 까지 cache invalidate 하는지 dependency map, sweep workflow (cost-conscious ordering), symptom-driven tuning table.

### 외부 레포
- [`seungho-snu/research-journal`](https://github.com/seungho-snu/research-journal) — 개발 history, 시행착오
- [`seungho-snu/linux-dev-notes`](https://github.com/seungho-snu/linux-dev-notes) — 환경/도구 레퍼런스
  - `cuda/multi-arch-빌드.md` — Forward-Warp 같은 커스텀 extension
  - `cuda/xformers-sm-mismatch.md` — xformers H100 이슈
  - `ffmpeg/decord-호환성.md` — OpenCV mp4v 문제
- [`seungho-snu/stereocrafter-3d-photo-4K`](https://github.com/seungho-snu/stereocrafter-3d-photo-4K) — 이미지 입력 포트

## 한 줄 요약

> 이 레포는 hi-res fusion의 reference implementation. 여기 변경 후 3d-photo-4K
> 도 반영. upstream StereoCrafter 수정 금지. 3-stage split 유지. Grid quadrant
> 128-multiple. Subprocess stderr tee. 특허 민감.
