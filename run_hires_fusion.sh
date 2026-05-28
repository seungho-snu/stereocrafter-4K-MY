#!/bin/bash
# =============================================================================
# Hi-res Fusion - Single Video Wrapper (3-stage split)
# =============================================================================
# Runs stage 1-2, stage 3, and stage 4-6 as INDEPENDENT Python processes.
# Each process exits before the next starts, so its CUDA context is fully
# released by the OS. This fixes "CUDA error: CUDA-capable device(s) is/are
# busy or unavailable" that can happen on exclusive-compute-mode GPUs (e.g.
# some supercomputer scheduling policies).
#
# For batch processing, use batch_hires_fusion.sh
#
# Usage:
#   bash run_hires_fusion.sh <input_video> [options]
#
# Options (all optional):
#   --save_dir PATH
#
#   ---- Depth-model dispatch (NEW) -----------------------------------------
#   --depth_model NAME       depthcrafter (default) | dav2 | external
#                            When non-default, Stage 1-2 uses stage12_depth_v2.py
#                            and outputs carry an extra _dm{name} suffix bit so
#                            different depth backends do not clobber each other.
#                            Stage 3 / Stage 4-6 receive matching --depth_model
#                            so they find the same files.
#
#   ---- DepthCrafter-only --------------------------------------------------
#   --depth_res N            (default: 1920; try 1280 if OOM)
#
#   ---- DAv2-only ----------------------------------------------------------
#   --dav2_size NAME         small | base | large (default) | giant
#   --dav2_backend NAME      native (default; needs submodule + .pth in weights/)
#                            | hf  (HuggingFace transformers, no submodule)
#   --dav2_checkpoint PATH   override default weights path
#                            (default: weights/depth_anything_v2_<enc>.pth)
#   --dav2_input_size N      short-side target, snapped to 14 multiple
#                            (default 1078 = 14*77; matches DAv2 official `--image-size`).
#
#   ---- External-only ------------------------------------------------------
#   --depth_path PATH        .npz (key='depth') or directory of .npy / .png
#   --invert_depth BOOL      True if source uses metric depth (meters)
#
#   ---- Per-frame quality knob (DAv2 / external) ---------------------------
#   --temporal_sigma N       Gaussian smoothing sigma along the time axis
#                            (default 0.0; recommend 1.5 for dav2)
#
#   ---- Splat / dilation ---------------------------------------------------
#   --max_disp N             (default: 20.0)
#   --zero_depth F           (default: 0.0  -- depth value mapped to disp=0,
#                             lower = more pop-out / less push-back)
#   --scale_factor F         (default: 1.0  -- depth-to-disp slope; sf*md = effective range)
#   --tile_num N             (default: 2)
#   --upscale_method NAME    (bicubic / lanczos / bilinear)
#   --depth_dilate_size N    (4K depth max-filter kernel; 0 = off, try 5/7/11)
#   --debug_dilation BOOL    (if True AND depth_dilate_size>0, save pre-dilation
#                             depth_vis/warped/mask + 2x3 comparison grid)
#
#   ---- Fusion (Stage 4-6) -------------------------------------------------
#   --mask_dilate_size N           (feather: default 5)
#   --blur_ksize N           (feather: default 21)
#   --blur_sigma N           (feather: default 7.0)
#   --soft_mask_dilate_size N (fusion-weight max-filter, applied AFTER blur;
#                              0 = off, try 11/21/41 at 4K)
#   --debug_fusion BOOL      (if True AND soft_mask_dilate_size>0, save
#                             pre/post weight + fused videos and 2x2 grid)
#
#   ---- Misc ---------------------------------------------------------------
#   --full_param_names BOOL  (if True, encode ALL params (incl. defaults)
#                             into output filenames so they self-document.
#                             Default False = clean names; cached files
#                             from a previous run will NOT be reused if
#                             you flip this flag.)
#   --process_length N       (default -1 = all frames)
#   --only_stage N           (12 = only stage12, 3 = only stage3, 456 = only stage456)
# =============================================================================
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <input_video> [options]"
    exit 1
fi

INPUT="$1"; shift

# Fail-fast guards: catch the most common misuse before it bubbles down to
# decord and produces a confusing low-level "Is a directory" error.
if [ ! -e "$INPUT" ]; then
    echo "[ERROR] input does not exist: $INPUT" >&2
    exit 1
fi
if [ -d "$INPUT" ]; then
    echo "[ERROR] input is a directory, not a video file: $INPUT" >&2
    echo "        run_hires_fusion.sh expects a single video file." >&2
    echo "        For folder batch processing use:" >&2
    echo "          bash batch_hires_fusion.sh \"$INPUT\" [options]" >&2
    exit 1
fi
if [ ! -f "$INPUT" ]; then
    echo "[ERROR] input is not a regular file: $INPUT" >&2
    exit 1
fi

# Defaults
SAVE_DIR="./outputs_hires_fusion"

# Depth-model dispatch
DEPTH_MODEL="depthcrafter"

# DepthCrafter
DEPTH_RES=1920

# DAv2
DAV2_SIZE="large"
DAV2_BACKEND="native"
DAV2_CHECKPOINT=""
DAV2_INPUT_SIZE=1078

# External
DEPTH_PATH=""
INVERT_DEPTH=False

# Per-frame quality
TEMPORAL_SIGMA=0.0

# Splat
MAX_DISP=20.0
ZERO_DEPTH=0.0
SCALE_FACTOR=1.0
TILE_NUM=2
UPSCALE="bicubic"
DEPTH_DILATE=0
DEBUG_DILATION=False

# Fusion
DILATE=5
BLUR_K=21
BLUR_S=7.0
SD=0
DEBUG_FUSION=False
COLOR_MATCH=True
CM_METHOD=meanstd
DEBUG_CM=False
DITHER=False
DITHER_AMOUNT=2
DITHER_PATTERN=uniform
DITHER_REGION=transition
DITHER_EDGE_AWARE=False
DUMP_DEBUG=False
DEBUG_FRAME=0

# Misc
FULL_NAMES=False
PROC_LEN=-1
ONLY_STAGE=0

PRE_TRAINED="./weights/stable-video-diffusion-img2vid-xt-1-1"
DEPTHCRAFTER="./weights/DepthCrafter"
STEREOCRAFTER="./weights/StereoCrafter"

while [ $# -gt 0 ]; do
    case "$1" in
        --save_dir)              SAVE_DIR="$2"; shift 2 ;;
        # depth dispatch
        --depth_model)           DEPTH_MODEL="$2"; shift 2 ;;
        # depthcrafter
        --depth_res)             DEPTH_RES="$2"; shift 2 ;;
        # dav2
        --dav2_size)             DAV2_SIZE="$2"; shift 2 ;;
        --dav2_backend)          DAV2_BACKEND="$2"; shift 2 ;;
        --dav2_checkpoint)       DAV2_CHECKPOINT="$2"; shift 2 ;;
        --dav2_input_size)       DAV2_INPUT_SIZE="$2"; shift 2 ;;
        # external
        --depth_path)            DEPTH_PATH="$2"; shift 2 ;;
        --invert_depth)          INVERT_DEPTH="$2"; shift 2 ;;
        # per-frame quality
        --temporal_sigma)        TEMPORAL_SIGMA="$2"; shift 2 ;;
        # splat
        --max_disp)              MAX_DISP="$2"; shift 2 ;;
        --zero_depth)            ZERO_DEPTH="$2"; shift 2 ;;
        --scale_factor)          SCALE_FACTOR="$2"; shift 2 ;;
        --tile_num)              TILE_NUM="$2"; shift 2 ;;
        --upscale_method)        UPSCALE="$2"; shift 2 ;;
        --depth_dilate_size)     DEPTH_DILATE="$2"; shift 2 ;;
        --debug_dilation)        DEBUG_DILATION="$2"; shift 2 ;;
        # fusion
        --mask_dilate_size)      DILATE="$2"; shift 2 ;;
        --blur_ksize)            BLUR_K="$2"; shift 2 ;;
        --blur_sigma)            BLUR_S="$2"; shift 2 ;;
        --soft_mask_dilate_size) SD="$2"; shift 2 ;;
        --debug_fusion)          DEBUG_FUSION="$2"; shift 2 ;;
        --color_match)           COLOR_MATCH="$2"; shift 2 ;;
        --color_match_method)    CM_METHOD="$2"; shift 2 ;;
        --debug_color_match)     DEBUG_CM="$2"; shift 2 ;;
        --boundary_dither)       DITHER="$2"; shift 2 ;;
        --dither_amount)         DITHER_AMOUNT="$2"; shift 2 ;;
        --dither_pattern)        DITHER_PATTERN="$2"; shift 2 ;;
        --dither_region)         DITHER_REGION="$2"; shift 2 ;;
        --dither_edge_aware)     DITHER_EDGE_AWARE="$2"; shift 2 ;;
        --dump_dither_debug)     DUMP_DEBUG="$2"; shift 2 ;;
        --dither_debug_frame)    DEBUG_FRAME="$2"; shift 2 ;;
        # misc
        --full_param_names)      FULL_NAMES="$2"; shift 2 ;;
        --process_length)        PROC_LEN="$2"; shift 2 ;;
        --only_stage)            ONLY_STAGE="$2"; shift 2 ;;
        --pre_trained_path)      PRE_TRAINED="$2"; shift 2 ;;
        --depthcrafter_path)     DEPTHCRAFTER="$2"; shift 2 ;;
        --stereocrafter_path)    STEREOCRAFTER="$2"; shift 2 ;;
        *) echo "[ERROR] unknown option: $1"; exit 1 ;;
    esac
done

# Pick stage12 entrypoint based on depth_model.
# - depthcrafter (default): stage12_depth_splat.py (frozen original) for
#   bit-equal compatibility with existing cached outputs.
# - dav2 / external: stage12_depth_v2.py dispatcher.
if [ "$DEPTH_MODEL" = "depthcrafter" ]; then
    STAGE12_SCRIPT="stage12_depth_splat.py"
else
    STAGE12_SCRIPT="stage12_depth_v2.py"
fi

echo "run_hires_fusion:"
echo "  input            = $INPUT"
echo "  save_dir         = $SAVE_DIR"
echo "  depth_model      = $DEPTH_MODEL  (stage12 entry: $STAGE12_SCRIPT)"
case "$DEPTH_MODEL" in
    depthcrafter)
        echo "  depth_res        = $DEPTH_RES"
        ;;
    dav2)
        echo "  dav2_size        = $DAV2_SIZE"
        echo "  dav2_backend     = $DAV2_BACKEND"
        if [ -n "$DAV2_CHECKPOINT" ]; then echo "  dav2_checkpoint  = $DAV2_CHECKPOINT"; fi
        echo "  dav2_input_size  = $DAV2_INPUT_SIZE  (short side, 14-multiple)"
        echo "  temporal_sigma   = $TEMPORAL_SIGMA"
        ;;
    external)
        echo "  depth_path       = $DEPTH_PATH"
        echo "  invert_depth     = $INVERT_DEPTH"
        echo "  temporal_sigma   = $TEMPORAL_SIGMA"
        ;;
esac
echo "  max_disp         = $MAX_DISP"
echo "  zero_depth       = $ZERO_DEPTH"
echo "  scale_factor     = $SCALE_FACTOR"
echo "  tile_num         = $TILE_NUM"
echo "  upscale_method   = $UPSCALE"
echo "  depth_dilate     = $DEPTH_DILATE"
echo "  debug_dilation   = $DEBUG_DILATION"
echo "  feather          = dilate=$DILATE, blur=$BLUR_K, sigma=$BLUR_S"
echo "  soft_mask_dilate = $SD"
echo "  debug_fusion     = $DEBUG_FUSION"
echo "  color_match      = $COLOR_MATCH (method=$CM_METHOD, debug=$DEBUG_CM)"
echo "  boundary_dither  = $DITHER (amount=$DITHER_AMOUNT, pattern=$DITHER_PATTERN, region=$DITHER_REGION, edge_aware=$DITHER_EDGE_AWARE)"
echo "  dither_debug     = $DUMP_DEBUG (frame=$DEBUG_FRAME)"
echo "  full_param_names = $FULL_NAMES"
echo "  process_length   = $PROC_LEN"
if [ "$ONLY_STAGE" != "0" ]; then
    echo "  only_stage       = $ONLY_STAGE"
fi
echo ""

# ---- Stage 1-2: depth + 4K splat ----
if [ "$ONLY_STAGE" = "0" ] || [ "$ONLY_STAGE" = "12" ]; then
    echo "=== Stage 1-2: depth ($DEPTH_MODEL) + 4K splat ==="

    if [ "$DEPTH_MODEL" = "depthcrafter" ]; then
        # Original frozen entrypoint -- no v2 args
        python "$STAGE12_SCRIPT" \
            --input_video        "$INPUT" \
            --save_dir           "$SAVE_DIR" \
            --depth_res          "$DEPTH_RES" \
            --max_disp           "$MAX_DISP" \
            --zero_depth         "$ZERO_DEPTH" \
            --scale_factor       "$SCALE_FACTOR" \
            --upscale_method     "$UPSCALE" \
            --tile_num           "$TILE_NUM" \
            --depth_dilate_size  "$DEPTH_DILATE" \
            --debug_dilation     "$DEBUG_DILATION" \
            --full_param_names   "$FULL_NAMES" \
            --process_length     "$PROC_LEN" \
            --pre_trained_path   "$PRE_TRAINED" \
            --depthcrafter_path  "$DEPTHCRAFTER"
    else
        # v2 dispatcher path
        EXTRA_ARGS=()
        if [ -n "$DAV2_CHECKPOINT" ]; then
            EXTRA_ARGS+=(--dav2_checkpoint "$DAV2_CHECKPOINT")
        fi
        if [ -n "$DEPTH_PATH" ]; then
            EXTRA_ARGS+=(--depth_path "$DEPTH_PATH")
        fi
        python "$STAGE12_SCRIPT" \
            --input_video        "$INPUT" \
            --save_dir           "$SAVE_DIR" \
            --depth_model        "$DEPTH_MODEL" \
            --depth_res          "$DEPTH_RES" \
            --dav2_size          "$DAV2_SIZE" \
            --dav2_backend       "$DAV2_BACKEND" \
            --dav2_input_size    "$DAV2_INPUT_SIZE" \
            --invert_depth       "$INVERT_DEPTH" \
            --temporal_sigma     "$TEMPORAL_SIGMA" \
            --max_disp           "$MAX_DISP" \
            --zero_depth         "$ZERO_DEPTH" \
            --scale_factor       "$SCALE_FACTOR" \
            --upscale_method     "$UPSCALE" \
            --tile_num           "$TILE_NUM" \
            --depth_dilate_size  "$DEPTH_DILATE" \
            --debug_dilation     "$DEBUG_DILATION" \
            --full_param_names   "$FULL_NAMES" \
            --process_length     "$PROC_LEN" \
            --pre_trained_path   "$PRE_TRAINED" \
            --depthcrafter_path  "$DEPTHCRAFTER" \
            "${EXTRA_ARGS[@]}"
    fi
    echo ""
fi

# Common args for stage 3 / stage 4-6 to find matching upstream files.
# When DEPTH_MODEL=depthcrafter, these args produce a byte-identical suffix
# to the legacy build_param_suffix output, so cached files are reused.
COMMON_DM_ARGS=(
    --depth_model "$DEPTH_MODEL"
    --dav2_size   "$DAV2_SIZE"
)
if [ -n "$DEPTH_PATH" ]; then
    COMMON_DM_ARGS+=(--depth_path "$DEPTH_PATH")
fi

# ---- Stage 3: Grid + StereoCrafter Stage 2 ----
if [ "$ONLY_STAGE" = "0" ] || [ "$ONLY_STAGE" = "3" ]; then
    echo "=== Stage 3: grid compose + StereoCrafter inpainting ==="
    python stage3_grid_inpaint.py \
        --input_video         "$INPUT" \
        --save_dir            "$SAVE_DIR" \
        --depth_res           "$DEPTH_RES" \
        --max_disp            "$MAX_DISP" \
        --zero_depth          "$ZERO_DEPTH" \
        --scale_factor        "$SCALE_FACTOR" \
        --upscale_method      "$UPSCALE" \
        --tile_num            "$TILE_NUM" \
        --depth_dilate_size   "$DEPTH_DILATE" \
        --full_param_names    "$FULL_NAMES" \
        --pre_trained_path    "$PRE_TRAINED" \
        --stereocrafter_path  "$STEREOCRAFTER" \
        "${COMMON_DM_ARGS[@]}"
    echo ""
fi

# ---- Stage 4-6: Upsample + Fusion + Half-width SBS ----
if [ "$ONLY_STAGE" = "0" ] || [ "$ONLY_STAGE" = "456" ]; then
    echo "=== Stage 4-6: upsample + feather fusion + half-width SBS ==="
    python stage456_fusion_sbs.py \
        --input_video      "$INPUT" \
        --save_dir         "$SAVE_DIR" \
        --depth_res        "$DEPTH_RES" \
        --max_disp         "$MAX_DISP" \
        --zero_depth       "$ZERO_DEPTH" \
        --scale_factor     "$SCALE_FACTOR" \
        --upscale_method   "$UPSCALE" \
        --tile_num         "$TILE_NUM" \
        --depth_dilate_size "$DEPTH_DILATE" \
        --mask_dilate_size      "$DILATE" \
        --blur_ksize       "$BLUR_K" \
        --blur_sigma       "$BLUR_S" \
        --soft_mask_dilate_size "$SD" \
        --debug_fusion     "$DEBUG_FUSION" \
        --color_match      "$COLOR_MATCH" \
        --color_match_method "$CM_METHOD" \
        --debug_color_match "$DEBUG_CM" \
        --boundary_dither   "$DITHER" \
        --dither_amount     "$DITHER_AMOUNT" \
        --dither_pattern    "$DITHER_PATTERN" \
        --dither_region     "$DITHER_REGION" \
        --dither_edge_aware "$DITHER_EDGE_AWARE" \
        --dump_dither_debug "$DUMP_DEBUG" \
        --dither_debug_frame "$DEBUG_FRAME" \
        --full_param_names "$FULL_NAMES" \
        "${COMMON_DM_ARGS[@]}"
    echo ""
fi

echo "[run_hires_fusion] DONE: $INPUT  (depth_model=$DEPTH_MODEL)"
