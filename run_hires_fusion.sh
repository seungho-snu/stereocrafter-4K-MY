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
#   --depth_res N            (default: 1920; try 1280 if OOM)
#   --max_disp N             (default: 20.0)
#   --tile_num N             (default: 2)
#   --upscale_method NAME    (bicubic / lanczos / bilinear)
#   --depth_dilate_size N    (4K depth max-filter kernel; 0 = off, try 5/7/11)
#   --debug_dilation BOOL    (if True AND mask_dilate_size>0, save pre-dilation
#                             depth_vis/warped/mask + 2x3 comparison grid)
#   --mask_dilate_size N          (feather: default 5)
#   --blur_ksize N           (feather: default 21)
#   --blur_sigma N           (feather: default 7.0)
#   --soft_mask_dilate_size N (fusion-weight max-filter, applied AFTER blur;
#                              0 = off, try 11/21/41 at 4K)
#   --debug_fusion BOOL      (if True AND soft_mask_dilate_size>0, save
#                             pre/post weight + fused videos and 2x2 grid)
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

# Defaults
SAVE_DIR="./outputs_hires_fusion"
DEPTH_RES=1920
MAX_DISP=20.0
TILE_NUM=2
UPSCALE="bicubic"
DEPTH_DILATE=0
DEBUG_DILATION=False
DILATE=5
BLUR_K=21
BLUR_S=7.0
SD=0
DEBUG_FUSION=False
FULL_NAMES=False
PROC_LEN=-1
ONLY_STAGE=0

PRE_TRAINED="./weights/stable-video-diffusion-img2vid-xt-1-1"
DEPTHCRAFTER="./weights/DepthCrafter"
STEREOCRAFTER="./weights/StereoCrafter"

while [ $# -gt 0 ]; do
    case "$1" in
        --save_dir)            SAVE_DIR="$2"; shift 2 ;;
        --depth_res)           DEPTH_RES="$2"; shift 2 ;;
        --max_disp)            MAX_DISP="$2"; shift 2 ;;
        --tile_num)            TILE_NUM="$2"; shift 2 ;;
        --upscale_method)      UPSCALE="$2"; shift 2 ;;
        --depth_dilate_size)   DEPTH_DILATE="$2"; shift 2 ;;
        --debug_dilation)      DEBUG_DILATION="$2"; shift 2 ;;
        --mask_dilate_size)         DILATE="$2"; shift 2 ;;
        --blur_ksize)          BLUR_K="$2"; shift 2 ;;
        --blur_sigma)          BLUR_S="$2"; shift 2 ;;
        --soft_mask_dilate_size) SD="$2"; shift 2 ;;
        --debug_fusion)        DEBUG_FUSION="$2"; shift 2 ;;
        --full_param_names)    FULL_NAMES="$2"; shift 2 ;;
        --process_length)      PROC_LEN="$2"; shift 2 ;;
        --only_stage)          ONLY_STAGE="$2"; shift 2 ;;
        --pre_trained_path)    PRE_TRAINED="$2"; shift 2 ;;
        --depthcrafter_path)   DEPTHCRAFTER="$2"; shift 2 ;;
        --stereocrafter_path)  STEREOCRAFTER="$2"; shift 2 ;;
        *) echo "[ERROR] unknown option: $1"; exit 1 ;;
    esac
done

echo "run_hires_fusion:"
echo "  input            = $INPUT"
echo "  save_dir         = $SAVE_DIR"
echo "  depth_res        = $DEPTH_RES"
echo "  max_disp         = $MAX_DISP"
echo "  tile_num         = $TILE_NUM"
echo "  upscale_method   = $UPSCALE"
echo "  depth_dilate     = $DEPTH_DILATE"
echo "  debug_dilation   = $DEBUG_DILATION"
echo "  feather          = dilate=$DILATE, blur=$BLUR_K, sigma=$BLUR_S"
echo "  soft_mask_dilate = $SD"
echo "  debug_fusion     = $DEBUG_FUSION"
echo "  full_param_names = $FULL_NAMES"
echo "  process_length   = $PROC_LEN"
if [ "$ONLY_STAGE" != "0" ]; then
    echo "  only_stage       = $ONLY_STAGE"
fi
echo ""

# ---- Stage 1-2: DepthCrafter + 4K splat ----
if [ "$ONLY_STAGE" = "0" ] || [ "$ONLY_STAGE" = "12" ]; then
    echo "=== Stage 1-2: DepthCrafter + 4K splat ==="
    python stage12_depth_splat.py \
        --input_video        "$INPUT" \
        --save_dir           "$SAVE_DIR" \
        --depth_res          "$DEPTH_RES" \
        --max_disp           "$MAX_DISP" \
        --upscale_method     "$UPSCALE" \
        --tile_num           "$TILE_NUM" \
        --depth_dilate_size  "$DEPTH_DILATE" \
        --debug_dilation     "$DEBUG_DILATION" \
        --full_param_names   "$FULL_NAMES" \
        --process_length     "$PROC_LEN" \
        --pre_trained_path   "$PRE_TRAINED" \
        --depthcrafter_path  "$DEPTHCRAFTER"
    echo ""
fi

# ---- Stage 3: Grid + StereoCrafter Stage 2 ----
if [ "$ONLY_STAGE" = "0" ] || [ "$ONLY_STAGE" = "3" ]; then
    echo "=== Stage 3: grid compose + StereoCrafter inpainting ==="
    python stage3_grid_inpaint.py \
        --input_video         "$INPUT" \
        --save_dir            "$SAVE_DIR" \
        --depth_res           "$DEPTH_RES" \
        --max_disp            "$MAX_DISP" \
        --upscale_method      "$UPSCALE" \
        --tile_num            "$TILE_NUM" \
        --depth_dilate_size   "$DEPTH_DILATE" \
        --full_param_names    "$FULL_NAMES" \
        --pre_trained_path    "$PRE_TRAINED" \
        --stereocrafter_path  "$STEREOCRAFTER"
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
        --upscale_method   "$UPSCALE" \
        --tile_num         "$TILE_NUM" \
        --depth_dilate_size "$DEPTH_DILATE" \
        --mask_dilate_size      "$DILATE" \
        --blur_ksize       "$BLUR_K" \
        --blur_sigma       "$BLUR_S" \
        --soft_mask_dilate_size "$SD" \
        --debug_fusion     "$DEBUG_FUSION" \
        --full_param_names "$FULL_NAMES"
    echo ""
fi

echo "[run_hires_fusion] DONE: $INPUT"
