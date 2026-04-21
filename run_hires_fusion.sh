#!/bin/bash
# =============================================================================
# Hi-res Fusion Inference Wrapper
# =============================================================================
# 4K video -> half-width SBS 3840x2160 via:
#   depth (1920) -> 4K warp -> 1920 inpaint -> 4K fusion -> half-width SBS
#
# Usage:
#   bash run_hires_fusion.sh <input_video> [options]
#
# Options:
#   --save_dir PATH          (default: ./outputs_hires_fusion)
#   --depth_res N            (default: 1920; also 1280, 1024, -1)
#   --max_disp N             (default: 20.0)
#   --tile_num N             (default: 2)
#   --upscale_method NAME    (default: bicubic; also lanczos, bilinear)
#   --dilate_size N          (default: 5)
#   --blur_ksize N           (default: 21)
#   --blur_sigma N           (default: 7.0)
#   --process_length N       (default: -1, all frames)
#
# Examples:
#   bash run_hires_fusion.sh /data/video.mp4
#   bash run_hires_fusion.sh /data/video.mp4 --depth_res 1280 --max_disp 30
# =============================================================================
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <input_video> [--save_dir ...] [--depth_res ...] [--max_disp ...] [--tile_num ...] [--upscale_method ...]"
    exit 1
fi

INPUT="$1"
shift

SAVE_DIR="./outputs_hires_fusion"
DEPTH_RES=1920
MAX_DISP=20.0
TILE_NUM=2
UPSCALE="bicubic"
DILATE=5
BLUR_K=21
BLUR_S=7.0
PROC_LEN=-1

# Model paths (edit if needed)
PRE_TRAINED="./weights/stable-video-diffusion-img2vid-xt-1-1"
DEPTHCRAFTER="./weights/DepthCrafter"
STEREOCRAFTER="./weights/StereoCrafter"

# Parse named flags
while [ $# -gt 0 ]; do
    case "$1" in
        --save_dir)         SAVE_DIR="$2"; shift 2 ;;
        --depth_res)        DEPTH_RES="$2"; shift 2 ;;
        --max_disp)         MAX_DISP="$2"; shift 2 ;;
        --tile_num)         TILE_NUM="$2"; shift 2 ;;
        --upscale_method)   UPSCALE="$2"; shift 2 ;;
        --dilate_size)      DILATE="$2"; shift 2 ;;
        --blur_ksize)       BLUR_K="$2"; shift 2 ;;
        --blur_sigma)       BLUR_S="$2"; shift 2 ;;
        --process_length)   PROC_LEN="$2"; shift 2 ;;
        --pre_trained_path) PRE_TRAINED="$2"; shift 2 ;;
        --depthcrafter_path) DEPTHCRAFTER="$2"; shift 2 ;;
        --stereocrafter_path) STEREOCRAFTER="$2"; shift 2 ;;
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
echo "  feather          = dilate=$DILATE blur=$BLUR_K sigma=$BLUR_S"

python hires_fusion_inference.py \
    --input_video        "$INPUT" \
    --save_dir           "$SAVE_DIR" \
    --depth_res          "$DEPTH_RES" \
    --max_disp           "$MAX_DISP" \
    --tile_num           "$TILE_NUM" \
    --upscale_method     "$UPSCALE" \
    --dilate_size        "$DILATE" \
    --blur_ksize         "$BLUR_K" \
    --blur_sigma         "$BLUR_S" \
    --process_length     "$PROC_LEN" \
    --pre_trained_path   "$PRE_TRAINED" \
    --depthcrafter_path  "$DEPTHCRAFTER" \
    --stereocrafter_path "$STEREOCRAFTER"
