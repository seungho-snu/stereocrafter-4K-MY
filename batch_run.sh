#!/bin/bash
# batch_run.sh - StereoCrafter batch processor (Option 1: simple shell loop)
#
# Usage:
#   bash batch_run.sh <video_or_folder> [output_dir] [tile_num] [max_disp]
#
# Examples:
#   bash batch_run.sh ./source_video                           # folder, defaults
#   bash batch_run.sh ./source_video ./outputs 2               # folder, custom tile
#   bash batch_run.sh ./source_video ./outputs 2 30.0          # folder, stronger IPD
#   bash batch_run.sh ./source_video/camel.mp4 ./outputs 2 30  # single file
#
# Notes:
#   - Runs both Stage 1 (depth splatting) and Stage 2 (inpainting) per video.
#   - Model weights are loaded once per video (simpler, but some overhead).
#     If you have many videos, use batch_inference.py instead.
#   - Non-default tile_num / max_disp are encoded into output filenames,
#     e.g.  camel_md30_tn3_splatting_results.mp4  when tile_num=3 and max_disp=30.
#     Defaults (tile_num=2, max_disp=20.0) produce unsuffixed filenames.
#   - Skips videos whose final *_inpainting_results_sbs.mp4 already exists,
#     so this script is safe to re-run after interruption.

set -e

INPUT="${1:-}"
OUTPUT_DIR="${2:-./outputs}"
TILE_NUM="${3:-2}"
MAX_DISP="${4:-20.0}"

PRE_TRAINED_PATH=./weights/stable-video-diffusion-img2vid-xt-1-1
DEPTHCRAFTER_PATH=./weights/DepthCrafter
STEREOCRAFTER_PATH=./weights/StereoCrafter

# Defaults — kept in sync with the Python scripts
DEFAULT_TILE_NUM=2
DEFAULT_MAX_DISP=20.0

if [ -z "$INPUT" ]; then
    echo "Usage: bash batch_run.sh <video_or_folder> [output_dir] [tile_num] [max_disp]"
    exit 1
fi

# ---- Build suffix from non-default parameters ----
# Only append to filenames when the user changed a value, to keep defaults clean.
SUFFIX=""
# max_disp: compare as floats via awk, round display to an int when possible
if awk "BEGIN{exit !($MAX_DISP != $DEFAULT_MAX_DISP)}"; then
    # Strip trailing .0 for readability: 30.0 -> 30, 22.5 -> 22.5
    md_display=$(awk -v v="$MAX_DISP" 'BEGIN{
        if (v == int(v)) printf("%d", v); else printf("%g", v)
    }')
    SUFFIX="${SUFFIX}_md${md_display}"
fi
if [ "$TILE_NUM" != "$DEFAULT_TILE_NUM" ]; then
    SUFFIX="${SUFFIX}_tn${TILE_NUM}"
fi

mkdir -p "$OUTPUT_DIR"

# ---- Collect video list ----
videos=()
if [ -d "$INPUT" ]; then
    shopt -s nullglob nocaseglob
    for ext in mp4 mov avi mkv webm; do
        for f in "$INPUT"/*."$ext"; do
            videos+=("$f")
        done
    done
    shopt -u nullglob nocaseglob
elif [ -f "$INPUT" ]; then
    videos=("$INPUT")
else
    echo "[ERROR] '$INPUT' is neither a file nor a directory."
    exit 1
fi

if [ "${#videos[@]}" -eq 0 ]; then
    echo "[ERROR] No videos found in '$INPUT'."
    exit 1
fi

echo "================================================================"
echo "StereoCrafter batch"
echo "  input      : $INPUT"
echo "  output_dir : $OUTPUT_DIR"
echo "  tile_num   : $TILE_NUM"
echo "  max_disp   : $MAX_DISP"
echo "  suffix     : ${SUFFIX:-<none, defaults>}"
echo "  videos     : ${#videos[@]}"
echo "================================================================"

# ---- Loop ----
idx=0
for video in "${videos[@]}"; do
    idx=$((idx + 1))
    name=$(basename "$video")
    name="${name%.*}"
    # Encode non-default params into stem so Stage 2 filenames follow automatically
    out_stem="${name}${SUFFIX}"

    splatting_out="$OUTPUT_DIR/${out_stem}_splatting_results.mp4"
    final_sbs="$OUTPUT_DIR/${out_stem}_inpainting_results_sbs.mp4"

    echo ""
    echo "---------- [$idx/${#videos[@]}] $(date '+%Y-%m-%d %H:%M:%S') $name ----------"

    if [ -f "$final_sbs" ]; then
        echo "[SKIP] final sbs already exists: $final_sbs"
        continue
    fi

    # Stage 1: depth splatting
    if [ -f "$splatting_out" ]; then
        echo "[STAGE1 SKIP] splatting result exists: $splatting_out"
    else
        echo "[STAGE1] depth splatting (max_disp=$MAX_DISP) -> $splatting_out"
        python depth_splatting_inference.py \
            --pre_trained_path  "$PRE_TRAINED_PATH" \
            --unet_path         "$DEPTHCRAFTER_PATH" \
            --input_video_path  "$video" \
            --output_video_path "$splatting_out" \
            --max_disp          "$MAX_DISP"
    fi

    # Stage 2: inpainting
    echo "[STAGE2] inpainting (tile_num=$TILE_NUM) -> $final_sbs"
    python inpainting_inference.py \
        --pre_trained_path "$PRE_TRAINED_PATH" \
        --unet_path        "$STEREOCRAFTER_PATH" \
        --input_video_path "$splatting_out" \
        --save_dir         "$OUTPUT_DIR" \
        --tile_num         "$TILE_NUM"
done

echo ""
echo "================================================================"
echo "All done. Results in: $OUTPUT_DIR"
echo "================================================================"
