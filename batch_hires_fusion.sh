#!/bin/bash
# =============================================================================
# Hi-res Fusion - Batch Wrapper
# =============================================================================
# Process every video in a folder through the hi-res fusion pipeline.
#
# Strategy (default = per_video):
#   Process each video fully (stage 1-2 -> stage 3 -> stage 4-6) before
#   moving to the next video. This way you get final SBS output for
#   video A as soon as it finishes, without waiting for B and C to
#   complete their earlier stages.
#
#     Video A: stage12 -> (process exits, GPU released)
#              stage3  -> (process exits)
#              stage456
#              -> final SBS ready, move on
#     Video B: stage12 -> stage3 -> stage456
#     Video C: ...
#
#   Alternative: --per_video false runs stage-grouped (all videos
#   through stage 1-2, then all through stage 3, then all through
#   stage 4-6). Slightly more predictable GPU peak usage for very
#   large batches, but you don't see the first final result until
#   the whole batch is nearly done.
#
#   In both modes, every stage is an independent Python process, so
#   CUDA contexts are always cleanly torn down between steps.
#
# Usage:
#   bash batch_hires_fusion.sh <input_folder> [options]
#
# Options:
#   same as run_hires_fusion.sh (all options are forwarded), plus:
#     --per_video BOOL        (true = each video full pipeline then next,
#                               false = all videos stage 1-2 -> all stage 3 -> all stage 4-6;
#                               default: true)
#     --stop_on_error BOOL    (false = keep going, log failures; default: false)
#
#   This includes the depth-model dispatch flags --depth_model, --dav2_size,
#   --dav2_backend, --dav2_checkpoint, --dav2_input_size, --depth_path,
#   --invert_depth, --temporal_sigma. They behave identically to their
#   single-video counterparts in run_hires_fusion.sh.
# =============================================================================
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <input_folder> [options]"
    echo "See --help in run_hires_fusion.sh for full option list."
    exit 1
fi

INPUT_FOLDER="$1"; shift

if [ ! -d "$INPUT_FOLDER" ]; then
    echo "[ERROR] not a folder: $INPUT_FOLDER"
    exit 1
fi

SAVE_DIR="./outputs_hires_fusion"
DEPTH_RES=1920
MAX_DISP=20.0
ZERO_DEPTH=0.0
SCALE_FACTOR=1.0
TILE_NUM=2
UPSCALE="bicubic"
DILATE=5
BLUR_K=21
BLUR_S=7.0
DEPTH_DILATE=0
DEBUG_DILATION=False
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
FULL_NAMES=False
PROC_LEN=-1
PER_VIDEO="true"
STOP_ON_ERR="false"

# ---- depth-model dispatch (forwarded to run_hires_fusion.sh) ----
DEPTH_MODEL="depthcrafter"
DAV2_SIZE="large"
DAV2_BACKEND="native"
DAV2_CHECKPOINT=""
DAV2_INPUT_SIZE=1078
DEPTH_PATH=""
INVERT_DEPTH=False
TEMPORAL_SIGMA=0.0

PRE_TRAINED="./weights/stable-video-diffusion-img2vid-xt-1-1"
DEPTHCRAFTER="./weights/DepthCrafter"
STEREOCRAFTER="./weights/StereoCrafter"

while [ $# -gt 0 ]; do
    case "$1" in
        --save_dir)            SAVE_DIR="$2"; shift 2 ;;
        --depth_res)           DEPTH_RES="$2"; shift 2 ;;
        --max_disp)            MAX_DISP="$2"; shift 2 ;;
        --zero_depth)          ZERO_DEPTH="$2"; shift 2 ;;
        --scale_factor)        SCALE_FACTOR="$2"; shift 2 ;;
        --tile_num)            TILE_NUM="$2"; shift 2 ;;
        --upscale_method)      UPSCALE="$2"; shift 2 ;;
        --mask_dilate_size)         DILATE="$2"; shift 2 ;;
        --blur_ksize)          BLUR_K="$2"; shift 2 ;;
        --blur_sigma)          BLUR_S="$2"; shift 2 ;;
        --depth_dilate_size)   DEPTH_DILATE="$2"; shift 2 ;;
        --debug_dilation)      DEBUG_DILATION="$2"; shift 2 ;;
        --soft_mask_dilate_size) SD="$2"; shift 2 ;;
        --debug_fusion)        DEBUG_FUSION="$2"; shift 2 ;;
        --color_match)         COLOR_MATCH="$2"; shift 2 ;;
        --color_match_method)  CM_METHOD="$2"; shift 2 ;;
        --debug_color_match)   DEBUG_CM="$2"; shift 2 ;;
        --boundary_dither)     DITHER="$2"; shift 2 ;;
        --dither_amount)       DITHER_AMOUNT="$2"; shift 2 ;;
        --dither_pattern)      DITHER_PATTERN="$2"; shift 2 ;;
        --dither_region)       DITHER_REGION="$2"; shift 2 ;;
        --dither_edge_aware)   DITHER_EDGE_AWARE="$2"; shift 2 ;;
        --dump_dither_debug)   DUMP_DEBUG="$2"; shift 2 ;;
        --dither_debug_frame)  DEBUG_FRAME="$2"; shift 2 ;;
        --full_param_names)    FULL_NAMES="$2"; shift 2 ;;
        --process_length)      PROC_LEN="$2"; shift 2 ;;
        --per_video)           PER_VIDEO="$2"; shift 2 ;;
        --stop_on_error)       STOP_ON_ERR="$2"; shift 2 ;;
        --pre_trained_path)    PRE_TRAINED="$2"; shift 2 ;;
        --depthcrafter_path)   DEPTHCRAFTER="$2"; shift 2 ;;
        --stereocrafter_path)  STEREOCRAFTER="$2"; shift 2 ;;
        # ---- depth-model dispatch ----
        --depth_model)         DEPTH_MODEL="$2"; shift 2 ;;
        --dav2_size)           DAV2_SIZE="$2"; shift 2 ;;
        --dav2_backend)        DAV2_BACKEND="$2"; shift 2 ;;
        --dav2_checkpoint)     DAV2_CHECKPOINT="$2"; shift 2 ;;
        --dav2_input_size)     DAV2_INPUT_SIZE="$2"; shift 2 ;;
        --depth_path)          DEPTH_PATH="$2"; shift 2 ;;
        --invert_depth)        INVERT_DEPTH="$2"; shift 2 ;;
        --temporal_sigma)      TEMPORAL_SIGMA="$2"; shift 2 ;;
        *) echo "[ERROR] unknown option: $1"; exit 1 ;;
    esac
done

# Collect video list using Python helper (respects same ext set)
mapfile -t VIDEOS < <(python -c "
from hires_utils import list_videos_in_folder
for p in list_videos_in_folder('$INPUT_FOLDER'):
    print(p)
")

N=${#VIDEOS[@]}
if [ "$N" -eq 0 ]; then
    echo "[ERROR] no videos found in $INPUT_FOLDER" >&2
    echo "        Expected files with extensions: .mp4 .mov .avi .mkv .m4v .webm" >&2
    echo "        Are videos in a subdirectory? batch_hires_fusion.sh is non-recursive." >&2
    exit 1
fi

# Sanity check every video path before we start hours of GPU work. Catches
# weird cases (broken symlinks, dirs masquerading as videos, encoding glitches
# in filenames) before decord crashes mid-batch with a low-level error.
for v in "${VIDEOS[@]}"; do
    if [ ! -f "$v" ]; then
        echo "[ERROR] video list contains a non-file entry: $v" >&2
        echo "        This is unexpected -- list_videos_in_folder should have filtered it." >&2
        exit 1
    fi
done

echo "batch_hires_fusion:"
echo "  folder           = $INPUT_FOLDER"
echo "  videos           = $N"
echo "  save_dir         = $SAVE_DIR"
echo "  depth_res        = $DEPTH_RES"
echo "  max_disp         = $MAX_DISP"
echo "  zero_depth       = $ZERO_DEPTH"
echo "  scale_factor     = $SCALE_FACTOR"
echo "  tile_num         = $TILE_NUM"
echo "  upscale_method   = $UPSCALE"
echo "  feather          = dilate=$DILATE, blur=$BLUR_K, sigma=$BLUR_S"
echo "  depth_dilate     = $DEPTH_DILATE  (debug=$DEBUG_DILATION)"
echo "  soft_mask_dilate = $SD  (debug=$DEBUG_FUSION)"
echo "  color_match      = $COLOR_MATCH (method=$CM_METHOD, debug=$DEBUG_CM)"
echo "  boundary_dither  = $DITHER (amount=$DITHER_AMOUNT, pattern=$DITHER_PATTERN, region=$DITHER_REGION, edge_aware=$DITHER_EDGE_AWARE)"
echo "  dither_debug     = $DUMP_DEBUG (frame=$DEBUG_FRAME)"
echo "  full_param_names = $FULL_NAMES"
echo "  depth_model      = $DEPTH_MODEL"
case "$DEPTH_MODEL" in
    dav2)
        echo "    dav2_size       = $DAV2_SIZE"
        echo "    dav2_backend    = $DAV2_BACKEND"
        echo "    dav2_input_size = $DAV2_INPUT_SIZE  (short side)"
        echo "    temporal_sigma  = $TEMPORAL_SIGMA"
        ;;
    external)
        echo "    depth_path      = $DEPTH_PATH"
        echo "    invert_depth    = $INVERT_DEPTH"
        echo "    temporal_sigma  = $TEMPORAL_SIGMA"
        ;;
esac
echo "  per_video        = $PER_VIDEO"
echo "  stop_on_error    = $STOP_ON_ERR"
echo ""
echo "Video list:"
for v in "${VIDEOS[@]}"; do echo "  - $v"; done
echo ""

declare -a SUCCESS_LIST
declare -a FAIL_LIST

# Build the common arg list once -- reused by both per_video and stage-grouped paths.
# Optional args (dav2_checkpoint, depth_path) only included when non-empty so
# run_hires_fusion.sh's empty-string guards work correctly.
build_common_args () {
    COMMON_ARGS=(
        --save_dir            "$SAVE_DIR"
        --depth_res           "$DEPTH_RES"
        --max_disp            "$MAX_DISP"
        --zero_depth          "$ZERO_DEPTH"
        --scale_factor        "$SCALE_FACTOR"
        --tile_num            "$TILE_NUM"
        --upscale_method      "$UPSCALE"
        --mask_dilate_size    "$DILATE"
        --blur_ksize          "$BLUR_K"
        --blur_sigma          "$BLUR_S"
        --depth_dilate_size   "$DEPTH_DILATE"
        --debug_dilation      "$DEBUG_DILATION"
        --soft_mask_dilate_size "$SD"
        --debug_fusion        "$DEBUG_FUSION"
        --color_match         "$COLOR_MATCH"
        --color_match_method  "$CM_METHOD"
        --debug_color_match   "$DEBUG_CM"
        --boundary_dither     "$DITHER"
        --dither_amount       "$DITHER_AMOUNT"
        --dither_pattern      "$DITHER_PATTERN"
        --dither_region       "$DITHER_REGION"
        --dither_edge_aware   "$DITHER_EDGE_AWARE"
        --dump_dither_debug   "$DUMP_DEBUG"
        --dither_debug_frame  "$DEBUG_FRAME"
        --full_param_names    "$FULL_NAMES"
        --process_length      "$PROC_LEN"
        --pre_trained_path    "$PRE_TRAINED"
        --depthcrafter_path   "$DEPTHCRAFTER"
        --stereocrafter_path  "$STEREOCRAFTER"
        # depth-model dispatch
        --depth_model         "$DEPTH_MODEL"
        --dav2_size           "$DAV2_SIZE"
        --dav2_backend        "$DAV2_BACKEND"
        --dav2_input_size     "$DAV2_INPUT_SIZE"
        --invert_depth        "$INVERT_DEPTH"
        --temporal_sigma      "$TEMPORAL_SIGMA"
    )
    if [ -n "$DAV2_CHECKPOINT" ]; then
        COMMON_ARGS+=(--dav2_checkpoint "$DAV2_CHECKPOINT")
    fi
    if [ -n "$DEPTH_PATH" ]; then
        COMMON_ARGS+=(--depth_path "$DEPTH_PATH")
    fi
}
build_common_args

run_one_stage () {
    # Args: <stage_tag> <video_path> <only_stage_value>
    local TAG="$1"; local VID="$2"; local STAGE="$3"
    echo "--- [$TAG] $VID ---"
    set +e
    bash run_hires_fusion.sh "$VID" "${COMMON_ARGS[@]}" --only_stage "$STAGE"
    local rc=$?
    set -e
    if [ $rc -ne 0 ]; then
        echo "[FAIL] $TAG on $VID (rc=$rc)"
        FAIL_LIST+=("$TAG:$VID")
        if [ "$STOP_ON_ERR" = "true" ]; then
            echo "stop_on_error=true, aborting."
            exit $rc
        fi
    fi
    return $rc
}

if [ "$PER_VIDEO" = "true" ]; then
    # ---- Strategy A (default): full pipeline per video ----
    batch_start=$(date +%s)
    idx=0
    for v in "${VIDEOS[@]}"; do
        idx=$((idx + 1))
        video_start=$(date +%s)
        echo ""
        echo "============================================================"
        echo "  [$idx/$N]  VIDEO: $v"
        echo "============================================================"
        set +e
        bash run_hires_fusion.sh "$v" "${COMMON_ARGS[@]}"
        rc=$?
        set -e
        elapsed=$(( $(date +%s) - video_start ))
        if [ $rc -eq 0 ]; then
            SUCCESS_LIST+=("$v")
            echo "[$idx/$N] DONE in ${elapsed}s: $v"
        else
            FAIL_LIST+=("$v")
            echo "[$idx/$N] FAIL (rc=$rc, ${elapsed}s): $v"
            if [ "$STOP_ON_ERR" = "true" ]; then
                echo "stop_on_error=true, aborting after ${idx}/${N}."
                exit $rc
            fi
        fi
        total_elapsed=$(( $(date +%s) - batch_start ))
        remaining=$(( N - idx ))
        if [ $idx -gt 0 ] && [ $remaining -gt 0 ]; then
            avg=$(( total_elapsed / idx ))
            eta=$(( avg * remaining ))
            eta_min=$(( eta / 60 ))
            echo "[progress] ${idx}/${N} done, elapsed ${total_elapsed}s, est. remaining ~${eta_min}min"
        fi
    done
else
    # ---- Strategy B: stage-grouped (opt-in with --per_video false) ----
    echo "============================================================"
    echo "  PASS 1/3: Stage 1-2 (DepthCrafter + 4K splat) for all videos"
    echo "============================================================"
    for v in "${VIDEOS[@]}"; do
        run_one_stage "stage12" "$v" "12" || true
    done

    echo ""
    echo "============================================================"
    echo "  PASS 2/3: Stage 3 (grid + StereoCrafter inpaint) for all videos"
    echo "============================================================"
    for v in "${VIDEOS[@]}"; do
        run_one_stage "stage3" "$v" "3" || true
    done

    echo ""
    echo "============================================================"
    echo "  PASS 3/3: Stage 4-6 (upsample + fusion + SBS) for all videos"
    echo "============================================================"
    for v in "${VIDEOS[@]}"; do
        run_one_stage "stage456" "$v" "456" || true
    done

    # Determine per-video success by final file presence
    for v in "${VIDEOS[@]}"; do
        stem=$(basename "$v"); stem="${stem%.*}"
        # Build suffix same way as Python builds it. For simplicity, just check
        # any final_sbs_halfwidth*.mp4 exists for this stem.
        if ls "$SAVE_DIR/${stem}_final_sbs_halfwidth"*.mp4 > /dev/null 2>&1; then
            SUCCESS_LIST+=("$v")
        else
            # already listed in FAIL_LIST if any stage failed; dedupe at print time
            FAIL_LIST+=("$v")
        fi
    done
fi

# ---- Summary ----
echo ""
echo "============================================================"
echo "  BATCH SUMMARY"
echo "============================================================"
echo "successes: ${#SUCCESS_LIST[@]}"
for v in "${SUCCESS_LIST[@]}"; do echo "  OK   $v"; done
# dedupe fail list
if [ "${#FAIL_LIST[@]}" -gt 0 ]; then
    echo "failures:"
    # sort + unique
    printf '%s\n' "${FAIL_LIST[@]}" | sort -u | while read f; do echo "  FAIL $f"; done
fi
echo ""
echo "[batch_hires_fusion] DONE"
