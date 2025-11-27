#!/bin/bash
################################################################################
# vLLM GB10 (Blackwell) Build Script
#
# 이 스크립트는 NVIDIA GB10 (compute capability 12.1)에서 vLLM을 빌드합니다.
#
# 사용법:
#   ./build_vllm_gb10.sh                    # 증분 빌드 (MAX_JOBS=16, 권장!)
#   ./build_vllm_gb10.sh 20                 # MAX_JOBS 지정 (권장)
#   ./build_vllm_gb10.sh 20 --clean        # ⚠️ 정말 필요할때만 사용할 것 (캐시 삭제)
#
# 로그 확인:
#   tail -f /tmp/vllm_build_gb10.log        # 실시간 로그 보기
#   grep -i error /tmp/vllm_build_gb10.log  # 에러만 보기
#
# 중요사항:
#   - GB10은 compute capability 12.1이지만 CMake는 12.0으로 normalize합니다
#   - TORCH_CUDA_ARCH_LIST="12.1"로 설정하면 nvcc가 올바르게 compute_121 사용
#   - CMakeLists.txt에서는 12.0과 12.0a를 사용 (이미 수정됨)
################################################################################

set -e  # 에러 발생시 즉시 중단

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 파라미터 처리
MAX_JOBS=${1:-16}
CLEAN_BUILD=false
if [[ "$2" == "--clean" ]] || [[ "$1" == "--clean" ]]; then
    CLEAN_BUILD=true
fi

# 경로 설정
VLLM_DIR="/shared/Qwenomni/vllm"
VENV_PATH="/shared/Qwenomni/venv"
PATCH_DIR="/shared/Qwenomni/cmake_patches"
LOG_FILE="/tmp/vllm_build_gb10.log"
ERROR_LOG="/tmp/vllm_build_gb10_errors.log"

# 헤더 출력
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}vLLM GB10 (Blackwell) Build Script${NC}"
echo -e "${GREEN}========================================${NC}"
echo "Build directory: $VLLM_DIR"
echo "Virtual env: $VENV_PATH"
echo "MAX_JOBS: $MAX_JOBS"
echo "Clean build: $CLEAN_BUILD"
echo "Log file: $LOG_FILE"
echo ""

# vLLM 디렉토리로 이동
cd "$VLLM_DIR" || {
    echo -e "${RED}Error: Cannot cd to $VLLM_DIR${NC}"
    exit 1
}

# Clean build 기능 제거됨 (증분 빌드만 지원)

# venv 활성화
echo -e "${YELLOW}Activating virtual environment...${NC}"
source "$VENV_PATH/bin/activate" || {
    echo -e "${RED}Error: Cannot activate venv at $VENV_PATH${NC}"
    exit 1
}

# CMake 패치 자동 적용
echo -e "${YELLOW}Applying CMake patches for GB10...${NC}"
FLASH_ATTN_SRC="$VLLM_DIR/.deps/vllm-flash-attn-src"

# 1. vLLM 메인 CMakeLists.txt 패치
if [ -f "$PATCH_DIR/vllm_CMakeLists.txt.patched" ]; then
    cp "$PATCH_DIR/vllm_CMakeLists.txt.patched" "$VLLM_DIR/CMakeLists.txt"
    echo -e "${GREEN}  ✓ vLLM CMakeLists.txt patched${NC}"
else
    echo -e "${RED}  ✗ vLLM patch not found: $PATCH_DIR/vllm_CMakeLists.txt.patched${NC}"
    exit 1
fi

# 2. Flash Attention CMakeLists.txt 패치
if [ -d "$FLASH_ATTN_SRC" ]; then
    if [ -f "$PATCH_DIR/flash_attn_CMakeLists.txt.patched" ]; then
        cp "$PATCH_DIR/flash_attn_CMakeLists.txt.patched" "$FLASH_ATTN_SRC/CMakeLists.txt"
        echo -e "${GREEN}  ✓ Flash Attention CMakeLists.txt patched${NC}"
    else
        echo -e "${YELLOW}  ⚠ Flash Attention patch not found (will be applied after FetchContent)${NC}"
    fi
else
    echo -e "${YELLOW}  ⚠ Flash Attention source not found yet (first build - OK)${NC}"
fi

# CUDA 버전 확인
echo -e "${YELLOW}Checking CUDA version...${NC}"
nvcc --version | grep "release" || {
    echo -e "${RED}Error: nvcc not found${NC}"
    exit 1
}

# GPU 확인
echo -e "${YELLOW}Checking GPU...${NC}"
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -1

echo ""
echo -e "${GREEN}Starting build...${NC}"
echo "This will take a while. You can monitor progress with:"
echo "  tail -f $LOG_FILE"
echo ""

# 시작 시간 기록
START_TIME=$(date +%s)

# 빌드 디렉토리 생성 (증분 빌드용)
BUILD_DIR="$VLLM_DIR/build"
mkdir -p "$BUILD_DIR"

# 빌드 실행 (DGX Spark UMA - NVML Shim 사용)
env NVML_FORCE_UMA=1 \
    LD_PRELOAD=/shared/Qwenomni/libnvml_uma_shim.so \
    TORCH_CUDA_ARCH_LIST="12.1" \
    MAX_JOBS=$MAX_JOBS \
    VLLM_BUILD_DIR="$BUILD_DIR" \
    python setup.py build_ext --inplace \
    > "$LOG_FILE" 2>&1

BUILD_EXIT_CODE=$?
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
ELAPSED_MIN=$((ELAPSED / 60))
ELAPSED_SEC=$((ELAPSED % 60))

echo ""
echo -e "${GREEN}========================================${NC}"

# 빌드 결과 확인
if [ $BUILD_EXIT_CODE -eq 0 ]; then
    echo -e "${GREEN}✓ Build completed successfully!${NC}"
    echo -e "Time taken: ${ELAPSED_MIN}m ${ELAPSED_SEC}s"

    # 빌드된 아키텍처 확인
    echo ""
    echo "Checking built kernels for GB10 support..."
    if grep -q "Building.*12.0" "$LOG_FILE"; then
        echo -e "${GREEN}✓ GB10 (12.0/12.1) kernels detected:${NC}"
        grep "Building.*12.0" "$LOG_FILE" | sed 's/^/  /'
    else
        echo -e "${YELLOW}⚠ Warning: No 12.0 kernels found in build log${NC}"
    fi

    echo ""
    echo "Build summary saved to: $LOG_FILE"
    echo ""
    echo -e "${GREEN}You can now test vLLM:${NC}"
    echo "  python -c 'import vllm; print(vllm.__version__)'"

else
    echo -e "${RED}✗ Build failed with exit code $BUILD_EXIT_CODE${NC}"
    echo -e "Time taken: ${ELAPSED_MIN}m ${ELAPSED_SEC}s"
    echo ""
    echo "Extracting errors..."

    # 에러 추출
    grep -iE "error:|Error|ERROR|failed|Failed|FAILED" "$LOG_FILE" > "$ERROR_LOG" 2>/dev/null || true

    if [ -s "$ERROR_LOG" ]; then
        echo -e "${RED}Top errors found:${NC}"
        head -20 "$ERROR_LOG"
        echo ""
        echo "Full error log: $ERROR_LOG"
    else
        echo "No clear error messages found. Check full log: $LOG_FILE"
    fi

    echo ""
    echo "Common issues:"
    echo "  1. Out of memory: Reduce MAX_JOBS (try 8 or 4)"
    echo "  2. CUDA version: Ensure CUDA 13.0+ is installed"
    echo "  3. Disk space: Check available space"
    echo ""
    echo "Last 50 lines of build log:"
    tail -50 "$LOG_FILE"

    exit $BUILD_EXIT_CODE
fi

echo -e "${GREEN}========================================${NC}"
