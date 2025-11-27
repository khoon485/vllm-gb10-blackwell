# vLLM GB10 빌드 가이드

**GPU**: GB10 (SM 12.1) | **시스템**: DGX Spark UMA | **CUDA**: 13.0+

---

## 빌드

```bash
cd /shared/Qwenomni/vllm
./build_vllm_gb10.sh          # MAX_JOBS=16 (기본, 증분 빌드)
./build_vllm_gb10.sh 20       # MAX_JOBS=20 지정 (권장)
# ./build_vllm_gb10.sh --clean  # ❌ 사용 금지! (빌드 캐시 무시 - 시간 낭비)
```

**시간**:
- Clean build (처음부터): **30-45분** (335개 타겟 전체)
- 증분 빌드 (CMakeLists.txt만 수정): **5-10분** (변경된 파일만)

---

## ⚠️ 중요: 증분 빌드 활용 (시간 절약!)

### 빌드 캐시 보존 원칙
- **절대 `build/` 디렉토리를 삭제하지 마세요!**
- **절대 `rm -rf build` 명령을 실행하지 마세요!**
- **절대 `--clean` 옵션을 사용하지 마세요!**
- `build/` 디렉토리에 컴파일된 `.o` 파일들이 저장되어 재사용됩니다
- CMake가 자동으로 변경된 파일만 재컴파일합니다

### 빌드 캐시를 삭제해야 하는 경우 (거의 없음!)
1. 빌드가 이상하게 동작할 때 (매우 드뭄)
2. CMake 캐시 손상 의심 (거의 발생 안 함)
3. 의존성 라이브러리 버전 변경 시

### 증분 빌드 방법 (권장!)
```bash
# CMakeLists.txt 수정 후
./build_vllm_gb10.sh 20        # --clean 없이 실행!

# 결과: 변경된 파일만 재컴파일 (5-10분)
# - 전체 335개 중 315개는 재사용
# - Marlin 관련 20개만 재컴파일
```

### 빌드 시간 비교
- **Clean build**: 30-45분 (전체 335개 파일)
- **증분 빌드**: 5-10분 (변경된 20개만)
- **시간 절약**: 25-35분! ⚡

**예시:**
```bash
# 1차 빌드 (최초, 30-45분)
./build_vllm_gb10.sh 20

# CMakeLists.txt 수정 (Marlin 추가)
vim CMakeLists.txt

# 2차 빌드 (증분, 5-10분) - 그냥 다시 실행!
./build_vllm_gb10.sh 20

# ❌ 잘못된 방법 (30-45분 낭비!)
# ./build_vllm_gb10.sh 20 --clean
# rm -rf build && ./build_vllm_gb10.sh 20
```

---

## 문제와 해결

### 1. Flash Attention: Ampere로 빌드됨
**원인**: `cuda_archs_loose_intersection`이 12.x와 8.0 매칭 안 됨
**해결**: Blackwell 감지 시 12.0;12.1+PTX 사용
```cmake
if ("${CUDA_ARCHS}" MATCHES "12\\.[0-9]+")
    cuda_archs_loose_intersection(FA2_ARCHS "12.0;12.1+PTX" "${CUDA_ARCHS}")
else()
    cuda_archs_loose_intersection(FA2_ARCHS "8.0+PTX" "${CUDA_ARCHS}")
endif()
```

### 2. Blackwell 커널 빌드 안 됨
**원인**: CMakeLists.txt에 12.0/12.0a 없음
**해결**: CUDA_SUPPORTED_ARCHS에 추가 + 12.1 빌드 시 12.0/12.0a 자동 추가
```cmake
set(CUDA_SUPPORTED_ARCHS "7.0;...;12.0;12.0a;12.1;12.1a")

if ("12.1" IN_LIST CUDA_ARCHS OR "12.1a" IN_LIST CUDA_ARCHS)
  list(APPEND CUDA_ARCHS "12.0")
  list(APPEND CUDA_ARCHS "12.0a")
endif()
```

### 3. OOM (Exit 137)
**원인**: DGX Spark UMA에서 nvidia-smi 미지원 → NVML API가 메모리 상한 반환 안 함 → 빌드 시스템이 과도한 병렬화
**해결**: NVML Shim으로 `/proc/meminfo` 읽도록 후킹
```bash
env NVML_FORCE_UMA=1 \
    LD_PRELOAD=/shared/Qwenomni/libnvml_uma_shim.so \
    TORCH_CUDA_ARCH_LIST="12.1" \
    MAX_JOBS=16 \
    pip install -e . --no-build-isolation -v
```
빌드 스크립트가 자동 적용.

### 4. Marlin 링커 에러 (335/335 컴파일 후)
**증상**: 빌드 335/335 완료 후 링크 단계에서 실패
```
undefined reference to `marlin::Marlin<...>`
undefined reference to `marlin_moe_wna16::Marlin<...>`
```

**진단 과정**:
1. CMakeLists.txt에서 MARLIN_ARCHS 확인: "8.0;8.7;9.0;12.0+PTX"만 포함
2. kernel_fp16_ku4.cu 파일 확인: `pipe_stages` 변수가 정의되지 않음
3. `pipe_stages`는 컴파일 시 매크로로 정의되어야 하나 CMakeLists.txt에 없음
4. generate_kernels.py가 `pipe_stages`를 문자열로 생성 (line 109)

**원인**:
- **1차 문제**: Marlin/Marlin MOE 커널이 8.0;8.7;9.0;12.0+PTX만 빌드, 12.0a/12.1/12.1a 템플릿 인스턴스 누락
- **2차 문제**: `pipe_stages` 매크로 미정의 (kernel 파일이 여러 pipe_stages 값으로 컴파일되어야 하나 CMake 로직 없음)

**1차 해결**: CMakeLists.txt 2곳 수정
```cmake
# Line 320: MARLIN_ARCHS
cuda_archs_loose_intersection(MARLIN_ARCHS "8.0;8.7;9.0;12.0;12.0a;12.1;12.1a+PTX" "${CUDA_ARCHS}")

# Line 779: MARLIN_MOE_ARCHS
cuda_archs_loose_intersection(MARLIN_MOE_ARCHS "8.0;8.7;9.0;12.0;12.0a;12.1;12.1a+PTX" "${CUDA_ARCHS}")
```

**2차 문제는 여전히 미해결**: `pipe_stages` 매크로 정의 로직 필요 또는 upstream vLLM 확인 필요

수정 후 패치 업데이트:
```bash
cp /shared/Qwenomni/vllm/CMakeLists.txt /shared/Qwenomni/cmake_patches/vllm_CMakeLists.txt.patched
```

---

## 자동 패치 시스템

**위치**: `/shared/Qwenomni/cmake_patches/`
- `vllm_CMakeLists.txt.patched`
- `flash_attn_CMakeLists.txt.patched`

빌드 스크립트가 매번 자동 적용. Flash Attention은 FetchContent로 리셋되므로 필수.

**패치 업데이트**:
```bash
cp /shared/Qwenomni/vllm/CMakeLists.txt \
   /shared/Qwenomni/cmake_patches/vllm_CMakeLists.txt.patched

cp /shared/Qwenomni/vllm/.deps/vllm-flash-attn-src/CMakeLists.txt \
   /shared/Qwenomni/cmake_patches/flash_attn_CMakeLists.txt.patched
```

---

## 검증

```bash
# 아키텍처 (예상: 12.1a;12.0;12.0a)
grep "CUDA supported target architectures" /tmp/vllm_build_gb10.log

# Flash Attention (예상: 12.1+PTX;12.0)
grep "FA2_ARCHS" /tmp/vllm_build_gb10.log

# Blackwell 커널 (모두 "Building")
grep -a "Building\|Not building" /tmp/vllm_build_gb10.log | \
  grep -a "NVFP4\|CUTLASS MLA\|grouped_mm\|moe_data\|Machete\|Marlin"

# 타겟 개수 (예상: 335개)
grep -oE "\[[0-9]+/[0-9]+\]" /tmp/vllm_build_gb10.log | tail -1
```

**정상**:
- CUDA archs: `12.1a;12.0;12.0a`
- FA2_ARCHS: `12.1+PTX;12.0`
- **Marlin kernels**: `12.0a;12.1;12.0`
- **Marlin MOE kernels**: `12.0a;12.1;12.0`
- NVFP4, CUTLASS MLA, grouped_mm, moe_data, Machete: `Building for archs: 12.0a`
- 타겟: `[335/335]`

**정상 스킵**: `scaled_mm_c3x_sm90`, `sparse_scaled_mm_c3x` (Hopper 전용)

---

## 트러블슈팅

| 증상 | 확인 | 해결 |
|------|------|------|
| Exit 137 (OOM) | 어느 타겟에서 실패? | `./build_vllm_gb10.sh` 사용 (NVML Shim 자동 적용) |
| FA2_ARCHS: 8.0+PTX | `grep FA2_ARCHS` | Flash Attention 패치 확인, clean build |
| Not building NVFP4 등 | `grep "Not building"` | vLLM 패치 확인, clean build |
| Marlin 링커 에러 | `grep "undefined reference.*marlin"` | CMakeLists.txt 320, 779 라인 수정 (위 #4 참조) |
| 335개 미만 타겟 | 빌드 로그 확인 | 패치 재적용 |

**중요**: OOM은 95% NVML Shim 미적용. 수동 빌드 금지.

---

## 아키텍처 변형

- **12.1**: GB10 compute capability
- **12.1a**: GB10 특수 기능
- **12.0**: 기본 Blackwell (대부분의 커널 요구)
- **12.0a**: Blackwell 특수 기능 (NVFP4, MLA 등 요구)

`TORCH_CUDA_ARCH_LIST="12.1"`로 빌드해도 12.0/12.0a 필요.

---

**작성**: 2025-11-26
