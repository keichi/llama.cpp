#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wunused-local-typedefs"
#endif

#include "amx.h"
#include "mmq.h"
#include "ggml-impl.h"
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "quants.h"
#include "ggml-quants.h"
#include "vec.h"
#include <cstring>
#include <atomic>
#include <algorithm>
#include <type_traits>
#include <vector>
#include <unordered_map>
#include <mutex>

#if defined(__gnu_linux__)
#include <sys/syscall.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#if (defined(_WIN32) || defined(_WIN64))
#define RESTRICT __restrict
#else
#define RESTRICT __restrict__
#endif

#if (defined(_WIN32) || defined(_WIN64))
#define ALWAYS_INLINE __forceinline
#elif __has_attribute(always_inline) || defined(__GNUC__)
#define ALWAYS_INLINE __attribute__((__always_inline__)) inline
#else
#define ALWAYS_INLINE inline
#endif

#if defined(__AMX_INT8__) && defined(__AVX512VNNI__)

namespace {

// Forced unrolling
template <int n>
struct Unroll {
    template <typename Func, typename... Args>
    ALWAYS_INLINE void operator()(const Func& f, Args... args) const {
        Unroll<n - 1>{}(f, args...);
        f(std::integral_constant<int, n - 1>{}, args...);
    }
};

template <>
struct Unroll<1> {
    template <typename Func, typename... Args>
    ALWAYS_INLINE void operator()(const Func& f, Args... args) const {
        f(std::integral_constant<int, 0>{}, args...);
    }
};

// type traits
template <typename T> struct PackedTypes {};
template <> struct PackedTypes<block_q4_0> { using type = int8_t; };
template <> struct PackedTypes<block_q4_1> { using type = uint8_t; };
template <> struct PackedTypes<block_q8_0> { using type = int8_t; };
template <typename T> using packed_B_type = typename PackedTypes<T>::type;

template <typename T>
struct do_compensate : std::integral_constant<bool,
    std::is_same<T, block_q8_0>::value> {};

template <typename T>
struct do_unpack : std::integral_constant<bool,
    std::is_same<T, block_q4_0>::value ||
    std::is_same<T, block_q4_1>::value> {};

template <typename T>
struct is_type_qkk : std::integral_constant<bool,
    std::is_same<T, block_q4_K>::value ||
    std::is_same<T, block_q5_K>::value ||
    std::is_same<T, block_q6_K>::value ||
    std::is_same<T, block_iq4_xs>::value> {};

#define GGML_DISPATCH_FLOATING_TYPES(TYPE, ...)                                        \
    [&] {                                                                              \
        switch (TYPE) {                                                                \
            case GGML_TYPE_F16: {                                                      \
                using type = ggml_fp16_t;                                              \
                constexpr int blck_size = 16;                                          \
                return __VA_ARGS__();                                                  \
            }                                                                          \
            case GGML_TYPE_BF16: {                                                     \
                using type = ggml_bf16_t;                                              \
                constexpr int blck_size = 32;                                          \
                return __VA_ARGS__();                                                  \
            }                                                                          \
            default:                                                                   \
                fprintf(stderr, "Unsupported floating data type\n");                   \
        }                                                                              \
    }()

#define GGML_DISPATCH_QTYPES(QT, ...)                                                  \
    [&] {                                                                              \
        switch (QT) {                                                                  \
            case GGML_TYPE_Q4_0: {                                                     \
                using type = block_q4_0;                                               \
                using vec_dot_type = block_q8_0;                                       \
                constexpr int blck_size = QK4_0;                                       \
                return __VA_ARGS__();                                                  \
            }                                                                          \
            case GGML_TYPE_Q4_1: {                                                     \
                using type = block_q4_1;                                               \
                using vec_dot_type = block_q8_1;                                       \
                constexpr int blck_size = QK4_1;                                       \
                return __VA_ARGS__();                                                  \
            }                                                                          \
            case GGML_TYPE_Q8_0: {                                                     \
                using type = block_q8_0;                                               \
                using vec_dot_type = block_q8_0;                                       \
                constexpr int blck_size = QK8_0;                                       \
                return __VA_ARGS__();                                                  \
            }                                                                          \
            case GGML_TYPE_Q4_K: {                                                     \
                using type = block_q4_K;                                               \
                using vec_dot_type = block_q8_K;                                       \
                constexpr int blck_size = QK_K;                                        \
                return __VA_ARGS__();                                                  \
            }                                                                          \
            case GGML_TYPE_Q5_K: {                                                     \
                using type = block_q5_K;                                               \
                using vec_dot_type = block_q8_K;                                       \
                constexpr int blck_size = QK_K;                                        \
                return __VA_ARGS__();                                                  \
            }                                                                          \
            case GGML_TYPE_Q6_K: {                                                     \
                using type = block_q6_K;                                               \
                using vec_dot_type = block_q8_K;                                       \
                constexpr int blck_size = QK_K;                                        \
                return __VA_ARGS__();                                                  \
            }                                                                          \
            case GGML_TYPE_IQ4_XS: {                                                   \
                using type = block_iq4_xs;                                             \
                using vec_dot_type = block_q8_K;                                       \
                constexpr int blck_size = QK_K;                                        \
                return __VA_ARGS__();                                                  \
            }                                                                          \
            default:                                                                   \
                fprintf(stderr, "Unsupported quantized data type: %d\n", int(TYPE));   \
        }                                                                              \
    }()

#define GGML_DISPATCH_BOOL(BOOL_V, BOOL_NAME, ...)                                     \
    [&] {                                                                              \
        if (BOOL_V) {                                                                  \
            constexpr bool BOOL_NAME = true;                                           \
            return __VA_ARGS__();                                                      \
        } else {                                                                       \
            constexpr bool BOOL_NAME = false;                                          \
            return __VA_ARGS__();                                                      \
        }                                                                              \
    }()

// define amx tile config data structure
struct tile_config_t{
    uint8_t palette_id = 0;
    uint8_t start_row = 0;
    uint8_t reserved_0[14] = {0};
    uint16_t colsb[16] = {0};
    uint8_t rows[16] = {0};
};

// Notes: amx tile config
//
// Typically, TMUL calculates A and B of size 16 x 64 containing INT8 values,
// and accumulate the result to a 16 x 16 matrix C containing INT32 values,
//
// As many GGUF quantized types as `block_size` of 32, so a 16-16-32 config is used
// instead of the normally used 16-16-64 config.
//
//    Block A: {16, 32}, dtype = int8_t
//    Block B: {16, 32}, dtype = uint8_t/int8_t
//    Block C: {16, 16}, dtype = int32_t
//
// Block B needs to be prepacked to vnni format before feeding into  TMUL:
//    packed_B: from {n, k} to {k/vnni_blk, n, vnni_blck}, viewed in 2d, we get {8, 64}
//
// Therefore, we get tileconfig:
//             A    B    C
//    rows    16    8   16
//    colsb   32   64   16
//
// For tile distribution, follow a 2-2-4 pattern, e.g. A used TMM2-TMM3, B used TMM0-TMM1,
// C used TMM4-TMM7:
//            B TMM0  B TMM1
//    A TMM2  C TMM4  C TMM6
//    A TMM3  C TMM5  C TMM7
//
// Each `amx` kernel handles 4 blocks at a time: 2MB * 2NB, when m < 2 * BLOCK_M, unpack A
// will be needed.
//
// Here another commonly used pattern 1-3-3 is skipped, as it is mostly used when m <=16;
// and the single batch gemm (m=1) has a special fast path with `avx512-vnni`.
//
// ref: https://www.intel.com/content/www/us/en/developer/articles/code-sample/
//    advanced-matrix-extensions-intrinsics-functions.html
//

// tile configuration currently loaded on this thread (shared by the int8 and bf16 kernels)
static thread_local tile_config_t amx_cfg_loaded = {};

inline void ggml_tile_config_init(void) {
    // Tile shapes are process state rather than instruction operands, so a second
    // palette must be able to displace the first. Track what is loaded instead of
    // latching on first use.
    tile_config_t & loaded = amx_cfg_loaded;

    alignas(64) tile_config_t tc = {};
    tc.palette_id = 1;
    tc.start_row = 0;
    tc.rows[0] = 8;   tc.colsb[0] = 64;
    tc.rows[1] = 8;   tc.colsb[1] = 64;
    tc.rows[2] = 16;  tc.colsb[2] = 32;
    tc.rows[3] = 16;  tc.colsb[3] = 32;
    tc.rows[4] = 16;  tc.colsb[4] = 64;
    tc.rows[5] = 16;  tc.colsb[5] = 64;
    tc.rows[6] = 16;  tc.colsb[6] = 64;
    tc.rows[7] = 16;  tc.colsb[7] = 64;

    if (memcmp(&loaded, &tc, sizeof(tc)) == 0) {
        return;
    }

    _tile_loadconfig(&tc);
    loaded = tc;
}

// we need an extra 16 * 4B (TILE_N * int32_t) for each NB/KB block for compensation.
// See the notes `s8s8 igemm compensation in avx512-vnni` for detail.
template <typename TB>
int get_tile_size() {
    int tile_size = TILE_N * sizeof(TB);
    if (do_compensate<TB>::value) {
        tile_size += TILE_N * sizeof(int32_t);
    }
    if (std::is_same<TB, block_q4_K>::value ||
        std::is_same<TB, block_q5_K>::value) {
        tile_size += TILE_N * 4;
    }
    if (std::is_same<TB, block_iq4_xs>::value) {
        tile_size += TILE_N * 2;
    }
    return tile_size;
}

template <typename TB, int BLOCK_K>
int get_row_size(int K) {
    int KB = K / BLOCK_K;
    int row_size = KB * sizeof(TB);
    if (do_compensate<TB>::value) {
        row_size += KB * sizeof(int32_t);
    }
    if (std::is_same<TB, block_q4_K>::value ||
        std::is_same<TB, block_q5_K>::value) {
        row_size += KB * 4;
    }
    if (std::is_same<TB, block_iq4_xs>::value) {
        row_size += KB * 2;
    }
    return row_size;
}

// transpose utils
#define SHUFFLE_EPI32(a, b, mask) \
    _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), mask))
inline void transpose_8x8_32bit(__m256i * v, __m256i * v1) {
    // unpacking and 32-bit elements
    v1[0] = _mm256_unpacklo_epi32(v[0], v[1]);
    v1[1] = _mm256_unpackhi_epi32(v[0], v[1]);
    v1[2] = _mm256_unpacklo_epi32(v[2], v[3]);
    v1[3] = _mm256_unpackhi_epi32(v[2], v[3]);
    v1[4] = _mm256_unpacklo_epi32(v[4], v[5]);
    v1[5] = _mm256_unpackhi_epi32(v[4], v[5]);
    v1[6] = _mm256_unpacklo_epi32(v[6], v[7]);
    v1[7] = _mm256_unpackhi_epi32(v[6], v[7]);

    // shuffling the 32-bit elements
    v[0] = SHUFFLE_EPI32(v1[0], v1[2], 0x44);
    v[1] = SHUFFLE_EPI32(v1[0], v1[2], 0xee);
    v[2] = SHUFFLE_EPI32(v1[4], v1[6], 0x44);
    v[3] = SHUFFLE_EPI32(v1[4], v1[6], 0xee);
    v[4] = SHUFFLE_EPI32(v1[1], v1[3], 0x44);
    v[5] = SHUFFLE_EPI32(v1[1], v1[3], 0xee);
    v[6] = SHUFFLE_EPI32(v1[5], v1[7], 0x44);
    v[7] = SHUFFLE_EPI32(v1[5], v1[7], 0xee);

    // shuffling 128-bit elements
    v1[0] = _mm256_permute2f128_si256(v[2], v[0], 0x02);
    v1[1] = _mm256_permute2f128_si256(v[3], v[1], 0x02);
    v1[2] = _mm256_permute2f128_si256(v[6], v[4], 0x02);
    v1[3] = _mm256_permute2f128_si256(v[7], v[5], 0x02);
    v1[4] = _mm256_permute2f128_si256(v[2], v[0], 0x13);
    v1[5] = _mm256_permute2f128_si256(v[3], v[1], 0x13);
    v1[6] = _mm256_permute2f128_si256(v[6], v[4], 0x13);
    v1[7] = _mm256_permute2f128_si256(v[7], v[5], 0x13);
}

inline void transpose_16x4_32bit(__m512i * r, __m512i * d) {

    static const __m512i index1 = _mm512_set_epi32(
        0x0f, 0x0b, 0x07, 0x03,
        0x0e, 0x0a, 0x06, 0x02,
        0x0d, 0x09, 0x05, 0x01,
        0x0c, 0x08, 0x04, 0x00);

    d[0] = _mm512_permutexvar_epi32(index1, r[0]);
    d[1] = _mm512_permutexvar_epi32(index1, r[1]);
    d[2] = _mm512_permutexvar_epi32(index1, r[2]);
    d[3] = _mm512_permutexvar_epi32(index1, r[3]);

    r[0] = _mm512_shuffle_i32x4(d[0], d[1], 0x44);
    r[1] = _mm512_shuffle_i32x4(d[0], d[1], 0xee);
    r[2] = _mm512_shuffle_i32x4(d[2], d[3], 0x44);
    r[3] = _mm512_shuffle_i32x4(d[2], d[3], 0xee);

    d[0] = _mm512_shuffle_i32x4(r[0], r[2], 0x88);
    d[1] = _mm512_shuffle_i32x4(r[0], r[2], 0xdd);
    d[2] = _mm512_shuffle_i32x4(r[1], r[3], 0x88);
    d[3] = _mm512_shuffle_i32x4(r[1], r[3], 0xdd);
}

inline void transpose_16x16_32bit(__m512i * v) {
    __m512i v1[16];
    v1[0] = _mm512_unpacklo_epi32(v[0], v[1]);
    v1[1] = _mm512_unpackhi_epi32(v[0], v[1]);
    v1[2] = _mm512_unpacklo_epi32(v[2], v[3]);
    v1[3] = _mm512_unpackhi_epi32(v[2], v[3]);
    v1[4] = _mm512_unpacklo_epi32(v[4], v[5]);
    v1[5] = _mm512_unpackhi_epi32(v[4], v[5]);
    v1[6] = _mm512_unpacklo_epi32(v[6], v[7]);
    v1[7] = _mm512_unpackhi_epi32(v[6], v[7]);
    v1[8] = _mm512_unpacklo_epi32(v[8], v[9]);
    v1[9] = _mm512_unpackhi_epi32(v[8], v[9]);
    v1[10] = _mm512_unpacklo_epi32(v[10], v[11]);
    v1[11] = _mm512_unpackhi_epi32(v[10], v[11]);
    v1[12] = _mm512_unpacklo_epi32(v[12], v[13]);
    v1[13] = _mm512_unpackhi_epi32(v[12], v[13]);
    v1[14] = _mm512_unpacklo_epi32(v[14], v[15]);
    v1[15] = _mm512_unpackhi_epi32(v[14], v[15]);

    v[0] = _mm512_unpacklo_epi64(v1[0], v1[2]);
    v[1] = _mm512_unpackhi_epi64(v1[0], v1[2]);
    v[2] = _mm512_unpacklo_epi64(v1[1], v1[3]);
    v[3] = _mm512_unpackhi_epi64(v1[1], v1[3]);
    v[4] = _mm512_unpacklo_epi64(v1[4], v1[6]);
    v[5] = _mm512_unpackhi_epi64(v1[4], v1[6]);
    v[6] = _mm512_unpacklo_epi64(v1[5], v1[7]);
    v[7] = _mm512_unpackhi_epi64(v1[5], v1[7]);
    v[8] = _mm512_unpacklo_epi64(v1[8], v1[10]);
    v[9] = _mm512_unpackhi_epi64(v1[8], v1[10]);
    v[10] = _mm512_unpacklo_epi64(v1[9], v1[11]);
    v[11] = _mm512_unpackhi_epi64(v1[9], v1[11]);
    v[12] = _mm512_unpacklo_epi64(v1[12], v1[14]);
    v[13] = _mm512_unpackhi_epi64(v1[12], v1[14]);
    v[14] = _mm512_unpacklo_epi64(v1[13], v1[15]);
    v[15] = _mm512_unpackhi_epi64(v1[13], v1[15]);

    v1[0] = _mm512_shuffle_i32x4(v[0], v[4], 0x88);
    v1[1] = _mm512_shuffle_i32x4(v[1], v[5], 0x88);
    v1[2] = _mm512_shuffle_i32x4(v[2], v[6], 0x88);
    v1[3] = _mm512_shuffle_i32x4(v[3], v[7], 0x88);
    v1[4] = _mm512_shuffle_i32x4(v[0], v[4], 0xdd);
    v1[5] = _mm512_shuffle_i32x4(v[1], v[5], 0xdd);
    v1[6] = _mm512_shuffle_i32x4(v[2], v[6], 0xdd);
    v1[7] = _mm512_shuffle_i32x4(v[3], v[7], 0xdd);
    v1[8] = _mm512_shuffle_i32x4(v[8], v[12], 0x88);
    v1[9] = _mm512_shuffle_i32x4(v[9], v[13], 0x88);
    v1[10] = _mm512_shuffle_i32x4(v[10], v[14], 0x88);
    v1[11] = _mm512_shuffle_i32x4(v[11], v[15], 0x88);
    v1[12] = _mm512_shuffle_i32x4(v[8], v[12], 0xdd);
    v1[13] = _mm512_shuffle_i32x4(v[9], v[13], 0xdd);
    v1[14] = _mm512_shuffle_i32x4(v[10], v[14], 0xdd);
    v1[15] = _mm512_shuffle_i32x4(v[11], v[15], 0xdd);

    v[0] = _mm512_shuffle_i32x4(v1[0], v1[8], 0x88);
    v[1] = _mm512_shuffle_i32x4(v1[1], v1[9], 0x88);
    v[2] = _mm512_shuffle_i32x4(v1[2], v1[10], 0x88);
    v[3] = _mm512_shuffle_i32x4(v1[3], v1[11], 0x88);
    v[4] = _mm512_shuffle_i32x4(v1[4], v1[12], 0x88);
    v[5] = _mm512_shuffle_i32x4(v1[5], v1[13], 0x88);
    v[6] = _mm512_shuffle_i32x4(v1[6], v1[14], 0x88);
    v[7] = _mm512_shuffle_i32x4(v1[7], v1[15], 0x88);
    v[8] = _mm512_shuffle_i32x4(v1[0], v1[8], 0xdd);
    v[9] = _mm512_shuffle_i32x4(v1[1], v1[9], 0xdd);
    v[10] = _mm512_shuffle_i32x4(v1[2], v1[10], 0xdd);
    v[11] = _mm512_shuffle_i32x4(v1[3], v1[11], 0xdd);
    v[12] = _mm512_shuffle_i32x4(v1[4], v1[12], 0xdd);
    v[13] = _mm512_shuffle_i32x4(v1[5], v1[13], 0xdd);
    v[14] = _mm512_shuffle_i32x4(v1[6], v1[14], 0xdd);
    v[15] = _mm512_shuffle_i32x4(v1[7], v1[15], 0xdd);
}

void quantize_row_q8_K_vnni(const float * RESTRICT x, void * RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    const int KB = k / QK_K;
    constexpr int kVecs = QK_K / 16;

    block_q8_K * y = reinterpret_cast<block_q8_K *>(vy);

    // hold 16 float vecs from x
    __m512  v[kVecs];

    // hold the quants vecs
    __m512i vq[kVecs / 4];

    // hold the packed quants vecs
    __m512i vq_packed[kVecs / 4];

    const __m512 signBit = _mm512_set1_ps(-0.f);

    for (int i = 0; i < KB; ++i) {
        // Compute max(abs(e)) for the block
        __m512 vamax = _mm512_set1_ps(0.f);
        for (int j = 0; j < kVecs; ++j) {
            v[j] = _mm512_loadu_ps(x); x += 16;
            vamax = _mm512_max_ps(vamax, _mm512_andnot_ps(signBit, v[j]));
        }
        const float amax = _mm512_reduce_max_ps(vamax);

        // Quantize these floats
        const float iscale = 127.f / amax;
        y[i].d = GGML_CPU_FP32_TO_FP16(1 / iscale);
        const float id = ( amax != 0.0f ) ? iscale : 0.f;
        const __m512 vscale = _mm512_set1_ps(id);

        // Apply multiplier and round to nearest integer
        for (int j = 0; j < kVecs; ++j) {
            v[j] = _mm512_mul_ps(v[j], vscale);
            v[j] = _mm512_roundscale_ps(v[j], (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }

        // Pack to epi8 vecs
        for (int j = 0; j < kVecs / 4; ++j) {
            __m128i q8_0 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(v[j * 4 + 0]));
            __m128i q8_1 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(v[j * 4 + 1]));
            __m128i q8_2 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(v[j * 4 + 2]));
            __m128i q8_3 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(v[j * 4 + 3]));

            __m256i q8_01 = _mm256_insertf128_si256(_mm256_castsi128_si256(q8_0), (q8_1), 1);
            __m256i q8_23 = _mm256_insertf128_si256(_mm256_castsi128_si256(q8_2), (q8_3), 1);

            vq[j] = _mm512_inserti32x8(_mm512_castsi256_si512(q8_01), q8_23, 1);
            _mm512_storeu_si512((__m512i *)(y[i].qs + j * 64), vq[j]);
        }

        // Compute the bsums with vnni
        transpose_16x4_32bit(vq, vq_packed);

        const __m512i one = _mm512_set1_epi8(1);
        __m512i sum = _mm512_setzero_si512();
        for (int k = 0; k < 4; ++k) {
            sum = _mm512_dpbusd_epi32(sum, one, vq_packed[k]);
        }
        _mm256_storeu_si256((__m256i *)(y[i].bsums), _mm512_cvtepi32_epi16(sum));
    }
}

// quantize A from float to `vec_dot_type`
template <typename T>
inline void from_float(const float * x, char * vy, int64_t k);

template <>
inline void from_float<block_q8_0>(const float * x, char * vy, int64_t k) {
    quantize_row_q8_0(x, (block_q8_0 *)vy, k);
}

template <>
inline void from_float<block_q8_1>(const float * x, char * vy, int64_t k) {
    quantize_row_q8_1(x, (block_q8_1 *)vy, k);
}

template <>
inline void from_float<block_q8_K>(const float * x, char * vy, int64_t k) {
#if 1
    // TODO: this is reference impl!
    quantize_row_q8_K_ref(x, (block_q8_K *)vy, k);
#else
    quantize_row_q8_K_vnni(x, vy, k);
#endif
}

// load A from memory to array when nrows can not fill in whole tile
void unpack_A(int8_t * RESTRICT tile, const block_q8_0 * RESTRICT A, int lda, int nr) {
    assert(nr != TILE_M);
    for (int m = 0; m < nr; ++m) {
        const __m256i v = _mm256_loadu_si256((const __m256i *)(A[m * lda].qs));
        _mm256_storeu_si256((__m256i *)(tile + m * TILE_K), v);
    }
}

void unpack_A(int8_t * RESTRICT tile, const block_q8_1 * RESTRICT A, int lda, int nr) {
    assert(nr != TILE_M);
    for (int m = 0; m < nr; ++m) {
        const __m256i v = _mm256_loadu_si256((const __m256i *)(A[m * lda].qs));
        _mm256_storeu_si256((__m256i *)(tile + m * TILE_K), v);
    }
}

template <typename TB>
void unpack_A(int8_t * RESTRICT tile, const block_q8_K * RESTRICT A, int lda, int k, int nr) {
    assert(nr <= TILE_M);
    for (int m = 0; m < nr; ++m) {
        const __m256i v = _mm256_loadu_si256((const __m256i *)(A[m * lda].qs + k * 32));
        _mm256_storeu_si256((__m256i *)(tile + m * TILE_K), v);
    }
}

template <>
void unpack_A<block_q6_K>(int8_t * RESTRICT tile, const block_q8_K * RESTRICT A, int lda, int k, int nr) {
    assert(nr <= TILE_M);
    // zero padding k from 16 to 32, so that we don't have to re-config amx
    const __m128i zero = _mm_setzero_si128();
    for (int m = 0; m < nr; ++m) {
        const __m128i v = _mm_loadu_si128((const __m128i *)(A[m * lda].qs + k * 16));
        const __m256i r = _mm256_insertf128_si256(_mm256_castsi128_si256(v), zero, 1);
        _mm256_storeu_si256((__m256i *)(tile + m * TILE_K), r);
    }
}

#define MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)
inline __m256i bytes_from_nibbles_32(const uint8_t * rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i *)rsi);
    const __m256i bytes = MM256_SET_M128I(_mm_srli_epi16(tmp, 4), tmp);
    const __m256i lowMask = _mm256_set1_epi8(0xF);
    return _mm256_and_si256(lowMask, bytes);
}

// used for block_q4_K
inline __m512i bytes_from_nibbles_64(const uint8_t * rsi) {
    const __m256i tmp = _mm256_loadu_si256((const __m256i *)rsi);
    const __m256i lowMask = _mm256_set1_epi8(0xF);
    const __m256i q4l = _mm256_and_si256(tmp, lowMask);
    const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(tmp, 4), lowMask);
    return _mm512_inserti32x8(_mm512_castsi256_si512(q4l), q4h, 1);
}

// used for block_q5_K
inline __m512i bytes_from_nibbles_64(const uint8_t * qs, const uint8_t * qh, int k) {
    const __m256i lowMask = _mm256_set1_epi8(0xF);
    __m256i hmask = _mm256_set1_epi8(1);
    hmask = _mm256_slli_epi16(hmask, k);

    const __m256i q5bits = _mm256_loadu_si256((const __m256i *)qs);
    const __m256i hbits = _mm256_loadu_si256((const __m256i *)qh);

    const __m256i q5l_0 = _mm256_and_si256(q5bits, lowMask);
    const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), k + 0), 4);
    const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
    hmask = _mm256_slli_epi16(hmask, 1);

    const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), lowMask);
    const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), k + 1), 4);
    const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);

    return _mm512_inserti32x8(_mm512_castsi256_si512(q5_0), q5_1, 1);
}

// used for block_q6_K
inline void bytes_from_nibbles_128(__m512i& r0, __m512i& r1, const uint8_t * qs, const uint8_t * qh) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m2 = _mm256_set1_epi8(0x3);

    const __m256i q6bits1 = _mm256_loadu_si256((const __m256i *)qs);
    const __m256i q6bits2 = _mm256_loadu_si256((const __m256i *)(qs + 32));
    const __m256i q6bitsH = _mm256_loadu_si256((const __m256i *)qh);

    const __m256i q6h_0 = _mm256_slli_epi16(_mm256_and_si256(                  q6bitsH,     m2), 4);
    const __m256i q6h_1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q6bitsH, 2), m2), 4);
    const __m256i q6h_2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q6bitsH, 4), m2), 4);
    const __m256i q6h_3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q6bitsH, 6), m2), 4);

    const __m256i q6_0 = _mm256_or_si256(_mm256_and_si256(q6bits1, m4), q6h_0);
    const __m256i q6_1 = _mm256_or_si256(_mm256_and_si256(q6bits2, m4), q6h_1);
    const __m256i q6_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q6bits1, 4), m4), q6h_2);
    const __m256i q6_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q6bits2, 4), m4), q6h_3);

    r0 = _mm512_inserti32x8(_mm512_castsi256_si512(q6_0), q6_1, 1);
    r1 = _mm512_inserti32x8(_mm512_castsi256_si512(q6_2), q6_3, 1);
}

inline __m512i packNibbles(__m512i r0, __m512i r1) {
    return _mm512_or_si512(r0, _mm512_slli_epi16(r1, 4));
}

template <typename TB>
inline void pack_qs(void * RESTRICT packed_B, const TB * RESTRICT B, int KB) {
    int8_t tmp[8 * 64];
    __m256i v[8], v2[8];
    for (int n = 0; n < 8; ++n) {
        v[n] = bytes_from_nibbles_32(B[n * KB].qs);
    }
    transpose_8x8_32bit(v, v2);
    for (int n = 0; n < 8; ++n) {
        _mm256_storeu_si256((__m256i *)(tmp + n * 64), v2[n]);
    }
    for (int n = 0; n < 8; ++n) {
        v[n] = bytes_from_nibbles_32(B[(n + 8) * KB].qs);
    }
    transpose_8x8_32bit(v, v2);
    for (int n = 0; n < 8; ++n) {
        _mm256_storeu_si256((__m256i *)(tmp + n * 64 + 32), v2[n]);
    }

    // pack again with 128 to fully utilize vector length
    for (int n = 0; n < 8; n += 2) {
        __m512i r0 = _mm512_loadu_si512((const __m512i *)(tmp + n * 64));
        __m512i r1 = _mm512_loadu_si512((const __m512i *)(tmp + n * 64 + 64));
        __m512i r1r0 = packNibbles(r0, r1);
        _mm512_storeu_si512((__m512i *)((char *)packed_B + n * 32), r1r0);
    }
}

template <>
inline void pack_qs<block_q8_0>(void * RESTRICT packed_B, const block_q8_0 * RESTRICT B, int KB) {
    __m256i v[8], v2[8];
    for (int n = 0; n < 8; ++n) {
        v[n] = _mm256_loadu_si256((const __m256i *)(B[n * KB].qs));
    }
    transpose_8x8_32bit(v, v2);
    for (int n = 0; n < 8; ++n) {
        _mm256_storeu_si256((__m256i *)((char *)packed_B + n * 64), v2[n]);
    }
    for (int n = 0; n < 8; ++n) {
        v[n] = _mm256_loadu_si256((const __m256i *)(B[(n + 8) * KB].qs));
    }
    transpose_8x8_32bit(v, v2);
    for (int n = 0; n < 8; ++n) {
        _mm256_storeu_si256((__m256i *)((char *)packed_B + n * 64 + 32), v2[n]);
    }
}

template <>
inline void pack_qs<block_q4_K>(void * RESTRICT packed_B, const block_q4_K * RESTRICT B, int KB) {
    __m512i v[16];
    // QK_K 256 with 8 groups, handle 2 groups at a time
    char * pb = (char *)packed_B;
    for (int k = 0; k < QK_K / 64; ++k) {
        // pack 2 groups { n, g,  k} to {g, k/4, 4n}
        //          e.g. {16, 2, 32} to {2,   8, 64}
        for (int n = 0; n < TILE_N; ++n) {
            v[n] = bytes_from_nibbles_64(B[n * KB].qs + k * 32);
        }

        transpose_16x16_32bit(v);

        // pack again with 128 to fully utilize vector length
        for (int n = 0; n < TILE_N; n += 2) {
            _mm512_storeu_si512((__m512i *)pb, packNibbles(v[n], v[n + 1]));
            pb += 64;
        }
    }
}

template <>
inline void pack_qs<block_q5_K>(void * RESTRICT packed_B, const block_q5_K * RESTRICT B, int KB) {
    __m512i v[16];
    const __m512i lowMask = _mm512_set1_epi8(0xF);
    // QK_K 256 with 8 groups, handle 2 groups at a time
    char * pb = (char *)packed_B;
    char * ph = (char *)packed_B + (QK_K / 2) * TILE_N;
    for (int k = 0; k < QK_K / 64; ++k) {
        // pack 2 groups { n, g,  k} to {g, k/4, 4n}
        //          e.g. {16, 2, 32} to {2,   8, 64}
        for (int n = 0; n < TILE_N; ++n) {
            v[n] = bytes_from_nibbles_64(B[n * KB].qs + k * 32, B[n * KB].qh, /* group */2 * k);
        }

        transpose_16x16_32bit(v);

        // 1. pack lower 4bits with 2 groups
        for (int n = 0; n < TILE_N; n += 2) {
            // get lower 4 bits
            const __m512i r0 = _mm512_and_si512(v[n], lowMask);
            const __m512i r1 = _mm512_and_si512(v[n + 1], lowMask);
            _mm512_storeu_si512((__m512i *)pb, packNibbles(r0, r1)); pb += 64;
        }

        // 2. pack higher 1bit with 2 groups
        const __m512i hmask = _mm512_set1_epi8(0x10);
        for (int g = 0; g < 2; ++g) {
            __m512i hbits = _mm512_setzero_si512();
            hbits = _mm512_add_epi8(hbits, _mm512_srli_epi16(_mm512_and_si512(v[g * 8 + 0], hmask), 4));
            hbits = _mm512_add_epi8(hbits, _mm512_srli_epi16(_mm512_and_si512(v[g * 8 + 1], hmask), 3));
            hbits = _mm512_add_epi8(hbits, _mm512_srli_epi16(_mm512_and_si512(v[g * 8 + 2], hmask), 2));
            hbits = _mm512_add_epi8(hbits, _mm512_srli_epi16(_mm512_and_si512(v[g * 8 + 3], hmask), 1));
            hbits = _mm512_add_epi8(hbits,                   _mm512_and_si512(v[g * 8 + 4], hmask)    );
            hbits = _mm512_add_epi8(hbits, _mm512_slli_epi16(_mm512_and_si512(v[g * 8 + 5], hmask), 1));
            hbits = _mm512_add_epi8(hbits, _mm512_slli_epi16(_mm512_and_si512(v[g * 8 + 6], hmask), 2));
            hbits = _mm512_add_epi8(hbits, _mm512_slli_epi16(_mm512_and_si512(v[g * 8 + 7], hmask), 3));
            _mm512_storeu_si512((__m512i *)ph, hbits); ph += 64;
        }
    }
}

template <>
inline void pack_qs<block_q6_K>(void * RESTRICT packed_B, const block_q6_K * RESTRICT B, int KB) {
    __m512i v[32];
    const __m512i lowMask = _mm512_set1_epi8(0xF);
    // QK_K 256 with 8 groups, handle 4 groups at a time
    char * pb = (char *)packed_B;
    char * ph = (char *)packed_B + (QK_K / 2) * TILE_N;
    for (int k = 0; k < QK_K / 128; ++k) {
        for (int n = 0; n < TILE_N; ++n) {
            bytes_from_nibbles_128(v[n], v[n + 16], B[n * KB].ql + k * 64, B[n * KB].qh + k * 32);
        }

        // top half: group 0,1 or 4,5; bottom half: group 2,3 or 6,7
        transpose_16x16_32bit(v);
        transpose_16x16_32bit(v + 16);

        // 1. pack lower 4bits with 4 groups
        for (int n = 0; n < 32; n += 2) {
            const __m512i r0 = _mm512_and_si512(v[n], lowMask);
            const __m512i r1 = _mm512_and_si512(v[n + 1], lowMask);
            _mm512_storeu_si512((__m512i *)pb, packNibbles(r0, r1)); pb += 64;
        }

        // 2. pack higher 2bit with 4 groups
        const __m512i hmask = _mm512_set1_epi8(0x30);
        for (int g = 0; g < 8; ++g) {
            __m512i hbits = _mm512_setzero_si512();
            hbits = _mm512_add_epi8(hbits, _mm512_srli_epi16(_mm512_and_si512(v[g * 4 + 0], hmask), 4));
            hbits = _mm512_add_epi8(hbits, _mm512_srli_epi16(_mm512_and_si512(v[g * 4 + 1], hmask), 2));
            hbits = _mm512_add_epi8(hbits,                   _mm512_and_si512(v[g * 4 + 2], hmask)    );
            hbits = _mm512_add_epi8(hbits, _mm512_slli_epi16(_mm512_and_si512(v[g * 4 + 3], hmask), 2));
            _mm512_storeu_si512((__m512i *)ph, hbits); ph += 64;
        }
    }
}

template <>
inline void pack_qs<block_iq4_xs>(void * RESTRICT packed_B, const block_iq4_xs * RESTRICT B, int KB) {
    __m512i v[16];
    char * pb = (char *)packed_B;
    for (int k = 0; k < QK_K / 64; ++k) {
        for (int n = 0; n < TILE_N; ++n) {
            __m256i r0 = bytes_from_nibbles_32(B[n * KB].qs + k * 32 +  0);
            __m256i r1 = bytes_from_nibbles_32(B[n * KB].qs + k * 32 + 16);
            v[n] = _mm512_inserti32x8(_mm512_castsi256_si512(r0), r1, 1);
        }

        transpose_16x16_32bit(v);

        // pack again with 128 to fully utilize vector length
        for (int n = 0; n < TILE_N; n += 2) {
            _mm512_storeu_si512((__m512i *)pb, packNibbles(v[n], v[n + 1]));
            pb += 64;
        }
    }
}

// pack B to vnni formats in 4bits or 8 bits
void pack_B(void * RESTRICT packed_B, const block_q4_0 * RESTRICT B, int KB) {
    pack_qs(packed_B, B, KB);
    ggml_half * d0 = reinterpret_cast<ggml_half *>((char *)packed_B + TILE_N * TILE_K / 2);
    for (int n = 0; n < TILE_N; ++n) {
        d0[n] = B[n * KB].d;
    }
}

void pack_B(void * RESTRICT packed_B, const block_q4_1 * RESTRICT B, int KB) {
    pack_qs(packed_B, B, KB);
    ggml_half * d0 = reinterpret_cast<ggml_half *>((char *)packed_B + TILE_N * TILE_K / 2);
    ggml_half * m0 = d0 + TILE_N;
    for (int n = 0; n < TILE_N; ++n) {
        d0[n] = B[n * KB].d;
        m0[n] = B[n * KB].m;
    }
}

inline void s8s8_compensation(void * RESTRICT packed_B) {
    // packed_B layout:
    //   quants {TILE_N, TILEK}  int8_t
    //   d0     {TILE_N}      ggml_half
    //   comp   {TILE_N}        int32_t
    const int offset = TILE_N * TILE_K + TILE_N * sizeof(ggml_half);
    __m512i vcomp = _mm512_setzero_si512();
    const __m512i off = _mm512_set1_epi8(static_cast<char>(0x80));
    for (int k = 0; k < 8; ++k) {
        __m512i vb = _mm512_loadu_si512((const __m512i *)((const char *)packed_B + k * 64));
        vcomp = _mm512_dpbusd_epi32(vcomp, off, vb);
    }
    _mm512_storeu_si512((__m512i *)((char *)(packed_B) + offset), vcomp);
}

void pack_B(void * RESTRICT packed_B, const block_q8_0 * RESTRICT B, int KB) {
    pack_qs(packed_B, B, KB);
    ggml_half * d0 = reinterpret_cast<ggml_half *>((char *)packed_B + TILE_N * TILE_K);
    for (int n = 0; n < TILE_N; ++n) {
        d0[n] = B[n * KB].d;
    }
    s8s8_compensation(packed_B);
}

// convert 8 * {min, scale} from int6 to int8
inline void unpack_mins_and_scales(const uint8_t * scales, uint32_t * utmp) {
    const uint32_t kmask1 = 0x3f3f3f3f;
    const uint32_t kmask2 = 0x0f0f0f0f;
    const uint32_t kmask3 = 0x03030303;

    memcpy(utmp, scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
}

// packed_B layout:
//   quants {8, TILE_N, 16}  uint8
//   scales {8, TILE_N}      uint8
//   mins   {8, TILE_N}      uint8
//   d      {TILE_N}     ggml_half
//   dmin   {TILE_N}     ggml_half
void pack_B(void * RESTRICT packed_B, const block_q4_K * RESTRICT B, int KB) {
    pack_qs(packed_B, B, KB);

    uint8_t * scales = reinterpret_cast<uint8_t *>((char *)packed_B + (QK_K / 2) * TILE_N);
    uint8_t * mins = scales + 8 * TILE_N;
    ggml_half * d = reinterpret_cast<ggml_half *>(mins + 8 * TILE_N);
    ggml_half * dmin = d + TILE_N;

    union {
        uint32_t u32[4];
        uint8_t  u8[16];
    } s;

    for (int n = 0; n < TILE_N; ++n) {
        unpack_mins_and_scales(B[n * KB].scales, s.u32);
        for (int k = 0; k < 8; ++k) {
            scales[k * TILE_N + n] = s.u8[k];
            mins[(k >> 1) * TILE_N * 2 + n * 2 + (k & 0x1)] = s.u8[k + 8];
        }
        d[n] = B[n * KB].d;
        dmin[n] = B[n * KB].dmin;
    }
}

// packed_B layout:
//   quants {8, TILE_N, 16}  uint8
//   qh     {8, TILE_N,  4}  uint8
//   scales {8, TILE_N}      uint8
//   mins   {8, TILE_N}      uint8
//   d      {TILE_N}     ggml_half
//   dmin   {TILE_N}     ggml_half
void pack_B(void * RESTRICT packed_B, const block_q5_K * RESTRICT B, int KB) {
    pack_qs(packed_B, B, KB);

    uint8_t * scales = reinterpret_cast<uint8_t *>((char *)packed_B + (QK_K / 2) * TILE_N + (QK_K / 8) * TILE_N);
    uint8_t * mins = scales + 8 * TILE_N;
    ggml_half * d = reinterpret_cast<ggml_half *>(mins + 8 * TILE_N);
    ggml_half * dmin = d + TILE_N;

    union {
        uint32_t u32[4];
        uint8_t  u8[16];
    } s;

    for (int n = 0; n < TILE_N; ++n) {
        unpack_mins_and_scales(B[n * KB].scales, s.u32);
        for (int k = 0; k < 8; ++k) {
            scales[k * TILE_N + n] = s.u8[k];
            mins[(k >> 1) * TILE_N * 2 + n * 2 + (k & 0x1)] = s.u8[k + 8];
        }
        d[n] = B[n * KB].d;
        dmin[n] = B[n * KB].dmin;
    }
}

// packed_B layout:
//   quants {16, TILE_N, 8}  uint8
//   qh     {16, TILE_N, 4}  uint8
//   scales {16, TILE_N}      uint8
//   d      {TILE_N}     ggml_half
void pack_B(void * RESTRICT packed_B, const block_q6_K * RESTRICT B, int KB) {
    pack_qs(packed_B, B, KB);

    uint8_t * scales = reinterpret_cast<uint8_t *>((char *)packed_B + (QK_K / 2) * TILE_N + (QK_K / 4) * TILE_N);
    ggml_half * d = reinterpret_cast<ggml_half *>(scales + 16 * TILE_N);
    for (int n = 0; n < TILE_N; ++n) {
        const int8_t * ps = B[n * KB].scales;
        for (int k = 0; k < 16; ++k) {
            scales[k * TILE_N + n] = ps[k];
        }
        d[n] = B[n * KB].d;
    }
}

// packed_B layout:
//   quants {8, TILE_N, 16}  uint8
//   scales {8, TILE_N}       int8
//   d      {TILE_N}     ggml_half
void pack_B(void * RESTRICT packed_B, const block_iq4_xs * RESTRICT B, int KB) {
    pack_qs(packed_B, B, KB);

    int8_t * scales = reinterpret_cast<int8_t *>((char *)packed_B + (QK_K / 2) * TILE_N);
    ggml_half * d = reinterpret_cast<ggml_half *>(scales + 8 * TILE_N);

    // pack the scales
    for (int n = 0; n < TILE_N; ++n) {
        uint16_t sh = B[n * KB].scales_h;
        for (int k = 0; k < 8; k += 2) {
            const int16_t ls1 = ((B[n * KB].scales_l[k / 2] & 0xf) | ((sh << 4) & 0x30)) - 32;
            const int16_t ls2 = ((B[n * KB].scales_l[k / 2] >>  4) | ((sh << 2) & 0x30)) - 32;
            scales[(k + 0) * TILE_N + n] = ls1;
            scales[(k + 1) * TILE_N + n] = ls2;
            sh >>= 4;
        }
        d[n] = B[n * KB].d;
    }
}

template<typename TB, typename packed_B_t = packed_B_type<TB>>
void unpack_B(packed_B_t * RESTRICT tile, const void * RESTRICT packed_B) {
    GGML_UNUSED(tile);
    GGML_UNUSED(packed_B);
}

template <>
void unpack_B<block_q4_0>(int8_t * RESTRICT tile, const void * RESTRICT packed_B) {
  const __m512i off = _mm512_set1_epi8(8);
  const __m512i lowMask = _mm512_set1_epi8(0xF);
  for (int n = 0; n < 8; n += 2) {
    __m512i bytes = _mm512_loadu_si512((const __m512i *)((const char *)packed_B + n * 32));
    const __m512i r0 = _mm512_sub_epi8(_mm512_and_si512(bytes, lowMask), off);
    const __m512i r1 = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask), off);
    _mm512_storeu_si512((__m512i *)(tile + n * 64 +  0), r0);
    _mm512_storeu_si512((__m512i *)(tile + n * 64 + 64), r1);
  }
}

template <>
void unpack_B<block_q4_1>(uint8_t * RESTRICT tile, const void * RESTRICT packed_B) {
    const __m512i lowMask = _mm512_set1_epi8(0xF);
    for (int n = 0; n < 8; n += 2) {
        __m512i bytes = _mm512_loadu_si512((const __m512i *)((const char *)packed_B + n * 32));
        const __m512i r0 = _mm512_and_si512(bytes, lowMask);
        const __m512i r1 = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask);
        _mm512_storeu_si512((__m512i *)(tile + n * 64 +  0), r0);
        _mm512_storeu_si512((__m512i *)(tile + n * 64 + 64), r1);
    }
}

// packed_B_t for QKK is int8_t
template <typename TB>
void unpack_B(int8_t * RESTRICT tile, const void * RESTRICT packed_B, int k) {
    const int packed_B_group_size = QK_K / 2 * TILE_N / 8;
    const char * packed_B_group = (const char *)packed_B + k * packed_B_group_size;
    const __m512i lowMask = _mm512_set1_epi8(0xF);
    for (int n = 0; n < 8; n += 2) {
        __m512i bytes = _mm512_loadu_si512(packed_B_group + n * 32);
        const __m512i r0 = _mm512_and_si512(bytes, lowMask);
        const __m512i r1 = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask);
        _mm512_storeu_si512((__m512i *)(tile + n * 64 +  0), r0);
        _mm512_storeu_si512((__m512i *)(tile + n * 64 + 64), r1);
    }
}

template <>
void unpack_B<block_q5_K>(int8_t * RESTRICT tile, const void * RESTRICT packed_B, int k) {
    // lower 4bits, stride 256 bytes
    const int packed_l4_group_size = QK_K / 2 * TILE_N / 8;
    const char * pb = (const char *)packed_B + k * packed_l4_group_size;

    // higher 1bit, stride 64 bytes
    const int packed_h1_group_size = QK_K / 8 * TILE_N / 8;
    const char * ph = (const char *)packed_B + (QK_K / 2) * TILE_N + k * packed_h1_group_size;
    const __m512i hbits = _mm512_loadu_si512(ph);

    const __m512i lowMask = _mm512_set1_epi8(0xF);
    __m512i hmask0 = _mm512_set1_epi8(0x1);
    __m512i hmask1 = _mm512_set1_epi8(0x2);

    for (int n = 0; n < 8; n += 2) {
        __m512i bytes = _mm512_loadu_si512(pb + n * 32);
        __m512i r0 = _mm512_and_si512(bytes, lowMask);
        __m512i r1 = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask);
        __m512i h0 = _mm512_slli_epi16(_mm512_srli_epi16(_mm512_and_si512(hbits, hmask0), n), 4);
        __m512i h1 = _mm512_slli_epi16(_mm512_srli_epi16(_mm512_and_si512(hbits, hmask1), n + 1), 4);

        hmask0 = _mm512_slli_epi16(hmask0, 2);
        hmask1 = _mm512_slli_epi16(hmask1, 2);
        r0 = _mm512_add_epi8(r0, h0);
        r1 = _mm512_add_epi8(r1, h1);
        _mm512_storeu_si512((__m512i *)(tile + n * 64 +  0), r0);
        _mm512_storeu_si512((__m512i *)(tile + n * 64 + 64), r1);
    }
}

template <>
void unpack_B<block_q6_K>(int8_t * RESTRICT tile, const void * RESTRICT packed_B, int k) {
    // lower 4bits, stride 128 bytes
    const int packed_l4_group_size = QK_K / 2 * TILE_N / 16;
    const char * pb = (const char *)packed_B + k * packed_l4_group_size;

    // higher 2bits, stride 64 bytes
    const int packed_h2_group_size = QK_K / 4 * TILE_N / 16;
    const char * ph = (const char *)packed_B + (QK_K / 2) * TILE_N + k * packed_h2_group_size;
    const __m512i hbits = _mm512_loadu_si512(ph);

    const __m512i off = _mm512_set1_epi8(32);
    const __m512i lowMask = _mm512_set1_epi8(0xF);
    __m512i hmask0 = _mm512_set1_epi8(0x3); // 0011
    __m512i hmask1 = _mm512_set1_epi8(0xC); // 1100

    // notes: skip zero padding from row4 to row7 as we have done so in `unpack_A`
    __m512i bytes = _mm512_loadu_si512(pb);
    __m512i r0 = _mm512_and_si512(bytes, lowMask);
    __m512i r1 = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask);
    __m512i h0 = _mm512_slli_epi16(_mm512_and_si512(hbits, hmask0), 4);
    __m512i h1 = _mm512_slli_epi16(_mm512_and_si512(hbits, hmask1), 2);
    _mm512_storeu_si512((__m512i *)(tile +  0), _mm512_sub_epi8(_mm512_add_epi8(r0, h0), off));
    _mm512_storeu_si512((__m512i *)(tile + 64), _mm512_sub_epi8(_mm512_add_epi8(r1, h1), off));

    hmask0 = _mm512_slli_epi16(hmask0, 4);
    hmask1 = _mm512_slli_epi16(hmask1, 4);

    bytes = _mm512_loadu_si512(pb + 64);
    r0 = _mm512_and_si512(bytes, lowMask);
    r1 = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask);
    h0 =                   _mm512_and_si512(hbits, hmask0);
    h1 = _mm512_srli_epi16(_mm512_and_si512(hbits, hmask1), 2);
    _mm512_storeu_si512((__m512i *)(tile + 128), _mm512_sub_epi8(_mm512_add_epi8(r0, h0), off));
    _mm512_storeu_si512((__m512i *)(tile + 192), _mm512_sub_epi8(_mm512_add_epi8(r1, h1), off));
}

template <>
void unpack_B<block_iq4_xs>(int8_t * RESTRICT tile, const void * RESTRICT packed_B, int k) {
    static const __m512i values128 = _mm512_set_epi8(
        113, 89, 69, 53, 38, 25, 13, 1, -10, -22, -35, -49, -65, -83, -104, -127,
        113, 89, 69, 53, 38, 25, 13, 1, -10, -22, -35, -49, -65, -83, -104, -127,
        113, 89, 69, 53, 38, 25, 13, 1, -10, -22, -35, -49, -65, -83, -104, -127,
        113, 89, 69, 53, 38, 25, 13, 1, -10, -22, -35, -49, -65, -83, -104, -127
    );

    const int packed_B_group_size = QK_K / 2 * TILE_N / 8;
    const char * pb = (const char *)packed_B + k * packed_B_group_size;
    const __m512i lowMask = _mm512_set1_epi8(0xF);

    for (int n = 0; n < 8; n += 2) {
        __m512i bytes = _mm512_loadu_si512(pb + n * 32);
        const __m512i r0 = _mm512_shuffle_epi8(values128, _mm512_and_si512(bytes, lowMask));
        const __m512i r1 = _mm512_shuffle_epi8(values128, _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask));
        _mm512_storeu_si512((__m512i *)(tile + n * 64 +  0), r0);
        _mm512_storeu_si512((__m512i *)(tile + n * 64 + 64), r1);
    }
}

template <typename TA, typename TB, bool is_acc>
struct acc_C {};

template <bool is_acc>
struct acc_C<block_q8_0, block_q4_0, is_acc> {
    static void apply(float * RESTRICT C, int ldc, const int32_t * RESTRICT tile, const block_q8_0 * A, int lda, const void * packed_B, int nr) {
        const int offset = TILE_N * TILE_K / 2;
        const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)((const char *)packed_B + offset)));

        for (int m = 0; m < nr; ++m) {
            const __m512 vd1 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(A[m * lda].d));
            const __m512 vtile = _mm512_cvtepi32_ps(_mm512_loadu_si512(tile + m * TILE_N));

            __m512 vsum;
            if (is_acc) {
                vsum = _mm512_loadu_ps(C + m * ldc);
            } else {
                vsum = _mm512_set1_ps(0.f);
            }
            vsum = _mm512_fmadd_ps(vtile, _mm512_mul_ps(vd0, vd1), vsum);
            _mm512_storeu_ps(C + m * ldc, vsum);
        }
    }
};

template <bool is_acc>
struct acc_C<block_q8_1, block_q4_1, is_acc> {
    static void apply(float * RESTRICT C, int ldc, const int32_t * RESTRICT tile, const block_q8_1 * A, int lda, const void * packed_B, int nr) {
        const int offset = TILE_N * TILE_K / 2;
        const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)((const char *)packed_B + offset)));
        const __m512 vm0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)((const char *)packed_B + offset + TILE_N * sizeof(ggml_half))));

        for (int m = 0; m < nr; ++m) {
            const __m512 vd1 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(A[m * lda].d));
            const __m512 vs1 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(A[m * lda].s));
            const __m512 vtile = _mm512_cvtepi32_ps(_mm512_loadu_si512(tile + m * TILE_N));

            __m512 vsum;
            if (is_acc) {
                vsum = _mm512_loadu_ps(C + m * ldc);
            } else {
                vsum = _mm512_set1_ps(0.f);
            }
            vsum = _mm512_fmadd_ps(vtile, _mm512_mul_ps(vd0, vd1), vsum);
            vsum = _mm512_fmadd_ps(vm0, vs1, vsum);
            _mm512_storeu_ps(C + m * ldc, vsum);
        }
    }
};

template <bool is_acc>
struct acc_C<block_q8_0, block_q8_0, is_acc> {
    static void apply(float * RESTRICT C, int ldc, const int32_t * RESTRICT tile, const block_q8_0 * A, int lda, const void * packed_B, int nr) {
        const int offset = TILE_N * TILE_K;
        const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)((const char *)packed_B + offset)));

        for (int m = 0; m < nr; ++m) {
            const __m512 vd1 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(A[m * lda].d));
            const __m512 vtile = _mm512_cvtepi32_ps(_mm512_loadu_si512(tile + m * TILE_N));

            __m512 vsum;
            if (is_acc) {
                vsum = _mm512_loadu_ps(C + m * ldc);
            } else {
                vsum = _mm512_set1_ps(0.f);
            }
            vsum = _mm512_fmadd_ps(vtile, _mm512_mul_ps(vd0, vd1), vsum);
            _mm512_storeu_ps(C + m * ldc, vsum);
        }
    }
};

template <bool is_acc>
struct acc_C<block_q8_K, block_q4_K, is_acc> {
    static void apply(float * RESTRICT C, int ldc, const int32_t * RESTRICT tile, const block_q8_K * A, int lda, const void * packed_B, int nr) {
        const uint8_t * scales = reinterpret_cast<const uint8_t *>((const char *)packed_B + (QK_K / 2) * TILE_N);
        const uint8_t * mins = scales + 8 * TILE_N;
        const ggml_half * d0 = reinterpret_cast<const ggml_half *>(mins + 8 * TILE_N);
        const ggml_half * dmin = d0 + TILE_N;

        const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)d0));
        const __m512 vdmin = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)dmin));

        for (int m = 0; m < nr; ++m) {
            const float d1 = A[m * lda].d;
            const __m512 vd = _mm512_mul_ps(_mm512_set1_ps(d1), vd0);
            const __m512 vdm = _mm512_mul_ps(_mm512_set1_ps(-d1), vdmin);
            const __m512 vtile = _mm512_cvtepi32_ps(_mm512_loadu_si512(tile + m * TILE_N));

            __m512 vsum;
            if (is_acc) {
                vsum = _mm512_loadu_ps(C + m * ldc);
            } else {
                vsum = _mm512_set1_ps(0.f);
            }

            const __m256i q8sums = _mm256_loadu_si256((const __m256i *)A[m * lda].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));

            __m512i acc_m = _mm512_setzero_si512();
            for (int k = 0; k < 4; ++k) {
                __m512i vmask = _mm512_set1_epi32(k);
                __m512i va = _mm512_permutexvar_epi32(vmask, _mm512_castsi128_si512(q8s));
                __m512i vb = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(mins + k * 32)));
                acc_m = _mm512_dpwssds_epi32(acc_m, va, vb);
            }

            vsum = _mm512_fmadd_ps(vtile, vd, vsum);
            vsum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc_m), vdm, vsum);
            _mm512_storeu_ps(C + m * ldc, vsum);
        }
    }
};

template <bool is_acc>
struct acc_C<block_q8_K, block_q5_K, is_acc> {
    static void apply(float * RESTRICT C, int ldc, const int32_t * RESTRICT tile, const block_q8_K * A, int lda, const void * packed_B, int nr) {
        const uint8_t * scales = reinterpret_cast<const uint8_t *>((const char *)packed_B + (QK_K / 2) * TILE_N + (QK_K / 8) * TILE_N);
        const uint8_t * mins = scales + 8 * TILE_N;
        const ggml_half * d0 = reinterpret_cast<const ggml_half *>(mins + 8 * TILE_N);
        const ggml_half * dmin = d0 + TILE_N;

        const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)d0));
        const __m512 vdmin = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)dmin));

        for (int m = 0; m < nr; ++m) {
            const float d1 = A[m * lda].d;
            const __m512 vd = _mm512_mul_ps(_mm512_set1_ps(d1), vd0);
            const __m512 vdm = _mm512_mul_ps(_mm512_set1_ps(-d1), vdmin);
            const __m512 vtile = _mm512_cvtepi32_ps(_mm512_loadu_si512(tile + m * TILE_N));

            __m512 vsum;
            if (is_acc) {
                vsum = _mm512_loadu_ps(C + m * ldc);
            } else {
                vsum = _mm512_set1_ps(0.f);
            }

            const __m256i q8sums = _mm256_loadu_si256((const __m256i *)A[m * lda].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));

            __m512i acc_m = _mm512_setzero_si512();
            for (int k = 0; k < 4; ++k) {
                __m512i vmask = _mm512_set1_epi32(k);
                __m512i va = _mm512_permutexvar_epi32(vmask, _mm512_castsi128_si512(q8s));
                __m512i vb = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(mins + k * 32)));
                acc_m = _mm512_dpwssds_epi32(acc_m, va, vb);
            }

            vsum = _mm512_fmadd_ps(vtile, vd, vsum);
            vsum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc_m), vdm, vsum);
            _mm512_storeu_ps(C + m * ldc, vsum);
        }
    }
};

template <bool is_acc>
struct acc_C<block_q8_K, block_q6_K, is_acc> {
    static void apply(float * RESTRICT C, int ldc, const int32_t * RESTRICT tile, const block_q8_K * A, int lda, const void * packed_B, int nr) {
        const uint8_t * scales = reinterpret_cast<const uint8_t *>((const char *)packed_B + (QK_K / 2) * TILE_N + (QK_K / 4) * TILE_N);
        const ggml_half * d0 = reinterpret_cast<const ggml_half *>(scales + 16 * TILE_N);

        const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)d0));

        for (int m = 0; m < nr; ++m) {
            const float d1 = A[m * lda].d;
            const __m512 vd = _mm512_mul_ps(_mm512_set1_ps(d1), vd0);
            const __m512 vtile = _mm512_cvtepi32_ps(_mm512_loadu_si512(tile + m * TILE_N));

            __m512 vsum;
            if (is_acc) {
                vsum = _mm512_loadu_ps(C + m * ldc);
            } else {
                vsum = _mm512_set1_ps(0.f);
            }

            vsum = _mm512_fmadd_ps(vtile, vd, vsum);
            _mm512_storeu_ps(C + m * ldc, vsum);
        }
    }
};

template <bool is_acc>
struct acc_C<block_q8_K, block_iq4_xs, is_acc> {
    static void apply(float * RESTRICT C, int ldc, const int32_t * RESTRICT tile, const block_q8_K * A, int lda, const void * packed_B, int nr) {
        const int8_t * scales = reinterpret_cast<const int8_t *>((const char *)packed_B + (QK_K / 2) * TILE_N);
        const ggml_half * d0 = reinterpret_cast<const ggml_half *>(scales + 8 * TILE_N);

        const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)d0));

        for (int m = 0; m < nr; ++m) {
            const float d1 = A[m * lda].d;
            const __m512 vd = _mm512_mul_ps(_mm512_set1_ps(d1), vd0);
            const __m512 vtile = _mm512_cvtepi32_ps(_mm512_loadu_si512(tile + m * TILE_N));

            __m512 vsum;
            if (is_acc) {
                vsum = _mm512_loadu_ps(C + m * ldc);
            } else {
                vsum = _mm512_set1_ps(0.f);
            }

            vsum = _mm512_fmadd_ps(vtile, vd, vsum);
            _mm512_storeu_ps(C + m * ldc, vsum);
        }
    }
};

template <typename TB> constexpr int get_quants_size();
template <> constexpr int get_quants_size<block_q4_K>() { return (QK_K / 2) * TILE_N; }
template <> constexpr int get_quants_size<block_q5_K>() { return (QK_K / 2) * TILE_N + (QK_K / 8) * TILE_N; }
template <> constexpr int get_quants_size<block_q6_K>() { return (QK_K / 2) * TILE_N + (QK_K / 4) * TILE_N; }
template <> constexpr int get_quants_size<block_iq4_xs>() { return (QK_K / 2) * TILE_N; }

// used for QKK format
template <typename TB, bool is_acc,
          typename std::enable_if<is_type_qkk<TB>::value, int>::type = 0>
inline void scale_C(const int32_t * RESTRICT tile, int32_t * RESTRICT sumi, const void * packed_B, int k, int nr) {
    const uint8_t * scales = reinterpret_cast<const uint8_t *>((const char *)packed_B + get_quants_size<TB>());
    const __m512i vscale = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(scales + k * TILE_N)));

    for (int m = 0; m < nr; ++m) {
        __m512i vsumi;
        if (is_acc) {
            vsumi = _mm512_loadu_si512(sumi + m * TILE_N);
        } else {
            vsumi = _mm512_setzero_si512();
        }
        __m512i vtile = _mm512_loadu_si512(tile + m * TILE_N);
        vsumi = _mm512_add_epi32(vsumi, _mm512_mullo_epi32(vtile, vscale));
        _mm512_storeu_si512((__m512i *)(sumi + m * TILE_N), vsumi);
    }
}

template <typename TA, typename TB, typename TC, int BLOCK_M, int BLOCK_N, int BLOCK_K>
struct tinygemm_kernel_avx {
    static void apply(int K, const TA * RESTRICT A, const TB * RESTRICT B, TC * RESTRICT C, int ldc) {
        GGML_UNUSED(K);
        GGML_UNUSED(A);
        GGML_UNUSED(B);
        GGML_UNUSED(C);
        GGML_UNUSED(ldc);
    }
};

template <int BLOCK_M, int BLOCK_N, int BLOCK_K>
struct tinygemm_kernel_avx<float, ggml_fp16_t, float, BLOCK_M, BLOCK_N, BLOCK_K> {
    static void apply(int K, const float * RESTRICT A, const ggml_fp16_t * RESTRICT B, float * RESTRICT C, int ldc) {
        constexpr int ROWS = BLOCK_M;
        constexpr int COLS = BLOCK_N;
        assert(BLOCK_K == 16);

        __m512 va;
        __m512 vb[COLS];
        __m512 vc[ROWS * COLS];

        auto loadc = [&](auto idx) {
            vc[idx] = _mm512_setzero_ps();
        };
        Unroll<ROWS * COLS>{}(loadc);

        auto compute = [&](auto idx, auto k) {
            constexpr int row = idx / COLS;
            constexpr int col = idx % COLS;

            if constexpr (col == 0) {
                va = _mm512_loadu_ps(A + row * K + k);
            }
            if constexpr (row == 0) {
                vb[col] =  _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(B + col * K + k)));
            }
            vc[idx] = _mm512_fmadd_ps(va, vb[col], vc[idx]);
        };

        for (int k = 0; k < K; k += 16) {
            Unroll<ROWS * COLS>{}(compute, k);
        }

        auto storec = [&](auto idx) {
            constexpr int row = idx / COLS;
            constexpr int col = idx % COLS;
            C[row * ldc + col] = _mm512_reduce_add_ps(vc[idx]);
        };
        Unroll<ROWS * COLS>{}(storec);
    }
};

#define LAUNCH_TINYGEMM_KERNEL_AVX(MB_SIZE, NB_SIZE)                                \
    tinygemm_kernel_avx<float, type, float, MB_SIZE, NB_SIZE, blck_size>::apply(    \
        K, (const float *)((const char *)src1->data + src1_offset) + mb_start * K,  \
        (const type *)((const char *)src0->data + src0_offset) + nb_start * K,      \
        (float *)((char *)dst->data + dst_offset) + mb_start * ldc + nb_start, ldc)


// re-organize in the format {NB, KB, TILE_SIZE}:
#define PACKED_INDEX(n, k, KB, tile_size) (((n) * (KB) + (k)) * (tile_size))

template<typename TB, int BLOCK_K>
void convert_B_packed_format(void * RESTRICT packed_B, const TB * RESTRICT B, int N, int K) {
    const int NB = N / TILE_N;
    const int KB = K / BLOCK_K;
    const int TILE_SIZE = get_tile_size<TB>();

    // parallel on NB should be enough
    parallel_for(NB, [&](int begin, int end) {
        for (int n = begin; n < end; ++n) {
            for (int k = 0; k < KB; ++k) {
                int n0 = n * TILE_N;
                pack_B((char *)packed_B + PACKED_INDEX(n, k, KB, TILE_SIZE), &B[n0 * KB + k], KB);
            }
        }
    });
}

template <typename TA, typename TB, typename TC, int BLOCK_M, int BLOCK_N, int BLOCK_K>
struct tinygemm_kernel_vnni {};

// software prefetch for the M=1 / small-M VNNI kernels: each column tile is a separate stream over K,
// short (KB blocks) and restarted per work item, so hardware prefetchers barely ramp up.
// GGML_AMX_PF = blocks ahead (0 = off)
static int amx_pf_dist() {
    static const int d = getenv("GGML_AMX_PF") ? atoi(getenv("GGML_AMX_PF")) : 0;
    return d;
}
static inline void amx_prefetch(const char * p, int bytes) {
    for (int o = 0; o < bytes; o += 64) {
        _mm_prefetch(p + o, _MM_HINT_T0);
    }
}

template <int BLOCK_M, int BLOCK_N, int BLOCK_K>
struct tinygemm_kernel_vnni<block_q8_0, block_q4_0, float, BLOCK_M, BLOCK_N, BLOCK_K> {
    static void apply(int KB, const void * RESTRICT _A, const void * RESTRICT _B, float * RESTRICT C, int ldc, int kb0 = 0, int kb1 = -1) {

        const int pf = amx_pf_dist();
        constexpr int COLS = BLOCK_N / 16;
        const int TILE_SIZE = TILE_N * sizeof(block_q4_0);

        const block_q8_0 * RESTRICT A = static_cast<const block_q8_0 *>(_A);
        const char * RESTRICT B = static_cast<const char *>(_B);

        __m512i va[8];
        __m512 vc[COLS];
        __m512 vd1;

        // sum of offsets, shared across COLS
        //
        // avx512-vnni does not have `_mm512_dpbssd_epi32`,
        // need to transform ss to us:
        //   a * (b - 8) is equivalent to b * a - 8 * a
        //   s    u   u                   u   s   u   s
        //
        __m512i vcomp;

        const __m512i off = _mm512_set1_epi8(8);
        const __m512i lowMask = _mm512_set1_epi8(0xF);

        auto loadc = [&](auto col) {
            vc[col] = _mm512_setzero_ps();
        };
        Unroll<COLS>{}(loadc);

        auto compute = [&](auto col, auto i) {
            // load a and compute compensation
            if constexpr (col == 0) {
                const int32_t * a_ptr = reinterpret_cast<const int32_t *>(A[0 * KB + i].qs);
                vcomp = _mm512_setzero_si512();
                for (int k = 0; k < 8; ++k) {
                    va[k] = _mm512_set1_epi32(a_ptr[k]);
                    vcomp = _mm512_dpbusd_epi32(vcomp, off, va[k]);
                }
                vd1 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(A[0 * KB + i].d));
            }

            // load b
            __m512i vsum = _mm512_setzero_si512();
            const char * b_ptr = B + PACKED_INDEX(col, i, KB, TILE_SIZE);
            if (pf) amx_prefetch(b_ptr + pf * TILE_SIZE, TILE_SIZE);
            for (int k = 0; k < 8; k += 2) {
                __m512i bytes = _mm512_loadu_si512((const __m512i *)(b_ptr + k * 32));
                __m512i vb0 = _mm512_and_si512(bytes, lowMask);
                vsum = _mm512_dpbusd_epi32(vsum, vb0, va[k + 0]);
                __m512i vb1 = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask);
                vsum = _mm512_dpbusd_epi32(vsum, vb1, va[k + 1]);
            }
            const int offset = TILE_N * TILE_K / 2;
            const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + offset)));
            vsum = _mm512_sub_epi32(vsum, vcomp);

            vc[col] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vsum), _mm512_mul_ps(vd0, vd1), vc[col]);
        };

        for (int i = kb0, ie = kb1 < 0 ? KB : kb1; i < ie; ++i) {
            Unroll<COLS>{}(compute, i);
        }

        //store to C
        auto storec = [&](auto col) {
            _mm512_storeu_ps((__m512i*)(C + 0 * ldc + col * 16), vc[col]);
        };
        Unroll<COLS>{}(storec);
    }
};

template <int BLOCK_N, int BLOCK_K>
struct tinygemm_kernel_vnni<block_q8_1, block_q4_1, float, 1, BLOCK_N, BLOCK_K> {
    static void apply(int KB, const void * RESTRICT _A, const void * RESTRICT _B, float * RESTRICT C, int ldc, int kb0 = 0, int kb1 = -1) {

        constexpr int COLS = BLOCK_N / 16;
        const int TILE_SIZE = TILE_N * sizeof(block_q4_1);

        const block_q8_1 * RESTRICT A = static_cast<const block_q8_1 *>(_A);
        const char * RESTRICT B = static_cast<const char *>(_B);

        __m512i va[8];
        __m512i vb[8];
        __m512 vc[COLS];
        __m512 vd1, vs1;

        const __m512i lowMask = _mm512_set1_epi8(0xF);

        auto loadc = [&](auto col) {
            vc[col] = _mm512_setzero_ps();
        };
        Unroll<COLS>{}(loadc);

        auto compute = [&](auto col, auto i) {
            // load a
            if constexpr (col == 0) {
                const int32_t * a_ptr = reinterpret_cast<const int32_t *>(A[0 * KB + i].qs);
                for (int k = 0; k < 8; ++k) {
                    va[k] = _mm512_set1_epi32(a_ptr[k]);
                }
                vd1 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(A[0 * KB + i].d));
                vs1 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(A[0 * KB + i].s));
            }

            // load b
            const char * b_ptr = B + PACKED_INDEX(col, i, KB, TILE_SIZE);
            for (int k = 0; k < 8; k += 2) {
                __m512i bytes = _mm512_loadu_si512((const __m512i *)(b_ptr + k * 32));
                vb[k + 0] = _mm512_and_si512(bytes, lowMask);
                vb[k + 1] = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask);
            }
            const int offset = TILE_N * TILE_K / 2;
            const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + offset)));
            const __m512 vm0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + offset + TILE_N * sizeof(ggml_half))));

            __m512i vsum = _mm512_setzero_si512();
            for (int k = 0; k < 8; ++k) {
                vsum = _mm512_dpbusd_epi32(vsum, vb[k], va[k]);
            }

            vc[col] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vsum), _mm512_mul_ps(vd0, vd1), vc[col]);
            vc[col] = _mm512_fmadd_ps(vm0, vs1, vc[col]);
        };

        for (int i = kb0, ie = kb1 < 0 ? KB : kb1; i < ie; ++i) {
            Unroll<COLS>{}(compute, i);
        }

        //store to C
        auto storec = [&](auto col) {
            _mm512_storeu_ps((__m512i*)(C + 0 * ldc + col * 16), vc[col]);
        };
        Unroll<COLS>{}(storec);
    }
};

template <int BLOCK_M, int BLOCK_N, int BLOCK_K>
struct tinygemm_kernel_vnni<block_q8_0, block_q8_0, float, BLOCK_M, BLOCK_N, BLOCK_K> {
    static void apply(int KB, const void * RESTRICT _A, const void * RESTRICT _B, float * RESTRICT C, int ldc, int kb0 = 0, int kb1 = -1) {

        const int pf = amx_pf_dist();
        constexpr int COLS = BLOCK_N / 16;
        const int TILE_SIZE = TILE_N * sizeof(block_q8_0) + TILE_N * sizeof(int32_t);

        const block_q8_0 * RESTRICT A = static_cast<const block_q8_0 *>(_A);
        const char * RESTRICT B = static_cast<const char *>(_B);

        __m512i va[8];
        __m512i vb[8];
        __m512 vc[COLS];
        __m512 vd1;

        // Notes: s8s8 igemm compensation in avx512-vnni
        // change s8s8 to u8s8 with compensate
        //   a * b = (a + 128) * b - 128 * b
        //   s   s       u       s    u    s
        //
        // (128 * b is pre-computed when packing B to vnni formats)
        //
        const __m512i off = _mm512_set1_epi8(static_cast<char>(0x80));

        auto loadc = [&](auto col) {
            vc[col] = _mm512_setzero_ps();
        };
        Unroll<COLS>{}(loadc);

        auto compute = [&](auto col, auto i) {
            // load a and add offset 128
            if constexpr (col == 0) {
                const int32_t * a_ptr = reinterpret_cast<const int32_t *>(A[0 * KB + i].qs);
                for (int k = 0; k < 8; ++k) {
                    va[k] = _mm512_set1_epi32(a_ptr[k]);
                    va[k] = _mm512_add_epi8(va[k], off);
                }
                vd1 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(A[0 * KB + i].d));
            }

            // load b
            const char * b_ptr = B + PACKED_INDEX(col, i, KB, TILE_SIZE);
            if (pf) amx_prefetch(b_ptr + pf * TILE_SIZE, TILE_SIZE);
            for (int k = 0; k < 8; ++k) {
                vb[k] = _mm512_loadu_si512((const __m512i *)(b_ptr + k * 64));
            }
            const int offset = TILE_N * TILE_K;
            const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + offset)));
            const int offset2 = TILE_N * TILE_K + TILE_N * sizeof(ggml_half);
            const __m512i vcomp = _mm512_loadu_si512((const __m512i *)(b_ptr + offset2));

            __m512i vsum = _mm512_setzero_si512();
            for (int k = 0; k < 8; ++k) {
                vsum = _mm512_dpbusd_epi32(vsum, va[k], vb[k]);
            }
            vsum = _mm512_sub_epi32(vsum, vcomp);

            vc[col] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vsum), _mm512_mul_ps(vd0, vd1), vc[col]);
        };

        for (int i = kb0, ie = kb1 < 0 ? KB : kb1; i < ie; ++i) {
            Unroll<COLS>{}(compute, i);
        }

        //store to C
        auto storec = [&](auto col) {
            _mm512_storeu_ps((__m512i*)(C + 0 * ldc + col * 16), vc[col]);
        };
        Unroll<COLS>{}(storec);
    }
};

template <int BLOCK_M, int BLOCK_N, int BLOCK_K>
struct tinygemm_kernel_vnni<block_q8_K, block_q4_K, float, BLOCK_M, BLOCK_N, BLOCK_K> {
    static void apply(int KB, const void * RESTRICT _A, const void * RESTRICT _B, float * RESTRICT C, int ldc, int kb0 = 0, int kb1 = -1) {

        constexpr int COLS = BLOCK_N / 16;
        const int TILE_SIZE = TILE_N * sizeof(block_q4_K) + TILE_N * 4;

        const block_q8_K * RESTRICT A = static_cast<const block_q8_K *>(_A);
        const char * RESTRICT B = static_cast<const char *>(_B);

        // a.qs:   8 groups, 32 bytes each group (m256i)
        __m512i va[8];
        // a.bsum: 8 groups,  2 bytes each group (m128i)
        __m512i va_bsum;
        __m512 vc[COLS];
        __m512 vd1;

        // packed_B:
        const int offset_scales = (QK_K / 2) * TILE_N;
        const int offset_mins   = (QK_K / 2) * TILE_N +  8 * TILE_N;
        const int offset_d0     = (QK_K / 2) * TILE_N + 16 * TILE_N;
        const int offset_dmin   = (QK_K / 2) * TILE_N + 16 * TILE_N + TILE_N * sizeof(ggml_half);

        const __m512i lowMask = _mm512_set1_epi8(0xF);

        auto loadc = [&](auto col) {
            vc[col] = _mm512_setzero_ps();
        };
        Unroll<COLS>{}(loadc);

        // Notes: vnni formats in QK_K
        //   a) quants vnni format
        //     int8  {k/4, n, 4}, viewed as 2d {k/4, 4n}, k = 32
        //     from {16, 32} to {8, 64}
        //
        //   b) min vnni format
        //     int16 {k/2, n, 2}, viewed as 2d {k/2, 2n}, k = 8
        //     from {16,  8} to {4, 32}
        //
        auto compute = [&](auto col, auto i) {
            // load a
            if constexpr (col == 0) {
                for (int k_group = 0; k_group < QK_K / 32; ++k_group) {
                    va[k_group] = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(A[0 * KB + i].qs + k_group * 32)));
                }
                const __m256i q8sums = _mm256_loadu_si256((const __m256i *)A[0 * KB + i].bsums);
                const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
                va_bsum = _mm512_castsi128_si512(q8s);
                vd1 = _mm512_set1_ps(A[0 * KB + i].d);
            }

            // step 1: accumultate the quants
            __m512i acc = _mm512_setzero_si512();
            const char * b_ptr = B + PACKED_INDEX(col, i, KB, TILE_SIZE);
            const char * b_qs  = b_ptr;
            for (int k_group = 0; k_group < QK_K / 32; ++k_group) {
                __m512i vsum = _mm512_setzero_si512();
                for (int k = 0; k < 8; k += 2) {
                    __m512i va0 = _mm512_permutexvar_epi32(_mm512_set1_epi32(k + 0), va[k_group]);
                    __m512i va1 = _mm512_permutexvar_epi32(_mm512_set1_epi32(k + 1), va[k_group]);

                    __m512i bytes = _mm512_loadu_si512((const __m512i *)b_qs);
                    __m512i vb0 = _mm512_and_si512(bytes, lowMask);
                    vsum = _mm512_dpbusd_epi32(vsum, vb0, va0);
                    __m512i vb1 = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask);
                    vsum = _mm512_dpbusd_epi32(vsum, vb1, va1);

                    b_qs += 64;
                }
                // vacc += scale * (q8 @ q4)
                const __m512i vscale = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b_ptr + offset_scales + k_group * TILE_N)));
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(vsum, vscale));
            }
            const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + offset_d0)));
            vc[col] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(vd0, vd1), vc[col]);

            // step 2: accumulate the mins
            __m512i acc_m = _mm512_setzero_si512();
            for (int k = 0; k < 4; ++k) {
                __m512i vmask = _mm512_set1_epi32(k);
                __m512i va = _mm512_permutexvar_epi32(vmask, va_bsum);
                __m512i vb = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(b_ptr + offset_mins + k * 32)));
                acc_m = _mm512_dpwssds_epi32(acc_m, va, vb);
            }
            const __m512 vdmin = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + offset_dmin)));
            vc[col] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(acc_m), _mm512_mul_ps(vdmin, vd1), vc[col]);
        };

        for (int i = kb0, ie = kb1 < 0 ? KB : kb1; i < ie; ++i) {
            Unroll<COLS>{}(compute, i);
        }

        //store to C
        auto storec = [&](auto col) {
            _mm512_storeu_ps((__m512i*)(C + 0 * ldc + col * 16), vc[col]);
        };
        Unroll<COLS>{}(storec);
    }
};

template <int BLOCK_M, int BLOCK_N, int BLOCK_K>
struct tinygemm_kernel_vnni<block_q8_K, block_q5_K, float, BLOCK_M, BLOCK_N, BLOCK_K> {
    static void apply(int KB, const void * RESTRICT _A, const void * RESTRICT _B, float * RESTRICT C, int ldc, int kb0 = 0, int kb1 = -1) {

        constexpr int COLS = BLOCK_N / 16;
        const int TILE_SIZE = TILE_N * sizeof(block_q5_K) + TILE_N * 4;

        const block_q8_K * RESTRICT A = static_cast<const block_q8_K *>(_A);
        const char * RESTRICT B = static_cast<const char *>(_B);

        // a.qs:   8 groups, 32 bytes each group (m256i)
        __m512i va[8];
        // a.bsum: 8 groups,  2 bytes each group (m128i)
        __m512i va_bsum;
        __m512 vc[COLS];
        __m512 vd1;

        // packed_B:
        const int offset_qh     = (QK_K / 2) * TILE_N;
        const int offset_scales = (QK_K / 2) * TILE_N + (QK_K / 8) * TILE_N;
        const int offset_mins   = (QK_K / 2) * TILE_N + (QK_K / 8) * TILE_N +  8 * TILE_N;
        const int offset_d0     = (QK_K / 2) * TILE_N + (QK_K / 8) * TILE_N + 16 * TILE_N;
        const int offset_dmin   = (QK_K / 2) * TILE_N + (QK_K / 8) * TILE_N + 16 * TILE_N + TILE_N * sizeof(ggml_half);

        const __m512i lowMask = _mm512_set1_epi8(0xF);

        auto loadc = [&](auto col) {
            vc[col] = _mm512_setzero_ps();
        };
        Unroll<COLS>{}(loadc);

        // Q5_K and Q4_K shares the same vnni formats, refer to notes above.
        auto compute = [&](auto col, auto i) {
            // load a
            if constexpr (col == 0) {
                for (int k_group = 0; k_group < QK_K / 32; ++k_group) {
                    va[k_group] = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(A[0 * KB + i].qs + k_group * 32)));
                }
                const __m256i q8sums = _mm256_loadu_si256((const __m256i *)A[0 * KB + i].bsums);
                const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
                va_bsum = _mm512_castsi128_si512(q8s);
                vd1 = _mm512_set1_ps(A[0 * KB + i].d);
            }

            // step 1: accumultate the quants
            __m512i acc = _mm512_setzero_si512();
            const char * b_ptr = B + PACKED_INDEX(col, i, KB, TILE_SIZE);
            const char * b_qs  = b_ptr;
            const char * b_qh  = b_ptr + offset_qh;
            for (int k_group = 0; k_group < QK_K / 32; ++k_group) {
                __m512i vsum = _mm512_setzero_si512();
                __m512i hmask0 = _mm512_set1_epi8(0x1);
                __m512i hmask1 = _mm512_set1_epi8(0x2);
                __m512i hbits = _mm512_loadu_si512((const __m512i *)(b_qh + k_group * 64));
                for (int k = 0; k < 8; k += 2) {
                    __m512i va0 = _mm512_permutexvar_epi32(_mm512_set1_epi32(k + 0), va[k_group]);
                    __m512i va1 = _mm512_permutexvar_epi32(_mm512_set1_epi32(k + 1), va[k_group]);

                    __m512i bytes = _mm512_loadu_si512((const __m512i *)b_qs);
                    __m512i vb0 = _mm512_and_si512(bytes, lowMask);
                    __m512i vb1 = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask);

                    __m512i vh0 = _mm512_slli_epi16(_mm512_srli_epi16(_mm512_and_si512(hbits, hmask0), k), 4);
                    __m512i vh1 = _mm512_slli_epi16(_mm512_srli_epi16(_mm512_and_si512(hbits, hmask1), k + 1), 4);

                    hmask0 = _mm512_slli_epi16(hmask0, 2);
                    hmask1 = _mm512_slli_epi16(hmask1, 2);
                    vb0 = _mm512_add_epi8(vb0, vh0);
                    vb1 = _mm512_add_epi8(vb1, vh1);

                    vsum = _mm512_dpbusd_epi32(vsum, vb0, va0);
                    vsum = _mm512_dpbusd_epi32(vsum, vb1, va1);

                    b_qs += 64;
                }
                // vacc += scale * (q8 @ q5)
                const __m512i vscale = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b_ptr + offset_scales + k_group * TILE_N)));
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(vsum, vscale));
            }
            const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + offset_d0)));
            vc[col] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(vd0, vd1), vc[col]);

            // step 2: accumulate the mins
            __m512i acc_m = _mm512_setzero_si512();
            for (int k = 0; k < 4; ++k) {
                __m512i vmask = _mm512_set1_epi32(k);
                __m512i va = _mm512_permutexvar_epi32(vmask, va_bsum);
                __m512i vb = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(b_ptr + offset_mins + k * 32)));
                acc_m = _mm512_dpwssds_epi32(acc_m, va, vb);
            }
            const __m512 vdmin = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + offset_dmin)));
            vc[col] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(acc_m), _mm512_mul_ps(vdmin, vd1), vc[col]);
        };

        for (int i = kb0, ie = kb1 < 0 ? KB : kb1; i < ie; ++i) {
            Unroll<COLS>{}(compute, i);
        }

        //store to C
        auto storec = [&](auto col) {
            _mm512_storeu_ps((__m512i*)(C + 0 * ldc + col * 16), vc[col]);
        };
        Unroll<COLS>{}(storec);
    }
};

template <int BLOCK_M, int BLOCK_N, int BLOCK_K>
struct tinygemm_kernel_vnni<block_q8_K, block_q6_K, float, BLOCK_M, BLOCK_N, BLOCK_K> {
    static void apply(int KB, const void * RESTRICT _A, const void * RESTRICT _B, float * RESTRICT C, int ldc, int kb0 = 0, int kb1 = -1) {

        constexpr int COLS = BLOCK_N / 16;
        const int TILE_SIZE = TILE_N * sizeof(block_q6_K);

        const block_q8_K * RESTRICT A = static_cast<const block_q8_K *>(_A);
        const char * RESTRICT B = static_cast<const char *>(_B);

        // load the 256 bytes from A to 4 avx512 vectors
        __m512i va[4];
        __m512 vc[COLS];
        __m512 vd1;

        // packed_B:
        const int offset_qh     = (QK_K / 2) * TILE_N;
        const int offset_scales = (QK_K / 2) * TILE_N + (QK_K / 4) * TILE_N;
        const int offset_d0     = (QK_K / 2) * TILE_N + (QK_K / 4) * TILE_N + 16 * TILE_N;

        // compensation
        __m512i vcomp;

        const __m512i m32s = _mm512_set1_epi32(32);
        const __m512i lowMask = _mm512_set1_epi8(0xF);

        auto loadc = [&](auto col) {
            vc[col] = _mm512_setzero_ps();
        };
        Unroll<COLS>{}(loadc);

        auto compute = [&](auto col, auto i) {
            if constexpr (col == 0) {
                // load a
                va[0] = _mm512_loadu_si512((const __m512i *)(A[0 * KB + i].qs +   0));
                va[1] = _mm512_loadu_si512((const __m512i *)(A[0 * KB + i].qs +  64));
                va[2] = _mm512_loadu_si512((const __m512i *)(A[0 * KB + i].qs + 128));
                va[3] = _mm512_loadu_si512((const __m512i *)(A[0 * KB + i].qs + 192));

                const __m256i q8sums = _mm256_loadu_si256((const __m256i *)A[0 * KB + i].bsums);
                vcomp = _mm512_mullo_epi32(_mm512_cvtepi16_epi32(q8sums), m32s);
                vd1 = _mm512_set1_ps(A[0 * KB + i].d);
            }

            // accmulate the quants
            __m512i acc = _mm512_setzero_si512();
            const char * b_ptr = B + PACKED_INDEX(col, i, KB, TILE_SIZE);
            const char * b_qs = b_ptr;
            const char * b_qh = b_ptr + offset_qh;
            int mask = 0;
            for (int k_group = 0; k_group < QK_K / 16; ++k_group) {
                int r = k_group >> 2;
                __m512i va0 = _mm512_permutexvar_epi32(_mm512_set1_epi32(mask++), va[r]);
                __m512i va1 = _mm512_permutexvar_epi32(_mm512_set1_epi32(mask++), va[r]);

                __m512i vsum = _mm512_setzero_si512();
                __m512i hmask = _mm512_set1_epi8(0x3);

                __m512i bytes = _mm512_loadu_si512(b_qs);
                __m512i hbits = _mm512_loadu_si512(b_qh);
                __m512i vb0 = _mm512_and_si512(bytes, lowMask);
                __m512i vb1 = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask);
                __m512i vh0 = _mm512_slli_epi16(_mm512_and_si512(hbits, hmask), 4);
                __m512i vh1 = _mm512_slli_epi16(_mm512_and_si512(hbits, _mm512_slli_epi16(hmask, 2)), 2);

                vb0 = _mm512_add_epi8(vb0, vh0);
                vb1 = _mm512_add_epi8(vb1, vh1);
                vsum = _mm512_dpbusd_epi32(vsum, vb0, va0);
                vsum = _mm512_dpbusd_epi32(vsum, vb1, va1);
                b_qs += 64;

                va0 = _mm512_permutexvar_epi32(_mm512_set1_epi32(mask++), va[r]);
                va1 = _mm512_permutexvar_epi32(_mm512_set1_epi32(mask++), va[r]);

                bytes = _mm512_loadu_si512(b_qs);
                vb0 = _mm512_and_si512(bytes, lowMask);
                vb1 = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask);
                vh0 =                   _mm512_and_si512(hbits, _mm512_slli_epi16(hmask, 4));
                vh1 = _mm512_srli_epi16(_mm512_and_si512(hbits, _mm512_slli_epi16(hmask, 6)), 2);
                vb0 = _mm512_add_epi8(vb0, vh0);
                vb1 = _mm512_add_epi8(vb1, vh1);
                vsum = _mm512_dpbusd_epi32(vsum, vb0, va0);
                vsum = _mm512_dpbusd_epi32(vsum, vb1, va1);
                b_qs += 64;
                b_qh += 64;

                // B * A - 32 * A
                __m512i vmask = _mm512_set1_epi32(k_group);
                vsum = _mm512_sub_epi32(vsum, _mm512_permutexvar_epi32(vmask, vcomp));

                // vacc += scale * (q8 @ q6)
                const __m512i vscale = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b_ptr + offset_scales + k_group * TILE_N)));
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(vsum, vscale));
            }
            const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + offset_d0)));
            vc[col] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(vd0, vd1), vc[col]);
        };

        for (int i = kb0, ie = kb1 < 0 ? KB : kb1; i < ie; ++i) {
            Unroll<COLS>{}(compute, i);
        }

        //store to C
        auto storec = [&](int col) {
            _mm512_storeu_ps((__m512i*)(C + 0 * ldc + col * 16), vc[col]);
        };
        Unroll<COLS>{}(storec);
    }
};

template <int BLOCK_M, int BLOCK_N, int BLOCK_K>
struct tinygemm_kernel_vnni<block_q8_K, block_iq4_xs, float, BLOCK_M, BLOCK_N, BLOCK_K> {
    static void apply(int KB, const void * RESTRICT _A, const void * RESTRICT _B, float * RESTRICT C, int ldc, int kb0 = 0, int kb1 = -1) {

        constexpr int COLS = BLOCK_N / 16;
        const int TILE_SIZE = TILE_N * sizeof(block_iq4_xs) + TILE_N * 2;

        const block_q8_K * RESTRICT A = static_cast<const block_q8_K *>(_A);
        const char * RESTRICT B = static_cast<const char *>(_B);

        // load the 256 bytes from A to 4 avx512 vectors
        __m512i va[4];
        __m512 vc[COLS];
        __m512 vd1;

        // packed_B:
        const int offset_scales = (QK_K / 2) * TILE_N ;
        const int offset_d0     = (QK_K / 2) * TILE_N + 8 * TILE_N;

        // compensation
        __m512i vcomp;

        const __m256i m128s = _mm256_set1_epi16(128);
        const __m512i lowMask = _mm512_set1_epi8(0xF);

        const __m512i values128 = _mm512_set_epi8(
            113, 89, 69, 53, 38, 25, 13, 1, -10, -22, -35, -49, -65, -83, -104, -127,
            113, 89, 69, 53, 38, 25, 13, 1, -10, -22, -35, -49, -65, -83, -104, -127,
            113, 89, 69, 53, 38, 25, 13, 1, -10, -22, -35, -49, -65, -83, -104, -127,
            113, 89, 69, 53, 38, 25, 13, 1, -10, -22, -35, -49, -65, -83, -104, -127
        );
        const __m512i off = _mm512_set1_epi8(static_cast<char>(0x80));
        const __m512i values256 = _mm512_add_epi8(values128, off);

        auto loadc = [&](auto col) {
            vc[col] = _mm512_setzero_ps();
        };
        Unroll<COLS>{}(loadc);

        auto compute = [&](auto col, auto i) {
            if constexpr (col == 0) {
                // load a
                va[0] = _mm512_loadu_si512((const __m512i *)(A[0 * KB + i].qs +   0));
                va[1] = _mm512_loadu_si512((const __m512i *)(A[0 * KB + i].qs +  64));
                va[2] = _mm512_loadu_si512((const __m512i *)(A[0 * KB + i].qs + 128));
                va[3] = _mm512_loadu_si512((const __m512i *)(A[0 * KB + i].qs + 192));

                // compensation: 128 * A
                const __m256i q8sums = _mm256_loadu_si256((const __m256i *)A[0 * KB + i].bsums);
                vcomp = _mm512_castsi256_si512(_mm256_madd_epi16(q8sums, m128s));
                vd1 = _mm512_set1_ps(A[0 * KB + i].d);
            }

            // accmulate the quants
            __m512i acc = _mm512_setzero_si512();
            const char * b_ptr = B + PACKED_INDEX(col, i, KB, TILE_SIZE);
            const char * b_qs = b_ptr;
            int mask = 0;
            for (int k_group = 0; k_group < QK_K / 32; ++k_group) {
                int r = k_group >> 1;
                __m512i vmask = _mm512_set1_epi32(k_group);
                __m512i vsum = _mm512_setzero_si512();
                for (int k = 0; k < 8; k += 2) {
                    __m512i va0 = _mm512_permutexvar_epi32(_mm512_set1_epi32(mask++), va[r]);
                    __m512i va1 = _mm512_permutexvar_epi32(_mm512_set1_epi32(mask++), va[r]);

                    __m512i bytes = _mm512_loadu_si512(b_qs);
                    __m512i vb0 = _mm512_shuffle_epi8(values256, _mm512_and_si512(bytes, lowMask));
                    __m512i vb1 = _mm512_shuffle_epi8(values256, _mm512_and_si512(_mm512_srli_epi16(bytes, 4), lowMask));

                    vsum = _mm512_dpbusd_epi32(vsum, vb0, va0);
                    vsum = _mm512_dpbusd_epi32(vsum, vb1, va1);
                    b_qs += 64;
                }
                // (B + 128) * A - 128 * A
                vsum = _mm512_sub_epi32(vsum, _mm512_permutexvar_epi32(vmask, vcomp));

                // vacc += scale * (q8 @ q4)
                const __m512i vscale = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b_ptr + offset_scales + k_group * TILE_N)));
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(vsum, vscale));
            }
            const __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + offset_d0)));
            vc[col] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(vd0, vd1), vc[col]);
        };

        for (int i = kb0, ie = kb1 < 0 ? KB : kb1; i < ie; ++i) {
            Unroll<COLS>{}(compute, i);
        }

        //store to C
        auto storec = [&](auto col) {
            _mm512_storeu_ps((__m512i*)(C + 0 * ldc + col * 16), vc[col]);
        };
        Unroll<COLS>{}(storec);
    }
};

// Q8_0 x Q8_0 for 2..4 activation rows on AVX512-VNNI: each B chunk is loaded once and reused for
// every row, so small M (MTP verification, small batches) stays memory bound like M == 1.
template <int MR, int COLS>
static void tinygemm_kernel_vnni_q8_0_mrows(int KB, int kb0, int kb1, const block_q8_0 * RESTRICT A,
                                           const char * RESTRICT B, float * RESTRICT C, int ldc) {
    const int TILE_SIZE = TILE_N * sizeof(block_q8_0) + TILE_N * sizeof(int32_t);
    const int pf = amx_pf_dist();
    const __m512i off = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512 vc[MR][COLS];
    for (int m = 0; m < MR; ++m) {
        for (int c = 0; c < COLS; ++c) {
            vc[m][c] = _mm512_setzero_ps();
        }
    }
    for (int i = kb0; i < kb1; ++i) {
        __m512 vd1[MR];
        for (int m = 0; m < MR; ++m) {
            vd1[m] = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(A[m * KB + i].d));
        }
        for (int c = 0; c < COLS; ++c) {
            const char * b_ptr = B + PACKED_INDEX(c, i, KB, TILE_SIZE);
            if (pf) amx_prefetch(b_ptr + pf * TILE_SIZE, TILE_SIZE);
            __m512i vsum[MR];
            for (int m = 0; m < MR; ++m) {
                vsum[m] = _mm512_setzero_si512();
            }
            for (int k = 0; k < 8; ++k) {
                const __m512i vb = _mm512_loadu_si512((const __m512i *)(b_ptr + k * 64));
                for (int m = 0; m < MR; ++m) {
                    // a + 128 as u8 (dpbusd is u8 x s8); 128 * sum(b) is the packed compensation
                    const __m512i va = _mm512_add_epi8(_mm512_set1_epi32(reinterpret_cast<const int32_t *>(A[m * KB + i].qs)[k]), off);
                    vsum[m] = _mm512_dpbusd_epi32(vsum[m], va, vb);
                }
            }
            const __m512  vd0   = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b_ptr + TILE_N * TILE_K)));
            const __m512i vcomp = _mm512_loadu_si512((const __m512i *)(b_ptr + TILE_N * TILE_K + TILE_N * sizeof(ggml_half)));
            for (int m = 0; m < MR; ++m) {
                vc[m][c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(vsum[m], vcomp)), _mm512_mul_ps(vd0, vd1[m]), vc[m][c]);
            }
        }
    }
    for (int m = 0; m < MR; ++m) {
        for (int c = 0; c < COLS; ++c) {
            _mm512_storeu_ps(C + m * ldc + c * 16, vc[m][c]);
        }
    }
}

template <int COLS>
static void tinygemm_kernel_vnni_q8_0_m(int M, int KB, int kb0, int kb1, const void * A, const char * B, float * C, int ldc) {
    const block_q8_0 * a = static_cast<const block_q8_0 *>(A);
    switch (M) {
        case 2: tinygemm_kernel_vnni_q8_0_mrows<2, COLS>(KB, kb0, kb1, a, B, C, ldc); break;
        case 3: tinygemm_kernel_vnni_q8_0_mrows<3, COLS>(KB, kb0, kb1, a, B, C, ldc); break;
        case 4: tinygemm_kernel_vnni_q8_0_mrows<4, COLS>(KB, kb0, kb1, a, B, C, ldc); break;
        default: GGML_ABORT("unexpected M");
    }
}

#define LAUNCH_TINYGEMM_KERNEL_VNNI(NB_SIZE)                                                   \
    tinygemm_kernel_vnni<vec_dot_type, type, float, 1, NB_SIZE, blck_size>::apply(             \
        KB, wdata_batch,                                                                       \
        (const char *)src0->data + src0_offset + PACKED_INDEX(nb * kTilesN, 0, KB, TILE_SIZE), \
        out_c, ldc, kb0, kb1)

template <typename TA, typename TB, typename TC, int BLOCK_K,
          typename std::enable_if<!is_type_qkk<TB>::value, int>::type = 0>
void tinygemm_kernel_amx(int M, int N, int KB, const void * RESTRICT _A, const void * RESTRICT _B, TC * RESTRICT C, int ldc) {
    using packed_B_t = packed_B_type<TB>;
    const int TILE_SIZE = get_tile_size<TB>();
    const bool need_unpack = do_unpack<TB>::value;

    GGML_ASSERT(M <= 2 * TILE_M && N == 2 * TILE_N);
    const TA * RESTRICT A = static_cast<const TA *>(_A);
    const char * RESTRICT B = static_cast<const char *>(_B);

    const int m0 = std::min(M, TILE_M);
    const int m1 = std::max(M - TILE_M, 0);
    const int lda = KB * sizeof(TA);
    //const int ldb = KB * sizeof(TB);

    alignas(64) static thread_local packed_B_t Tile0[TILE_N * TILE_K];
    alignas(64) static thread_local packed_B_t Tile1[TILE_N * TILE_K];
    alignas(64) static thread_local int8_t Tile23[TILE_M * TILE_K];

    alignas(64) static thread_local int32_t TileC0[TILE_M * TILE_N * 4];
    alignas(64) static thread_local int32_t TileC1[TILE_M * TILE_N * 4];

    // double buffering C to interleave avx512 and amx
    int32_t * C_cur = TileC0;
    int32_t * C_pre = TileC1;

    auto Tile4 = [&](int32_t * base) { return base; };
    auto Tile5 = [&](int32_t * base) { return base + TILE_M * TILE_N; };
    auto Tile6 = [&](int32_t * base) { return base + 2 * TILE_M * TILE_N; };
    auto Tile7 = [&](int32_t * base) { return base + 3 * TILE_M * TILE_N; };

    if (M == 2 * TILE_M) {
        // i = 0
        const char * B_blk0 = B + PACKED_INDEX(0, 0, KB, TILE_SIZE);
        const char * B_blk1 = B + PACKED_INDEX(1, 0, KB, TILE_SIZE);
        if (need_unpack) {
            unpack_B<TB>(Tile0, B_blk0);
            _tile_loadd(TMM0, Tile0, TILE_N * VNNI_BLK);
        } else {
            _tile_loadd(TMM0, B_blk0, TILE_N * VNNI_BLK);
        }

        _tile_zero(TMM4);
        _tile_loadd(TMM2, A[0].qs, lda);
        _tile_dpbssd(TMM4, TMM2, TMM0);
        _tile_stored(TMM4, Tile4(C_pre), TILE_N * sizeof(int32_t));

        _tile_zero(TMM5);
        _tile_loadd(TMM3, A[TILE_M * KB + 0].qs, lda);
        _tile_dpbssd(TMM5, TMM3, TMM0);
        _tile_stored(TMM5, Tile5(C_pre), TILE_N * sizeof(int32_t));

        if (need_unpack) {
            unpack_B<TB>(Tile1, B_blk1);
            _tile_loadd(TMM1, Tile1, TILE_N * VNNI_BLK);
        } else {
            _tile_loadd(TMM1, B_blk1, TILE_N * VNNI_BLK);
        }

        _tile_zero(TMM6);
        _tile_dpbssd(TMM6, TMM2, TMM1);
        _tile_stored(TMM6, Tile6(C_pre), TILE_N * sizeof(int32_t));

        _tile_zero(TMM7);
        _tile_dpbssd(TMM7, TMM3, TMM1);
        _tile_stored(TMM7, Tile7(C_pre), TILE_N * sizeof(int32_t));

        for (int i = 1; i < KB; ++i) {
            // index of previous iter
            const int ii = i - 1;
            const char * B_blk0 = B + PACKED_INDEX(0, i, KB, TILE_SIZE);
            const char * B_blk1 = B + PACKED_INDEX(1, i, KB, TILE_SIZE);
            GGML_DISPATCH_BOOL(ii > 0, is_acc, [&] {
                if (need_unpack) {
                    unpack_B<TB>(Tile0, B_blk0);
                    _tile_loadd(TMM0, Tile0, TILE_N * VNNI_BLK);
                } else {
                    _tile_loadd(TMM0, B_blk0, TILE_N * VNNI_BLK);
                }
                _tile_zero(TMM4);
                _tile_loadd(TMM2, A[i].qs, lda);
                acc_C<TA, TB, is_acc>::apply(C, ldc, Tile4(C_pre), &A[ii], KB, B + PACKED_INDEX(0, ii, KB, TILE_SIZE), TILE_M);

                _tile_dpbssd(TMM4, TMM2, TMM0);
                _tile_stored(TMM4, Tile4(C_cur), TILE_N * sizeof(int32_t));

                _tile_zero(TMM5);
                _tile_loadd(TMM3, A[TILE_M * KB + i].qs, lda);
                acc_C<TA, TB, is_acc>::apply(C + TILE_M * ldc, ldc, Tile5(C_pre), &A[TILE_M * KB + ii], KB, B + PACKED_INDEX(0, ii, KB, TILE_SIZE), TILE_M);

                _tile_dpbssd(TMM5, TMM3, TMM0);
                _tile_stored(TMM5, Tile5(C_cur), TILE_N * sizeof(int32_t));

                if (need_unpack) {
                    unpack_B<TB>(Tile1, B_blk1);
                    _tile_loadd(TMM1, Tile1, TILE_N * VNNI_BLK);
                } else {
                    _tile_loadd(TMM1, B_blk1, TILE_N * VNNI_BLK);
                }
                _tile_zero(TMM6);
                acc_C<TA, TB, is_acc>::apply(C + TILE_N, ldc, Tile6(C_pre), &A[ii], KB, B + PACKED_INDEX(1, ii, KB, TILE_SIZE), TILE_M);

                _tile_dpbssd(TMM6, TMM2, TMM1);
                _tile_stored(TMM6, Tile6(C_cur), TILE_N * sizeof(int32_t));

                _tile_zero(TMM7);
                acc_C<TA, TB, is_acc>::apply(C + TILE_M * ldc + TILE_N, ldc, Tile7(C_pre), &A[TILE_M * KB + ii], KB, B + PACKED_INDEX(1, ii, KB, TILE_SIZE), TILE_M);

                _tile_dpbssd(TMM7, TMM3, TMM1);
                _tile_stored(TMM7, Tile7(C_cur), TILE_N * sizeof(int32_t));

                std::swap(C_cur, C_pre);
            });
        }
        // final accumulation
        {
            int ii = KB - 1;
            acc_C<TA, TB, true>::apply(C, ldc, Tile4(C_pre), &A[ii], KB, B + PACKED_INDEX(0, ii, KB, TILE_SIZE), TILE_M);
            acc_C<TA, TB, true>::apply(C + TILE_M * ldc, ldc, Tile5(C_pre), &A[TILE_M * KB + ii], KB, B + PACKED_INDEX(0, ii, KB, TILE_SIZE), TILE_M);
            acc_C<TA, TB, true>::apply(C + TILE_N, ldc, Tile6(C_pre), &A[ii], KB, B + PACKED_INDEX(1, ii, KB, TILE_SIZE), TILE_M);
            acc_C<TA, TB, true>::apply(C + TILE_M * ldc + TILE_N, ldc, Tile7(C_pre), &A[TILE_M * KB + ii], KB, B + PACKED_INDEX(1, ii, KB, TILE_SIZE), TILE_M);
        }
    } else {
        for (int i = 0; i < KB; ++i) {
            _tile_zero(TMM4);
            _tile_zero(TMM6);
            if (m1 != 0) {
                _tile_zero(TMM5);
                _tile_zero(TMM7);
            }

            const char * B_blk0 = B + PACKED_INDEX(0, i, KB, TILE_SIZE);
            const char * B_blk1 = B + PACKED_INDEX(1, i, KB, TILE_SIZE);
            if (need_unpack) {
                unpack_B<TB>(Tile0, B_blk0);
                _tile_loadd(TMM0, Tile0, TILE_N * VNNI_BLK);
            } else {
                _tile_loadd(TMM0, B_blk0, TILE_N * VNNI_BLK);
            }

            if (need_unpack) {
                unpack_B<TB>(Tile1, B_blk1);
                _tile_loadd(TMM1, Tile1, TILE_N * VNNI_BLK);
            } else {
                _tile_loadd(TMM1, B_blk1, TILE_N * VNNI_BLK);
            }

            if (m0 == TILE_M) {
                _tile_loadd(TMM2, A[i].qs, lda);
            } else {
                unpack_A(Tile23, &A[i], KB, m0);
                _tile_loadd(TMM2, Tile23, TILE_K);
            }

            _tile_dpbssd(TMM4, TMM2, TMM0);
            _tile_dpbssd(TMM6, TMM2, TMM1);

            _tile_stored(TMM4, Tile4(C_cur), TILE_N * sizeof(int32_t));
            _tile_stored(TMM6, Tile6(C_cur), TILE_N * sizeof(int32_t));

            GGML_DISPATCH_BOOL(i > 0, is_acc, [&] {
                acc_C<TA, TB, is_acc>::apply(C,          ldc, Tile4(C_cur), &A[i], KB, B + PACKED_INDEX(0, i, KB, TILE_SIZE), m0);
                acc_C<TA, TB, is_acc>::apply(C + TILE_N, ldc, Tile6(C_cur), &A[i], KB, B + PACKED_INDEX(1, i, KB, TILE_SIZE), m0);
            });

            if (m1 != 0) {
                unpack_A(Tile23, &A[TILE_M * KB + i], KB, m1);
                _tile_loadd(TMM3, Tile23, TILE_K);

                _tile_dpbssd(TMM5, TMM3, TMM0);
                _tile_dpbssd(TMM7, TMM3, TMM1);
                _tile_stored(TMM5, Tile5(C_cur), TILE_N * sizeof(int32_t));
                _tile_stored(TMM7, Tile7(C_cur), TILE_N * sizeof(int32_t));
                GGML_DISPATCH_BOOL(i > 0, is_acc, [&] {
                    acc_C<TA, TB, is_acc>::apply(C + TILE_M * ldc,          ldc, Tile5(C_cur), &A[TILE_M * KB + i], KB, B + PACKED_INDEX(0, i, KB, TILE_SIZE), m1);
                    acc_C<TA, TB, is_acc>::apply(C + TILE_M * ldc + TILE_N, ldc, Tile7(C_cur), &A[TILE_M * KB + i], KB, B + PACKED_INDEX(1, i, KB, TILE_SIZE), m1);
                });
            }
        }
    }
    return;
}

template <typename TA, typename TB, typename TC, int BLOCK_K,
          typename std::enable_if<is_type_qkk<TB>::value, int>::type = 0>
void tinygemm_kernel_amx(int M, int N, int KB, const void * RESTRICT _A, const void * RESTRICT _B, float * RESTRICT C, int ldc) {
    static_assert(std::is_same<TA, block_q8_K>::value);
    const int TILE_SIZE = get_tile_size<TB>();

    GGML_ASSERT(M <= 2 * TILE_M && N == 2 * TILE_N);
    const TA * RESTRICT A = static_cast<const TA *>(_A);
    const char * RESTRICT B = static_cast<const char *>(_B);

    const int m0 = std::min(M, TILE_M);
    const int m1 = std::max(M - TILE_M, 0);
    //const int lda = KB * sizeof(TA);

    alignas(64) static thread_local int8_t Tile0[TILE_N * TILE_K];
    alignas(64) static thread_local int8_t Tile1[TILE_N * TILE_K];
    alignas(64) static thread_local int8_t Tile23[TILE_M * TILE_K];

    // mat mul result for each group
    alignas(64) static thread_local int32_t Tile4[TILE_M * TILE_N];
    alignas(64) static thread_local int32_t Tile5[TILE_M * TILE_N];
    alignas(64) static thread_local int32_t Tile6[TILE_M * TILE_N];
    alignas(64) static thread_local int32_t Tile7[TILE_M * TILE_N];

    // sum of each QK_K block, contains 8 groups, int32
    alignas(64) static thread_local int32_t Sumi4[TILE_M * TILE_N];
    alignas(64) static thread_local int32_t Sumi5[TILE_M * TILE_N];
    alignas(64) static thread_local int32_t Sumi6[TILE_M * TILE_N];
    alignas(64) static thread_local int32_t Sumi7[TILE_M * TILE_N];

    const int k_group_size = std::is_same<TB, block_q6_K>::value ? 16 : 32;
    for (int i = 0; i < KB; ++i) {
        // step 1: accumulate the quants across 8 groups, each group with 32
        for (int k = 0; k < QK_K / k_group_size; ++k) {
            GGML_DISPATCH_BOOL(k > 0, is_acc, [&] {
                _tile_zero(TMM4);
                _tile_zero(TMM6);

                unpack_B<TB>(Tile0, B + PACKED_INDEX(0, i, KB, TILE_SIZE), k);
                _tile_loadd(TMM0, Tile0, TILE_N * VNNI_BLK);

                unpack_B<TB>(Tile1, B + PACKED_INDEX(1, i, KB, TILE_SIZE), k);
                _tile_loadd(TMM1, Tile1, TILE_N * VNNI_BLK);

                unpack_A<TB>(Tile23, &A[i], KB, k, m0);
                _tile_loadd(TMM2, Tile23, TILE_K);

                _tile_dpbssd(TMM4, TMM2, TMM0);
                _tile_dpbssd(TMM6, TMM2, TMM1);

                _tile_stored(TMM4, Tile4, TILE_N * sizeof(int32_t));
                _tile_stored(TMM6, Tile6, TILE_N * sizeof(int32_t));

                scale_C<TB, is_acc>(Tile4, Sumi4, B + PACKED_INDEX(0, i, KB, TILE_SIZE), k, m0);
                scale_C<TB, is_acc>(Tile6, Sumi6, B + PACKED_INDEX(1, i, KB, TILE_SIZE), k, m0);

                if (m1 != 0) {
                    _tile_zero(TMM5);
                    _tile_zero(TMM7);

                    unpack_A<TB>(Tile23, &A[TILE_M * KB + i], KB, k, m1);
                    _tile_loadd(TMM3, Tile23, TILE_K);

                    _tile_dpbssd(TMM5, TMM3, TMM0);
                    _tile_dpbssd(TMM7, TMM3, TMM1);

                    _tile_stored(TMM5, Tile5, TILE_N * sizeof(int32_t));
                    _tile_stored(TMM7, Tile7, TILE_N * sizeof(int32_t));

                    scale_C<TB, is_acc>(Tile5, Sumi5, B + PACKED_INDEX(0, i, KB, TILE_SIZE), k, m1);
                    scale_C<TB, is_acc>(Tile7, Sumi7, B + PACKED_INDEX(1, i, KB, TILE_SIZE), k, m1);
                }
            });
        }

        // step 2: accmulate the mins
        GGML_DISPATCH_BOOL(i > 0, is_acc, [&] {
            acc_C<TA, TB, is_acc>::apply(C,          ldc, Sumi4, &A[i], KB, B + PACKED_INDEX(0, i, KB, TILE_SIZE), m0);
            acc_C<TA, TB, is_acc>::apply(C + TILE_N, ldc, Sumi6, &A[i], KB, B + PACKED_INDEX(1, i, KB, TILE_SIZE), m0);
            if (m1 != 0) {
                acc_C<TA, TB, is_acc>::apply(C + TILE_M * ldc,          ldc, Sumi5, &A[TILE_M * KB + i], KB, B + PACKED_INDEX(0, i, KB, TILE_SIZE), m1);
                acc_C<TA, TB, is_acc>::apply(C + TILE_M * ldc + TILE_N, ldc, Sumi7, &A[TILE_M * KB + i], KB, B + PACKED_INDEX(1, i, KB, TILE_SIZE), m1);
            }
        });
    }
    return;
}

} // anonymous namespace

// get the packed tensor size for quantized weights
size_t ggml_backend_amx_get_alloc_size(const struct ggml_tensor * tensor) {
    const enum ggml_type TYPE = tensor->type;

    const int K = tensor->ne[0]; // ne0: in_features
    const int N = tensor->ne[1]; // ne1: out_features

    auto get_tensor_size = [&] {
        size_t row_size_B{0};
        GGML_DISPATCH_QTYPES(TYPE, [&] {
            row_size_B = get_row_size<type, blck_size>(K);
        });
        return N * row_size_B;
    };

    if (qtype_has_amx_kernels(TYPE)) {
        return get_tensor_size() * tensor->ne[2]; // ne2 > 1: MoE experts, packed one after another
    } else {
        // for f16, bf16 we don't do packing
        return ggml_nbytes(tensor);
    }
}

// pack weight to vnni format
void ggml_backend_amx_convert_weight(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0 && size == ggml_nbytes(tensor)); // only full tensor conversion is supported for now

    const enum ggml_type TYPE = tensor->type;

    const int K = tensor->ne[0]; // ne0: in_features
    const int N = tensor->ne[1]; // ne1: out_features

    GGML_DISPATCH_QTYPES(TYPE, [&] {
        const size_t packed_size = (size_t) N * get_row_size<type, blck_size>(K);
        for (int64_t e = 0; e < tensor->ne[2]; ++e) {
            convert_B_packed_format<type, blck_size>((char *)tensor->data + e * packed_size,
                (const type *)((const char *)data + e * tensor->nb[2]), N, K);
        }
    });
}

// ne2 is passed explicitly to help compiler optimize repeated calls
inline int64_t ggml_batch_offset(const ggml_tensor * t, int64_t batch_idx, int64_t ne2) {
    const int64_t i2 = batch_idx % ne2;
    const int64_t i3 = batch_idx / ne2;
    return i3 * t->nb[3] + i2 * t->nb[2];
}

// MUL_MAT_ID work space: rows (expert slot, token) are grouped by expert, then
//   qa     [R, row_size_A]  quantized activations in expert order
//   c      [R, N] float     results in expert order, scattered to dst at the end
//   counts [E], offs [E+1]  rows per expert and prefix sums
//   rows   [R]              flattened (token * n_used + slot) of each grouped row
//   items  [E+1] int64      prefix sums of work items (row block x col block) per expert
struct amx_mmid_layout {
    size_t qa, c, counts, offs, rows, items, bn, total;
};

static amx_mmid_layout amx_mmid_get_layout(const struct ggml_tensor * dst, size_t row_size_A) {
    const size_t E = dst->src[0]->ne[2];
    const size_t R = dst->ne[1] * dst->ne[2];
    const size_t N = dst->ne[0];
    amx_mmid_layout L;
    L.qa     = 0;
    L.c      = GGML_PAD(L.qa     + R * row_size_A,       64);
    L.counts = GGML_PAD(L.c      + R * N * sizeof(float), 64);
    // the bf16 prefill path (amx_mmid_bf16) keeps its bf16 rows (+32 padding rows) at offset 0
    L.counts = std::max(L.counts, (size_t) GGML_PAD((R + 32) * (size_t) dst->src[0]->ne[0] * sizeof(ggml_bf16_t), 64));
    L.offs   = GGML_PAD(L.counts + E * sizeof(int32_t),   64);
    L.rows   = GGML_PAD(L.offs   + (E + 1) * sizeof(int32_t), 64);
    L.items  = GGML_PAD(L.rows   + R * sizeof(int32_t),   64);
    L.bn     = L.items + (E + 1) * sizeof(int64_t);
    L.total  = L.bn + sizeof(int32_t);
    return L;
}

size_t ggml_backend_amx_desired_wsize(const struct ggml_tensor * dst) {
    struct ggml_tensor * src0 = dst->src[0];

    if (dst->op == GGML_OP_MUL_MAT_ID) {
        const enum ggml_type TYPE = src0->type;
        size_t size = 0;
        GGML_DISPATCH_QTYPES(TYPE, [&] {
            size = amx_mmid_get_layout(dst, src0->ne[0] / blck_size * sizeof(vec_dot_type)).total;
        });
        return size;
    }

    const enum ggml_type TYPE = src0->type;

    const bool is_floating_type = TYPE == GGML_TYPE_F16;
    if (is_floating_type) {
        return 0;
    }

    const int M = dst->ne[1];
    const int K = src0->ne[0];
    const int64_t n_batch = dst->ne[2] * dst->ne[3];

    size_t desired_wsize = 0;

    GGML_DISPATCH_QTYPES(TYPE, [&] {
        const size_t row_size_A = K / blck_size * sizeof(vec_dot_type);
        desired_wsize = n_batch * M * row_size_A;
        if (M > 1 && n_batch == 1) {
            // bf16 prefill path (amx_mm_bf16): A converted to bf16, rows padded to 32; few 32-col strips also
            // split K, with partial sums for up to 256 / strips slices
            const int64_t Mp = GGML_PAD(M, 32), nbc = dst->ne[0] / 32;
            size_t need = (size_t) Mp * K * sizeof(ggml_bf16_t);
            // 2D-blocked path (amx_mm_bf16_2d): the whole weight dequantized to bf16 next to A
            need = std::max(need, GGML_PAD(need, 64) + (size_t) dst->ne[0] * K * sizeof(ggml_bf16_t));
            if (nbc > 0 && nbc < 64) {
                const int64_t ks = std::max<int64_t>(1, std::min<int64_t>(K / 32 / 4, 256 / nbc));
                need = GGML_PAD(need, 64) + (size_t) ks * Mp * dst->ne[0] * sizeof(float);
            }
            // room for a ring of A buffers (GGML_AMX_BF16_PINGPONG=2)
            need = std::max(need, 3 * GGML_PAD((size_t) Mp * K * sizeof(ggml_bf16_t), 4096));
            desired_wsize = std::max(desired_wsize, need);
        }
        if (M == 1 && n_batch == 1) {
            // split-K partial sums of the barrier-free M=1 path (amx_mm1_nb): at most KB/8 slices
            desired_wsize = GGML_PAD(desired_wsize, 64) + (size_t) std::max(1, (int) (K / blck_size / 8)) * dst->ne[0] * sizeof(float);
        }
    });

    return desired_wsize;
}

// M=1 dense matmul with split-K but no barrier inside: every thread quantizes the input row itself; each output
// block has a counter, and the thread that adds the last K slice reduces the partial sums (stream-K style fixup).
// Same slices, kernels and reduction order as the default path, so the result is bit for bit the same.
// GGML_AMX_MM_NB=1 enables (A/B: mm_nb); only with GGML_AMX_SPLITK=0.
static std::atomic<int> amx_nb_cnt[8192];
static bool amx_mm1_nb(const ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const enum ggml_type TYPE = src0->type;
    const int K = src0->ne[0], N = dst->ne[0];
    constexpr int BN = 64;
    if (!qtype_has_amx_kernels(TYPE) || N % BN != 0 || N / BN > 8192 || src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1)) {
        return false;
    }
    GGML_DISPATCH_QTYPES(TYPE, [&] {
        const int KB = K / blck_size;
        const int TILE_SIZE = get_tile_size<type>();
        const int row_size_A = KB * sizeof(vec_dot_type);
        const int NB = N / BN;
        const int KS = NB < params->nth ? std::max(1, std::min(params->nth / NB, KB / 8)) : 1;
        float * partial = (float *) ((char *) params->wdata + GGML_PAD((size_t) row_size_A, 64));
        GGML_ASSERT(KS == 1 || params->wsize >= GGML_PAD((size_t) row_size_A, 64) + (size_t) KS * N * sizeof(float));

        int ib, ie;
        balance211(NB * KS, params->nth, params->ith, ib, ie);
        if (ib >= ie) return;
        thread_local std::vector<char> qa_l;
        if (qa_l.size() < (size_t) row_size_A) qa_l.resize(row_size_A);
        from_float<vec_dot_type>((const float *) src1->data, qa_l.data(), K);

        for (int i = ib; i < ie; ++i) {
            const int ks = i % KS, nb = i / KS;
            const int kb0 = (int) ((int64_t) ks * KB / KS), kb1 = (int) ((int64_t) (ks + 1) * KB / KS);
            float * out = KS > 1 ? partial + (size_t) ks * N + nb * BN : (float *) dst->data + nb * BN;
            tinygemm_kernel_vnni<vec_dot_type, type, float, 1, BN, blck_size>::apply(KB, qa_l.data(),
                (const char *) src0->data + PACKED_INDEX(nb * (BN / TILE_N), 0, KB, TILE_SIZE), out, N, kb0, kb1);
            if (KS > 1 && amx_nb_cnt[nb].fetch_add(1, std::memory_order_acq_rel) == KS - 1) {
                float * y = (float *) dst->data + nb * BN;
                for (int n = 0; n < BN; ++n) {
                    float acc = 0.0f;
                    for (int k = 0; k < KS; ++k) {
                        acc += partial[(size_t) k * N + nb * BN + n];
                    }
                    y[n] = acc;
                }
                // reused by the next matmul only after this node's barrier
                amx_nb_cnt[nb].store(0, std::memory_order_relaxed);
            }
        }
    });
    return true;
}

// NB: mixed dtype gemm with Advanced Matrix Extensions (Intel AMX)
//
// src0: weight in shape of {N, K}, quantized
// src1: input  in shape of {M, K}, float32
// dst:  output in shape of {M, N}, float32
//
// the function performs: dst = src1 @ src0.T for each batch
//
// ---- prefill on AMX-BF16 ----------------------------------------------------------------------------------------
// Q8_0 needs its per-32 block scales applied after every int8 tile product (tile store + AVX-512 rescale per K step),
// which keeps AMX-INT8 far below its peak. Here the weights are dequantized to bf16 once per 32-column strip (scales
// folded in) and the activations converted to bf16, so tdpbf16ps accumulates fp32 over all of K inside the tiles and
// C is stored once. GGML_AMX_BF16=1 enables for M >= GGML_AMX_BF16_MIN_M (default 32) (A/B: bf16)
static void amx_tile_config_bf16() {
    alignas(64) tile_config_t tc = {};
    tc.palette_id = 1;
    for (int t = 0; t < 8; ++t) { tc.rows[t] = 16; tc.colsb[t] = 64; }
    if (memcmp(&amx_cfg_loaded, &tc, sizeof(tc)) == 0) return;
    _tile_loadconfig(&tc);
    amx_cfg_loaded = tc;
}

// one packed Q8_0 tile (16 cols x 32 k, VNNI-4 int8 + 16 fp16 scales) -> bf16 B tile for tdpbf16ps
// (16 rows of k pairs x 16 cols x 2), 1 KiB
static inline void amx_dequant_q8_0_tile_bf16(ggml_bf16_t * RESTRICT out, const char * RESTRICT packed) {
    const ggml_half * d = (const ggml_half *) (packed + TILE_N * TILE_K);
    // scale per float lane: lane j of the 4-col group c covers col 4c + j/4
    const __m512 dall = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) d));  // d[0..15]
    __m512 sc[4];
    for (int c = 0; c < 4; ++c) {
        const __m512i idx = _mm512_set_epi32(4*c+3, 4*c+3, 4*c+3, 4*c+3, 4*c+2, 4*c+2, 4*c+2, 4*c+2,
                                             4*c+1, 4*c+1, 4*c+1, 4*c+1, 4*c+0, 4*c+0, 4*c+0, 4*c+0);
        sc[c] = _mm512_permutexvar_ps(idx, dall);
    }
    // dword (= bf16 pair) selection: even dwords -> k pair 0 of the group, odd -> pair 1
    const __m512i even = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i odd  = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    for (int g = 0; g < 8; ++g) {
        const __m512i q = _mm512_loadu_si512((const __m512i *) (packed + g * 64));  // 16 cols x 4 k
        __m512 f[4];
        for (int c = 0; c < 4; ++c) {
            f[c] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(q, c))), sc[c]);
        }
        // bf16 in (col, k) order: lo = cols 0..7, hi = cols 8..15
        const __m512i lo = (__m512i) _mm512_cvtne2ps_pbh(f[1], f[0]);
        const __m512i hi = (__m512i) _mm512_cvtne2ps_pbh(f[3], f[2]);
        _mm512_storeu_si512((__m512i *) (out + (2 * g + 0) * 32), _mm512_permutex2var_epi32(lo, even, hi));
        _mm512_storeu_si512((__m512i *) (out + (2 * g + 1) * 32), _mm512_permutex2var_epi32(lo, odd, hi));
    }
}

// prefill dense on AMX-BF16 with GEMM-style blocking: (1) all threads dequantize the whole weight once into a shared
// bf16 buffer ([strip][2 tiles][KB][512]); (2) the output is split into an RG x CG grid of row x column blocks, one
// per thread, and K is processed in chunks of 8 blocks (256), so the thread's A rows, B strips and C partial sums for a
// chunk all stay in L2 and A and B are each read once. Used for M >= 32 when the weight fits GGML_AMX_BF16_2D_MB
// (default 192) MiB. GGML_AMX_BF16_2D=0 disables (A/B: bf16_2d)
// CLDEMOTE the lines of a just written buffer from this core's L2 to the shared L3: the matmul then reads A rows
// written by other threads from L3 instead of snooping them out of the writers' L2 (router A: 3-4 GB/s per thread).
// GGML_AMX_DEMOTE=0 disables (A/B: demote)
__attribute__((target("cldemote"))) static inline void amx_demote(const void * p, size_t bytes) {
    static const int env = getenv("GGML_AMX_DEMOTE") ? atoi(getenv("GGML_AMX_DEMOTE")) : 1;
    if (!ggml_cpu_ab_pick("demote", env)) return;
    const char * c = (const char *) ((uintptr_t) p & ~(uintptr_t) 63), * e = (const char *) p + bytes;
    for (; c < e; c += 64) _cldemote((void *) c);
}

// work-buffer ring shared by the prefill matmul paths: each call puts its data right after the previous call's.
// Writing where the previous matmul's A was is slow: every thread read it, so every core holds a copy that the
// write must invalidate first (bf16 A conversion of hc_ffn_down after ssm_out 2.6 ms, in a fresh place 0.12 ms).
// All threads call amx_ring_get at entry (same offset), thread 0 calls amx_ring_commit after a barrier.
static std::atomic<size_t> amx_ring_pos{0};
static inline size_t amx_ring_get(const ggml_compute_params * params, size_t need) {
    // GGML_AMX_RING_MB: ring size cap (0 = the whole work buffer, which other ops can make large)
    static const size_t cap = (size_t) (getenv("GGML_AMX_RING_MB") ? atol(getenv("GGML_AMX_RING_MB")) : 0) << 20;
    const size_t lim = cap ? std::min(params->wsize, std::max(cap, need)) : params->wsize;
    size_t off = amx_ring_pos.load(std::memory_order_relaxed);
    if (off + need > lim) off = 0;
    return off;
}
static inline void amx_ring_commit(const ggml_compute_params * params, size_t off, size_t need) {
    if (params->ith == 0) amx_ring_pos.store(off + GGML_PAD(need, 4096), std::memory_order_relaxed);
}

static bool amx_mm_bf16_2d(const ggml_compute_params * params, struct ggml_tensor * dst, const ggml_bf16_t * A, int Mp) {
    const struct ggml_tensor * src0 = dst->src[0];
    const int M = dst->ne[1], N = dst->ne[0], K = src0->ne[0];
    const int ldc = dst->nb[1] / sizeof(float);
    const int KB = K / QK8_0, NBc = N / 32, MB = Mp / 32;
    const int TILE_SIZE = get_tile_size<block_q8_0>();
    const size_t a_bytes = GGML_PAD((size_t) Mp * K * sizeof(ggml_bf16_t), 64);
    if (params->wsize < a_bytes + (size_t) N * K * sizeof(ggml_bf16_t)) return false;
    ggml_bf16_t * Bsh = (ggml_bf16_t *) ((char *) params->wdata + a_bytes);
    const size_t strip_elems = (size_t) 2 * KB * 512;

    // (1) dequantize all strips
    {
        int ib, ie;
        balance211(NBc * 2 * KB, params->nth, params->ith, ib, ie);
        for (int i = ib; i < ie; ++i) {
            const int cb = i / (2 * KB), t = (i / KB) % 2, kb = i % KB;
            amx_dequant_q8_0_tile_bf16(Bsh + cb * strip_elems + ((size_t) t * KB + kb) * 512,
                (const char *) src0->data + PACKED_INDEX(cb * 2 + t, kb, KB, TILE_SIZE));
        }
    }
    ggml_barrier(params->threadpool);

    // (2) thread grid: RG row groups x CG column groups, minimizing the bytes of A rows + B strips per thread
    const int nth = params->nth;
    int RG = 1, CG = nth;
    {
        double best = 1e30;
        for (int rg = 1; rg <= nth; ++rg) {
            if (nth % rg) continue;
            const int cg = nth / rg;
            if (rg > MB || cg > NBc) continue;
            const double cost = (double) div_up(MB, rg) + (double) div_up(NBc, cg);
            if (cost < best) { best = cost; RG = rg; CG = cg; }
        }
        if (RG * CG > nth || RG > MB || CG > NBc) { RG = std::min(MB, nth); CG = std::max(1, std::min(NBc, nth / RG)); }
    }
    const int ith = params->ith;
    if (ith >= RG * CG) return true;
    const int rg = ith / CG, cg = ith % CG;
    const int mb0 = (int) ((int64_t) rg * MB / RG), mb1 = (int) ((int64_t) (rg + 1) * MB / RG);
    const int cb0 = (int) ((int64_t) cg * NBc / CG), cb1 = (int) ((int64_t) (cg + 1) * NBc / CG);
    const int nr = (mb1 - mb0) * 32, nc = (cb1 - cb0) * 32;
    if (nr == 0 || nc == 0) return true;

    amx_tile_config_bf16();
    thread_local std::vector<float> Cb;  // [nr][nc] partial sums
    if (Cb.size() < (size_t) nr * nc) Cb.resize((size_t) nr * nc);
    memset(Cb.data(), 0, (size_t) nr * nc * sizeof(float));
    constexpr int KC = 8;
    for (int kc = 0; kc < KB; kc += KC) {
        const int kce = std::min(KB, kc + KC);
        for (int mb = mb0; mb < mb1; ++mb) {
            const int r = mb * 32;
            for (int cb = cb0; cb < cb1; ++cb) {
                float * Cp = Cb.data() + (size_t) (r - mb0 * 32) * nc + (cb - cb0) * 32;
                const ggml_bf16_t * B = Bsh + cb * strip_elems;
                _tile_loadd(4, Cp, nc * sizeof(float));
                _tile_loadd(5, Cp + 16 * nc, nc * sizeof(float));
                _tile_loadd(6, Cp + 16, nc * sizeof(float));
                _tile_loadd(7, Cp + 16 * nc + 16, nc * sizeof(float));
                for (int kb = kc; kb < kce; ++kb) {
                    _tile_loadd(2, A + (size_t) r * K + kb * 32, K * sizeof(ggml_bf16_t));
                    _tile_loadd(3, A + (size_t) (r + 16) * K + kb * 32, K * sizeof(ggml_bf16_t));
                    _tile_loadd(0, B + (size_t) kb * 512, 64);
                    _tile_loadd(1, B + ((size_t) KB + kb) * 512, 64);
                    _tile_dpbf16ps(4, 2, 0);
                    _tile_dpbf16ps(5, 3, 0);
                    _tile_dpbf16ps(6, 2, 1);
                    _tile_dpbf16ps(7, 3, 1);
                }
                _tile_stored(4, Cp, nc * sizeof(float));
                _tile_stored(5, Cp + 16 * nc, nc * sizeof(float));
                _tile_stored(6, Cp + 16, nc * sizeof(float));
                _tile_stored(7, Cp + 16 * nc + 16, nc * sizeof(float));
            }
        }
    }
    for (int rr = 0; rr < nr && mb0 * 32 + rr < M; ++rr) {
        memcpy((float *) dst->data + (size_t) (mb0 * 32 + rr) * ldc + cb0 * 32, Cb.data() + (size_t) rr * nc, (size_t) nc * sizeof(float));
    }
    return true;
}

static void amx_mm_bf16(const ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int M = dst->ne[1], N = dst->ne[0], K = src0->ne[0];
    const int ldc = dst->nb[1] / sizeof(float);
    const int KB = K / QK8_0;
    const int TILE_SIZE = get_tile_size<block_q8_0>();
    const int Mp = GGML_PAD(M, 32);
    ggml_bf16_t * A = (ggml_bf16_t *) params->wdata;
    GGML_ASSERT(params->wsize >= (size_t) Mp * K * sizeof(ggml_bf16_t));
    // A in one of two regions, alternating per call: writing A where the previous matmul's A was (read by every
    // thread, so cached in every core) has to invalidate all those copies first (hc_ffn_down after ssm_out:
    // conversion 2.6 ms vs 0.3 ms). GGML_AMX_BF16_PINGPONG=0 disables (A/B: bf16pp)
    // GGML_AMX_BF16_PINGPONG=2 (default): ring over the whole work buffer, each A right after the previous one
    static std::atomic<int> a_region{0};
    static const int pp_env = getenv("GGML_AMX_BF16_PINGPONG") ? atoi(getenv("GGML_AMX_BF16_PINGPONG")) : 2;
    const size_t a_off = GGML_PAD((size_t) Mp * K * sizeof(ggml_bf16_t), 4096);
    const int region = a_region.load(std::memory_order_relaxed);
    const size_t ring_off = amx_ring_get(params, a_off);
    const int pp_mode = ggml_cpu_ab_pick("bf16pp", pp_env) ? pp_env : 0;
    const bool pingpong = pp_mode && params->wsize >= 2 * a_off &&
        !(getenv("GGML_AMX_BF16_2D") && atoi(getenv("GGML_AMX_BF16_2D"))) &&
        !(getenv("GGML_AMX_BF16_SPLITK") && atoi(getenv("GGML_AMX_BF16_SPLITK")));  // both keep data right after region 0
    if (pingpong && pp_mode == 1 && region) A = (ggml_bf16_t *) ((char *) params->wdata + a_off);
    if (pingpong && pp_mode >= 2) A = (ggml_bf16_t *) ((char *) params->wdata + ring_off);
    // GGML_AMX_BF16_DBG: bit 0 scalar dequant, bit 1 scalar product instead of tiles
    static const int dbg = getenv("GGML_AMX_BF16_DBG") ? atoi(getenv("GGML_AMX_BF16_DBG")) : 0;
    // GGML_AMX_BF16_TIME=1: thread 0 / last thread print A conversion, barrier wait and the rest (us) per call
    static const int tme = getenv("GGML_AMX_BF16_TIME") ? atoi(getenv("GGML_AMX_BF16_TIME")) : 0;
    struct phase_timer {
        int on, ith; int64_t t0, t1 = 0, t2 = 0; int K, N; const char * w; const char * x; int64_t xnb1; const char * xop; const char * xop0;
        long flt0 = 0, flt1 = 0; int xnode[4] = {-9, -9, -9, -9}; int64_t tread = 0; const char * xop1 = "-";
        static long minflt() {
#if defined(__linux__)
            struct rusage ru;
            getrusage(RUSAGE_THREAD, &ru);
            return ru.ru_minflt;
#else
            return 0;
#endif
        }
        ~phase_timer() {
            if (on) fprintf(stderr, "bf16time ith=%d K=%d N=%d conv %lld wait %lld rest %lld w=%s x=%s xnb1=%lld xop=%s<-%s convflt %ld xnode %d,%d,%d,%d preread %lld xop1=%s\n", ith, K, N,
                (long long) (t1 - t0), (long long) (t2 - t1), (long long) (ggml_time_us() - t2), w, x, (long long) xnb1, xop, xop0, flt1 - flt0,
                xnode[0], xnode[1], xnode[2], xnode[3], (long long) tread, xop1);
        }
    } pt { tme && (tme >= 2 || params->ith == 0 || params->ith == params->nth - 1), params->ith, tme ? ggml_time_us() : 0, 0, 0, K, N,
           src0->name, src1->name, (int64_t) src1->nb[1], ggml_op_desc(src1),
           src1->src[0] ? ggml_op_desc(src1->src[0]) : "-" };
    if (pt.on) pt.flt0 = phase_timer::minflt();
    if (pt.on && src1->src[0] && src1->src[0]->src[0]) pt.xop1 = ggml_op_desc(src1->src[0]->src[0]);
    if (tme == 3) {
        // read this thread's rows once before converting them: separates fetching the data from the conversion
        int rb, re;
        balance211(Mp, params->nth, params->ith, rb, re);
        const int64_t tr0 = ggml_time_us();
        __m512 acc = _mm512_setzero_ps();
        for (int r = rb; r < re && r < M; ++r) {
            const float * x = (const float *) ((const char *) src1->data + r * src1->nb[1]);
            for (int k = 0; k + 16 <= K; k += 16) acc = _mm512_add_ps(acc, _mm512_loadu_ps(x + k));
        }
        volatile float sink = _mm512_reduce_add_ps(acc); (void) sink;
        pt.tread = ggml_time_us() - tr0;
        pt.t0 = ggml_time_us();
    }
#if defined(__linux__)
    if (pt.on && params->ith == 0) {
        // NUMA node of 4 pages of the input (start, 1/3, 2/3, end): move_pages with nodes = NULL only queries
        void * pg[4];
        const size_t nb = ggml_nbytes(src1);
        for (int i = 0; i < 4; ++i) pg[i] = (void *) (((uintptr_t) src1->data + (i == 3 ? nb - 1 : nb * i / 3)) & ~(uintptr_t) 4095);
        syscall(SYS_move_pages, 0, 4, pg, nullptr, pt.xnode, 0);
    }
#endif

    // A -> bf16 (padding rows zero). GGML_AMX_BF16_NT=1: non-temporal stores (A was just read by every thread in the
    // previous matmul, so normal stores must first invalidate those copies; A/B: bf16nt)
    static const int nt_env = getenv("GGML_AMX_BF16_NT") ? atoi(getenv("GGML_AMX_BF16_NT")) : 0;
    const bool nt = ggml_cpu_ab_pick("bf16nt", nt_env) && K % 32 == 0 && ((uintptr_t) A % 64) == 0;
    {
        int rb, re;
        balance211(Mp, params->nth, params->ith, rb, re);
        for (int r = rb; r < re; ++r) {
            ggml_bf16_t * a = A + (size_t) r * K;
            if (r >= M) { memset(a, 0, K * sizeof(ggml_bf16_t)); continue; }
            const float * x = (const float *) ((const char *) src1->data + r * src1->nb[1]);
            int k = 0;
            if (nt) {
                for (; k + 32 <= K; k += 32) {
                    _mm512_stream_si512((__m512i *) (a + k), (__m512i) _mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + k + 16), _mm512_loadu_ps(x + k)));
                }
            }
            for (; k + 32 <= K; k += 32) {
                _mm512_storeu_si512((__m512i *) (a + k), (__m512i) _mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + k + 16), _mm512_loadu_ps(x + k)));
            }
            for (; k < K; ++k) a[k] = GGML_FP32_TO_BF16(x[k]);
            amx_demote(a, (size_t) K * sizeof(ggml_bf16_t));
        }
        if (nt) _mm_sfence();
    }
    if (pt.on) { pt.t1 = ggml_time_us(); pt.flt1 = phase_timer::minflt(); }
    ggml_barrier(params->threadpool);
    // every thread has read a_region by now
    if (pingpong && params->ith == 0) {
        a_region.store(region ^ 1, std::memory_order_relaxed);
        if (pp_mode >= 2) amx_ring_commit(params, ring_off, a_off);
    }
    if (pt.on) pt.t2 = ggml_time_us();

    {
        static const int env_2d = getenv("GGML_AMX_BF16_2D") ? atoi(getenv("GGML_AMX_BF16_2D")) : 0;  // measured slower (qkv 0.89 -> 1.22 ms)
        static const long max_mb = getenv("GGML_AMX_BF16_2D_MB") ? atol(getenv("GGML_AMX_BF16_2D_MB")) : 192;
        if (ggml_cpu_ab_pick("bf16_2d", env_2d) && (long) ((size_t) N * K * 2 >> 20) <= max_mb && amx_mm_bf16_2d(params, dst, A, Mp)) {
            return;
        }
    }

    const int NBc = N / 32, MB = Mp / 32;

    // few strips (qwen4exp hc down: K 10240 -> 320 cols = 10 strips): split K so that each slice of a strip is
    // dequantized once, instead of row chunks that dequantize the whole strip again each; partial sums are reduced
    // after a barrier. GGML_AMX_BF16_SPLITK=0 disables
    // measured slower (hc_ffn_down 188 -> 254 ms per 4 batches): off by default
    static const int splitk_env = getenv("GGML_AMX_BF16_SPLITK") ? atoi(getenv("GGML_AMX_BF16_SPLITK")) : 0;
    if (splitk_env && NBc < 64 && 2 * NBc < params->nth) {
        const int KS = std::max(1, std::min(std::min(KB / 4, 256 / NBc), params->nth / NBc));
        float * P = (float *) ((char *) params->wdata + GGML_PAD((size_t) Mp * K * sizeof(ggml_bf16_t), 64));
        GGML_ASSERT(params->wsize >= GGML_PAD((size_t) Mp * K * sizeof(ggml_bf16_t), 64) + (size_t) KS * Mp * N * sizeof(float));
        int ib, ie;
        balance211(NBc * KS, params->nth, params->ith, ib, ie);
        if (ib < ie) {
            amx_tile_config_bf16();
            thread_local std::vector<ggml_bf16_t> Bs;
            if (Bs.size() < (size_t) 2 * KB * 512) Bs.resize((size_t) 2 * KB * 512);
            for (int i = ib; i < ie; ++i) {
                const int cb = i / KS, ks = i % KS;
                const int kb0 = (int) ((int64_t) ks * KB / KS), kb1 = (int) ((int64_t) (ks + 1) * KB / KS), nkb = kb1 - kb0;
                for (int t = 0; t < 2; ++t) {
                    for (int kb = kb0; kb < kb1; ++kb) {
                        amx_dequant_q8_0_tile_bf16(Bs.data() + ((size_t) t * nkb + (kb - kb0)) * 512,
                            (const char *) src0->data + PACKED_INDEX(cb * 2 + t, kb, KB, TILE_SIZE));
                    }
                }
                float * Pk = P + (size_t) ks * Mp * N + cb * 32;
                for (int mb = 0; mb < MB; ++mb) {
                    const int r = mb * 32;
                    _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
                    for (int kb = kb0; kb < kb1; ++kb) {
                        _tile_loadd(2, A + (size_t) r * K + kb * 32, K * sizeof(ggml_bf16_t));
                        _tile_loadd(3, A + (size_t) (r + 16) * K + kb * 32, K * sizeof(ggml_bf16_t));
                        _tile_loadd(0, Bs.data() + (size_t) (kb - kb0) * 512, 64);
                        _tile_loadd(1, Bs.data() + ((size_t) nkb + (kb - kb0)) * 512, 64);
                        _tile_dpbf16ps(4, 2, 0);
                        _tile_dpbf16ps(5, 3, 0);
                        _tile_dpbf16ps(6, 2, 1);
                        _tile_dpbf16ps(7, 3, 1);
                    }
                    _tile_stored(4, Pk + (size_t) r * N, N * sizeof(float));
                    _tile_stored(5, Pk + (size_t) (r + 16) * N, N * sizeof(float));
                    _tile_stored(6, Pk + (size_t) r * N + 16, N * sizeof(float));
                    _tile_stored(7, Pk + (size_t) (r + 16) * N + 16, N * sizeof(float));
                }
            }
        }
        ggml_barrier(params->threadpool);
        // reduce the KS slices in order (deterministic)
        int rb, re;
        balance211(M, params->nth, params->ith, rb, re);
        for (int m = rb; m < re; ++m) {
            float * y = (float *) dst->data + (size_t) m * ldc;
            for (int n = 0; n < N; n += 16) {
                __m512 acc = _mm512_loadu_ps(P + (size_t) m * N + n);
                for (int k = 1; k < KS; ++k) acc = _mm512_add_ps(acc, _mm512_loadu_ps(P + ((size_t) k * Mp + m) * N + n));
                _mm512_storeu_ps(y + n, acc);
            }
        }
        return;
    }

    // balanced: items = (strip, 32-row block) in strip-major order, an equal contiguous range per thread (whole
    // strips per thread left 3 strips on some threads and 2 on others for attn_qkv: 320 strips, 128 threads).
    // The thread's strips are dequantized once, then row blocks run outermost (A block reused across strips).
    // GGML_AMX_BF16_BAL=0 disables (A/B: bf16bal)
    {
        static const int bal_env = getenv("GGML_AMX_BF16_BAL") ? atoi(getenv("GGML_AMX_BF16_BAL")) : 1;
        int i0, i1;
        balance211(NBc * MB, params->nth, params->ith, i0, i1);
        const int cb0 = i0 / MB, cb1 = i1 > i0 ? (i1 - 1) / MB + 1 : cb0, nst = cb1 - cb0;
        if (ggml_cpu_ab_pick("bf16bal", bal_env) && !dbg && nst <= 12) {
            if (i0 >= i1) return;
            amx_tile_config_bf16();
            alignas(64) float ctmp[32 * 32];
            thread_local std::vector<ggml_bf16_t> Bm;
            if (Bm.size() < (size_t) nst * 2 * KB * 512) Bm.resize((size_t) nst * 2 * KB * 512);
            for (int si = 0; si < nst; ++si) {
                for (int t = 0; t < 2; ++t) {
                    for (int kb = 0; kb < KB; ++kb) {
                        amx_dequant_q8_0_tile_bf16(Bm.data() + (((size_t) si * 2 + t) * KB + kb) * 512,
                            (const char *) src0->data + PACKED_INDEX((cb0 + si) * 2 + t, kb, KB, TILE_SIZE));
                    }
                }
            }
            for (int mb = 0; mb < MB; ++mb) {
                const int r = mb * 32;
                for (int si = 0; si < nst; ++si) {
                    const int item = (cb0 + si) * MB + mb;
                    if (item < i0 || item >= i1) continue;
                    const ggml_bf16_t * B = Bm.data() + (size_t) si * 2 * KB * 512;
                    _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
                    for (int kb = 0; kb < KB; ++kb) {
                        _tile_loadd(2, A + (size_t) r * K + kb * 32, K * sizeof(ggml_bf16_t));
                        _tile_loadd(3, A + (size_t) (r + 16) * K + kb * 32, K * sizeof(ggml_bf16_t));
                        _tile_loadd(0, B + (size_t) kb * 512, 64);
                        _tile_loadd(1, B + ((size_t) KB + kb) * 512, 64);
                        _tile_dpbf16ps(4, 2, 0);
                        _tile_dpbf16ps(5, 3, 0);
                        _tile_dpbf16ps(6, 2, 1);
                        _tile_dpbf16ps(7, 3, 1);
                    }
                    float * C = (float *) dst->data + (size_t) r * ldc + (cb0 + si) * 32;
                    if (r + 32 <= M) {
                        _tile_stored(4, C, ldc * sizeof(float));
                        _tile_stored(5, C + 16 * ldc, ldc * sizeof(float));
                        _tile_stored(6, C + 16, ldc * sizeof(float));
                        _tile_stored(7, C + 16 * ldc + 16, ldc * sizeof(float));
                    } else {
                        _tile_stored(4, ctmp, 32 * sizeof(float));
                        _tile_stored(5, ctmp + 16 * 32, 32 * sizeof(float));
                        _tile_stored(6, ctmp + 16, 32 * sizeof(float));
                        _tile_stored(7, ctmp + 16 * 32 + 16, 32 * sizeof(float));
                        for (int rr = 0; rr < M - r; ++rr) memcpy(C + (size_t) rr * ldc, ctmp + rr * 32, 32 * sizeof(float));
                    }
                }
            }
            return;
        }
    }

    const int MC = NBc >= params->nth ? 1 : std::max(1, std::min(MB, (2 * params->nth + NBc - 1) / NBc));  // row chunks per strip
    int ib, ie;
    balance211(NBc * MC, params->nth, params->ith, ib, ie);
    if (ib >= ie) return;

    amx_tile_config_bf16();
    alignas(64) float ctmp[32 * 32];

    // whole strips per thread (MC == 1): dequantize all of this thread's strips first, then run row blocks in the
    // outer loop, so each 32-row block of A is read once from L3 and reused by every strip from L2 (strip-outer
    // order re-read all of A - 2.6 MB for attn_qkv - per strip). GGML_AMX_BF16_RB=0 disables (A/B: bf16rb)
    static const int rb_env = getenv("GGML_AMX_BF16_RB") ? atoi(getenv("GGML_AMX_BF16_RB")) : 1;
    const int ns = ie - ib;
    if (MC == 1 && ns <= 8 && (size_t) ns * 2 * KB * 1024 <= (1u << 20) + (1u << 19) && ggml_cpu_ab_pick("bf16rb", rb_env) && !dbg) {
        thread_local std::vector<ggml_bf16_t> Bm;
        if (Bm.size() < (size_t) ns * 2 * KB * 512) Bm.resize((size_t) ns * 2 * KB * 512);
        for (int si = 0; si < ns; ++si) {
            for (int t = 0; t < 2; ++t) {
                for (int kb = 0; kb < KB; ++kb) {
                    amx_dequant_q8_0_tile_bf16(Bm.data() + (((size_t) si * 2 + t) * KB + kb) * 512,
                        (const char *) src0->data + PACKED_INDEX((ib + si) * 2 + t, kb, KB, TILE_SIZE));
                }
            }
        }
        // GGML_AMX_BF16_KC = k blocks (of 32) per chunk: A's 32 x 32*KC chunk is reused from L1 across the thread's
        // strips, partial sums kept in a per-thread buffer between chunks (0 = whole K per strip, as before)
        static const int kc_env = getenv("GGML_AMX_BF16_KC") ? atoi(getenv("GGML_AMX_BF16_KC")) : 0;
        if (kc_env > 0 && kc_env < KB) {
            alignas(64) float cacc[8 * 32 * 32];
            for (int mb = 0; mb < MB; ++mb) {
                const int r = mb * 32;
                for (int kc = 0; kc < KB; kc += kc_env) {
                    const int kce = std::min(KB, kc + kc_env);
                    for (int si = 0; si < ns; ++si) {
                        const ggml_bf16_t * B = Bm.data() + (size_t) si * 2 * KB * 512;
                        float * cp = cacc + si * 32 * 32;
                        if (kc == 0) {
                            _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
                        } else {
                            _tile_loadd(4, cp, 128); _tile_loadd(5, cp + 16 * 32, 128);
                            _tile_loadd(6, cp + 16, 128); _tile_loadd(7, cp + 16 * 32 + 16, 128);
                        }
                        for (int kb = kc; kb < kce; ++kb) {
                            _tile_loadd(2, A + (size_t) r * K + kb * 32, K * sizeof(ggml_bf16_t));
                            _tile_loadd(3, A + (size_t) (r + 16) * K + kb * 32, K * sizeof(ggml_bf16_t));
                            _tile_loadd(0, B + (size_t) kb * 512, 64);
                            _tile_loadd(1, B + ((size_t) KB + kb) * 512, 64);
                            _tile_dpbf16ps(4, 2, 0);
                            _tile_dpbf16ps(5, 3, 0);
                            _tile_dpbf16ps(6, 2, 1);
                            _tile_dpbf16ps(7, 3, 1);
                        }
                        _tile_stored(4, cp, 128); _tile_stored(5, cp + 16 * 32, 128);
                        _tile_stored(6, cp + 16, 128); _tile_stored(7, cp + 16 * 32 + 16, 128);
                    }
                }
                for (int si = 0; si < ns; ++si) {
                    float * C = (float *) dst->data + (size_t) r * ldc + (ib + si) * 32;
                    for (int rr = 0; rr < 32 && r + rr < M; ++rr) memcpy(C + (size_t) rr * ldc, cacc + si * 32 * 32 + rr * 32, 32 * sizeof(float));
                }
            }
            return;
        }
        // GGML_AMX_BF16_PACKA=1: copy each 32-row block of A into [kb][32 rows][32] (one 1 KiB tile contiguous)
        // before the tiles read it, instead of 16 rows K*2 bytes apart per tile load
        static const int packa_env = getenv("GGML_AMX_BF16_PACKA") ? atoi(getenv("GGML_AMX_BF16_PACKA")) : 0;
        thread_local std::vector<ggml_bf16_t> Apk;
        const bool packa = ggml_cpu_ab_pick("bf16packa", packa_env) != 0;
        if (packa && Apk.size() < (size_t) 32 * K) Apk.resize((size_t) 32 * K);
        for (int mb = 0; mb < MB; ++mb) {
            const int r = mb * 32;
            const ggml_bf16_t * Ab = A + (size_t) r * K;
            int lda = K;
            if (packa) {
                for (int rr = 0; rr < 32; ++rr) {
                    const ggml_bf16_t * src = A + (size_t) (r + rr) * K;
                    for (int kb = 0; kb < KB; ++kb) {
                        _mm512_storeu_si512((__m512i *) (Apk.data() + ((size_t) kb * 32 + rr) * 32), _mm512_loadu_si512((const __m512i *) (src + kb * 32)));
                    }
                }
                Ab = Apk.data();
            }
            for (int si = 0; si < ns; ++si) {
                const ggml_bf16_t * B = Bm.data() + (size_t) si * 2 * KB * 512;
                _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
                for (int kb = 0; kb < KB; ++kb) {
                    if (packa) {
                        _tile_loadd(2, Ab + (size_t) kb * 1024, 64);
                        _tile_loadd(3, Ab + (size_t) kb * 1024 + 512, 64);
                    } else {
                        _tile_loadd(2, Ab + kb * 32, lda * sizeof(ggml_bf16_t));
                        _tile_loadd(3, Ab + (size_t) 16 * lda + kb * 32, lda * sizeof(ggml_bf16_t));
                    }
                    _tile_loadd(0, B + (size_t) kb * 512, 64);
                    _tile_loadd(1, B + ((size_t) KB + kb) * 512, 64);
                    _tile_dpbf16ps(4, 2, 0);
                    _tile_dpbf16ps(5, 3, 0);
                    _tile_dpbf16ps(6, 2, 1);
                    _tile_dpbf16ps(7, 3, 1);
                }
                float * C = (float *) dst->data + (size_t) r * ldc + (ib + si) * 32;
                if (r + 32 <= M) {
                    _tile_stored(4, C, ldc * sizeof(float));
                    _tile_stored(5, C + 16 * ldc, ldc * sizeof(float));
                    _tile_stored(6, C + 16, ldc * sizeof(float));
                    _tile_stored(7, C + 16 * ldc + 16, ldc * sizeof(float));
                } else {
                    _tile_stored(4, ctmp, 32 * sizeof(float));
                    _tile_stored(5, ctmp + 16 * 32, 32 * sizeof(float));
                    _tile_stored(6, ctmp + 16, 32 * sizeof(float));
                    _tile_stored(7, ctmp + 16 * 32 + 16, 32 * sizeof(float));
                    for (int rr = 0; rr < M - r; ++rr) memcpy(C + (size_t) rr * ldc, ctmp + rr * 32, 32 * sizeof(float));
                }
            }
        }
        return;
    }

    thread_local std::vector<ggml_bf16_t> Bt;  // [2 tiles][KB][512 bf16]
    if (Bt.size() < (size_t) 2 * KB * 512) Bt.resize((size_t) 2 * KB * 512);
    int strip = -1;
    for (int i = ib; i < ie; ++i) {
        const int cb = i / MC, mc = i % MC;
        if (cb != strip) {
            for (int t = 0; t < 2; ++t) {
                for (int kb = 0; kb < KB; ++kb) {
                    ggml_bf16_t * o = Bt.data() + ((size_t) t * KB + kb) * 512;
                    const char * pk = (const char *) src0->data + PACKED_INDEX(cb * 2 + t, kb, KB, TILE_SIZE);
                    if (dbg & 1) {
                        // scalar reference of the layout: int8 at (k/4)*64 + n*4 + k%4, bf16 out at (k/2)*32 + n*2 + k%2
                        const ggml_half * d = (const ggml_half *) (pk + TILE_N * TILE_K);
                        for (int k = 0; k < 32; ++k) for (int n = 0; n < 16; ++n) {
                            const float v = (float) ((const int8_t *) pk)[(k / 4) * 64 + n * 4 + k % 4] * GGML_CPU_FP16_TO_FP32(d[n]);
                            o[(k / 2) * 32 + n * 2 + k % 2] = GGML_FP32_TO_BF16(v);
                        }
                    } else {
                        amx_dequant_q8_0_tile_bf16(o, pk);
                    }
                }
            }
            strip = cb;
        }
        if (cb == 0 && mc == 0 && getenv("GGML_AMX_BF16_DUMP")) {
            // debug: first dequantized B tile (k pairs x 16 cols x 2) and A[0][0..31], as fp32
            FILE * f = fopen(getenv("GGML_AMX_BF16_DUMP"), "wb");
            for (int e = 0; e < 512; ++e) { float v = GGML_BF16_TO_FP32(Bt[e]); fwrite(&v, 4, 1, f); }
            for (int e = 0; e < 32; ++e) { float v = GGML_BF16_TO_FP32(A[e]); fwrite(&v, 4, 1, f); }
            fclose(f);
        }
        const int mb0 = (int) ((int64_t) mc * MB / MC), mb1 = (int) ((int64_t) (mc + 1) * MB / MC);
        for (int mb = mb0; mb < mb1; ++mb) {
            const int r = mb * 32;
            if (dbg & 2) {
                for (int rr = r; rr < std::min(r + 32, M); ++rr) for (int c = 0; c < 32; ++c) {
                    const int t = c / 16, n = c % 16;
                    float acc = 0;
                    for (int k = 0; k < K; ++k) {
                        const ggml_bf16_t b = Bt[((size_t) t * KB + k / 32) * 512 + ((k % 32) / 2) * 32 + n * 2 + k % 2];
                        acc += GGML_BF16_TO_FP32(A[(size_t) rr * K + k]) * GGML_BF16_TO_FP32(b);
                    }
                    ((float *) dst->data)[(size_t) rr * ldc + cb * 32 + c] = acc;
                }
                continue;
            }
            _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
            for (int kb = 0; kb < KB; ++kb) {
                _tile_loadd(2, A + (size_t) r * K + kb * 32, K * sizeof(ggml_bf16_t));
                _tile_loadd(3, A + (size_t) (r + 16) * K + kb * 32, K * sizeof(ggml_bf16_t));
                _tile_loadd(0, Bt.data() + (size_t) kb * 512, 64);
                _tile_loadd(1, Bt.data() + ((size_t) KB + kb) * 512, 64);
                _tile_dpbf16ps(4, 2, 0);
                _tile_dpbf16ps(5, 3, 0);
                _tile_dpbf16ps(6, 2, 1);
                _tile_dpbf16ps(7, 3, 1);
            }
            float * C = (float *) dst->data + (size_t) r * ldc + cb * 32;
            if (r + 32 <= M) {
                _tile_stored(4, C, ldc * sizeof(float));
                _tile_stored(5, C + 16 * ldc, ldc * sizeof(float));
                _tile_stored(6, C + 16, ldc * sizeof(float));
                _tile_stored(7, C + 16 * ldc + 16, ldc * sizeof(float));
            } else {
                _tile_stored(4, ctmp, 32 * sizeof(float));
                _tile_stored(5, ctmp + 16 * 32, 32 * sizeof(float));
                _tile_stored(6, ctmp + 16, 32 * sizeof(float));
                _tile_stored(7, ctmp + 16 * 32 + 16, 32 * sizeof(float));
                for (int rr = 0; rr < M - r; ++rr) memcpy(C + (size_t) rr * ldc, ctmp + rr * 32, 32 * sizeof(float));
            }
        }
    }
}

static bool amx_mm1_fast_ok(struct ggml_tensor * const * dsts, int nw);
static void amx_mm_bf16_multi(const ggml_compute_params * params, struct ggml_tensor * const * dsts, int nw);
static void amx_mm1_fast(const ggml_compute_params * params, struct ggml_tensor * const * dsts, int nw, struct ggml_tensor * glu = nullptr);

void ggml_backend_amx_mul_mat(const ggml_compute_params * params, struct ggml_tensor * dst) {
    static const int bf16_env   = getenv("GGML_AMX_BF16") ? atoi(getenv("GGML_AMX_BF16")) : 0;
    static const int bf16_min_m = getenv("GGML_AMX_BF16_MIN_M") ? atoi(getenv("GGML_AMX_BF16_MIN_M")) : 32;
    // only when every thread gets whole 32-col strips: with fewer strips than threads the strip would be
    // dequantized once per row chunk, and the int8 path is faster (ssm_out 6144 -> 2560: 0.74 vs 1.04 ms)
    // default on: int8 for the narrow ones was not faster end to end (566 vs 571 t/s) and raised KLD 0.030 -> 0.036
    static const int bf16_all = getenv("GGML_AMX_BF16_ALL") ? atoi(getenv("GGML_AMX_BF16_ALL")) : 1;
    if (dst->src[0]->type == GGML_TYPE_Q8_0 && dst->ne[1] >= bf16_min_m && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        dst->src[1]->type == GGML_TYPE_F32 && dst->ne[0] % 32 == 0 &&
        (bf16_all || dst->ne[0] / 32 >= params->nth || (getenv("GGML_AMX_BF16_2D") && atoi(getenv("GGML_AMX_BF16_2D")) != 0)) &&
        ggml_cpu_ab_pick("bf16", bf16_env)) {
        static const int grid_env = getenv("GGML_AMX_BF16_GRID") ? atoi(getenv("GGML_AMX_BF16_GRID")) : 1;
        // the grid only (the multi path's 1D split is the same as amx_mm_bf16's, which also handles huge N)
        if (grid_env && !getenv("GGML_AMX_BF16_TIME") && (grid_env >= 2 || dst->ne[0] / 32 < 2 * params->nth)) {
            struct ggml_tensor * d1[1] = { dst };
            amx_mm_bf16_multi(params, d1, 1);
        } else {
            amx_mm_bf16(params, dst);
        }
        return;
    }
    static const int mm_nb_env = getenv("GGML_AMX_MM_NB") ? atoi(getenv("GGML_AMX_MM_NB")) : 0;
    static const int splitk_env = getenv("GGML_AMX_SPLITK") ? atoi(getenv("GGML_AMX_SPLITK")) : 4;
    if (dst->ne[1] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 && splitk_env == 0 && ggml_cpu_ab_pick("mm_nb", mm_nb_env) && amx_mm1_nb(params, dst)) {
        return;
    }
    // M=1 without internal barriers (per-thread input quantization, no split-K): GGML_AMX_MM_FAST=1 (A/B: mm_fast)
    static const int mm_fast_env = getenv("GGML_AMX_MM_FAST") ? atoi(getenv("GGML_AMX_MM_FAST")) : 0;
    if (dst->ne[1] == 1 && ggml_cpu_ab_pick("mm_fast", mm_fast_env) && amx_mm1_fast_ok(&dst, 1)) {
        amx_mm1_fast(params, &dst, 1);
        return;
    }
    struct ggml_tensor * src0 = dst->src[0];
    struct ggml_tensor * src1 = dst->src[1];

    const enum ggml_type TYPE = src0->type;

    // f16 only has avx512 kernels for now,
    // amx kernels will be added once 6th gen xeon is released.
    const bool is_floating_type = TYPE == GGML_TYPE_F16;

    const int M = dst->ne[1];
    const int N = dst->ne[0];
    const int K = src0->ne[0];
    const int ldc = dst->nb[1] / dst->nb[0];

    const int64_t ne2 = dst->ne[2];
    const int64_t n_batch = ne2 * dst->ne[3];

    if (is_floating_type) {
        constexpr int BLOCK_M = 4;
        constexpr int BLOCK_N = 6;
        const int MB = div_up(M, BLOCK_M);
        const int NB = div_up(N, BLOCK_N);

        parallel_for_ggml(params, n_batch * MB * NB, [&](int begin, int end) {
            GGML_DISPATCH_FLOATING_TYPES(TYPE, [&] {
                for (int i = begin; i < end; ++i) {
                    int batch_idx = i / (MB * NB);
                    int remaining = i % (MB * NB);
                    int mb = remaining / NB;
                    int nb = remaining % NB;

                    int64_t src0_offset = 0;
                    int64_t src1_offset = ggml_batch_offset(src1, batch_idx, ne2);
                    int64_t dst_offset  = ggml_batch_offset(dst,  batch_idx, ne2);

                    int mb_start = mb * BLOCK_M;
                    int mb_size = std::min(BLOCK_M, M - mb_start);
                    int nb_start = nb * BLOCK_N;
                    int nb_size = std::min(BLOCK_N, N - nb_start);

                    switch (mb_size << 4 | nb_size) {
                        case 0x12: LAUNCH_TINYGEMM_KERNEL_AVX(1, 2); break;
                        case 0x14: LAUNCH_TINYGEMM_KERNEL_AVX(1, 4); break;
                        case 0x16: LAUNCH_TINYGEMM_KERNEL_AVX(1, 6); break;
                        case 0x22: LAUNCH_TINYGEMM_KERNEL_AVX(2, 2); break;
                        case 0x24: LAUNCH_TINYGEMM_KERNEL_AVX(2, 4); break;
                        case 0x26: LAUNCH_TINYGEMM_KERNEL_AVX(2, 6); break;
                        case 0x32: LAUNCH_TINYGEMM_KERNEL_AVX(3, 2); break;
                        case 0x34: LAUNCH_TINYGEMM_KERNEL_AVX(3, 4); break;
                        case 0x36: LAUNCH_TINYGEMM_KERNEL_AVX(3, 6); break;
                        case 0x42: LAUNCH_TINYGEMM_KERNEL_AVX(4, 2); break;
                        case 0x44: LAUNCH_TINYGEMM_KERNEL_AVX(4, 4); break;
                        case 0x46: LAUNCH_TINYGEMM_KERNEL_AVX(4, 6); break;
                        default: fprintf(stderr, "Unexpected block size!\n");
                    }
                }
            });
        });
        return;
    }

    // pointer to work space, used convert A from float to quantized type
    void * wdata = params->wdata;

    //TODO: performance improvement: merge quant A
 // if (params->ith == 0) {
        GGML_DISPATCH_QTYPES(TYPE, [&] {
            const size_t row_size_A = K / blck_size * sizeof(vec_dot_type);
            const size_t desired_wsize = n_batch * M * row_size_A;
            if (params->wsize < desired_wsize) {
                GGML_ABORT("insufficient work space size");
            }

            // Q4_0, Q4_1, Q8_0 handles 1 TILE_K per blck_size
            // Q4_K, Q5_K, Q6_K, IQ4_XS handles 8 TILE_K per blck_size
            GGML_ASSERT(TILE_K == blck_size || TILE_K * 8 == blck_size);

            // fewer rows than threads (decode): split each row into S block ranges instead of leaving threads idle
            const int KBq = K / blck_size;
            const int R = n_batch * M;
            const int S = std::max(1, std::min(params->nth / R, KBq / 8));
            parallel_for_ggml(params, R * S, [&](int begin, int end) {
                for (int it = begin; it < end; ++it) {
                    int idx = it / S, p = it % S;
                    int batch_idx = idx / M;
                    int m         = idx % M;
                    int kb0 = (int) ((int64_t) p * KBq / S), kb1 = (int) ((int64_t) (p + 1) * KBq / S);
                    int64_t src1_offset = ggml_batch_offset(src1, batch_idx, ne2);
                    const float * A_data = (const float *)((const char *)src1->data + src1_offset);
                    char * wdata_batch = (char *)wdata + batch_idx * M * row_size_A;
                    from_float<vec_dot_type>(A_data + m * K + kb0 * blck_size, wdata_batch + m * row_size_A + kb0 * sizeof(vec_dot_type), (kb1 - kb0) * blck_size);
                }
            });
        });
 // }

    // M == 1, or 2..4 rows of Q8_0 (VNNI multi-row kernel): N blocks of 64, K optionally split
    const bool vnni_path = M == 1 || (M <= 4 && TYPE == GGML_TYPE_Q8_0 && N % 64 == 0);
    constexpr int kTilesN = 4;
    const int NB_vnni = div_up(N, TILE_N * kTilesN);
    // NOTE: one process-wide scratch buffer; fine while a single graph computes at a time
    static std::vector<float> partial;
    int KS = 1;
    if (vnni_path) {
        GGML_DISPATCH_QTYPES(TYPE, [&] {
            const int KB = K / blck_size;
            const int work = (int) n_batch * NB_vnni;
            // GGML_AMX_SPLITK = target work items per thread (default 4); 0 = split only when items < threads; -1 = never
            // (GGML_CPU_AB=nosplitk switches to -1 on alternate graphs)
            static const int items_per_thread = getenv("GGML_AMX_SPLITK") ? atoi(getenv("GGML_AMX_SPLITK")) : 4;
            const int target = std::max(1, items_per_thread) * params->nth;
            if (items_per_thread < 0 || ggml_cpu_ab_pick("nosplitk", 0)) {
                // no split
            } else if (items_per_thread == 0 ? work < params->nth : work < target) {
                KS = std::max(1, std::min(items_per_thread == 0 ? params->nth / work : (target + work - 1) / work, KB / 8));
            }
        });
        // thread 0 grows the scratch buffer before the quantization barrier, so no extra barrier is needed
        if (KS > 1 && params->ith == 0 && partial.size() < (size_t) KS * n_batch * M * N) {
            partial.resize((size_t) KS * n_batch * M * N);
        }
    }

    ggml_barrier(params->threadpool);

    if (vnni_path) {
        constexpr int BLOCK_N = TILE_N * kTilesN;
        const int NB = NB_vnni;

        // few N blocks (e.g. qwen4exp hc [10240,320] -> 5 blocks) leave threads idle or unbalanced:
        // also split K into KS slices (>= 8 blocks each), write partial sums, reduce after a barrier
        parallel_for_ggml(params, n_batch * NB * KS, [&](int begin, int end) {
            GGML_DISPATCH_QTYPES(TYPE, [&] {
                const int KB = K / blck_size;
                const int TILE_SIZE = get_tile_size<type>();
                const int row_size_A = KB * sizeof(vec_dot_type);
                for (int i = begin; i < end; ++i) {
                    int ks = i % KS;
                    int batch_idx = (i / KS) / NB;
                    int nb = (i / KS) % NB;
                    int kb0 = (int) ((int64_t) ks * KB / KS);
                    int kb1 = (int) ((int64_t) (ks + 1) * KB / KS);

                    int64_t src0_offset = 0;
                    int64_t dst_offset  = ggml_batch_offset(dst,  batch_idx, ne2);
                    const char * wdata_batch = (const char *)wdata + batch_idx * M * row_size_A;

                    int nb_start = nb * BLOCK_N;
                    int nb_size = std::min(BLOCK_N, N - nb_start); // 32, 64, 96
                    float * out_c = KS > 1 ? partial.data() + ((size_t) ks * n_batch + batch_idx) * M * N + nb_start
                                           : (float *)((char *) dst->data + dst_offset) + nb_start;
                    const int ldc_c = KS > 1 ? N : ldc;

                    if (M > 1) {
                        if constexpr (std::is_same<type, block_q8_0>::value) {
                            tinygemm_kernel_vnni_q8_0_m<kTilesN>(M, KB, kb0, kb1, wdata_batch,
                                (const char *)src0->data + PACKED_INDEX(nb * kTilesN, 0, KB, TILE_SIZE), out_c, ldc_c);
                        }
                        continue;
                    }

                    switch (nb_size) {
                        //case 160: LAUNCH_TINYGEMM_KERNEL_VNNI(160); break;
                        case 128: LAUNCH_TINYGEMM_KERNEL_VNNI(128); break;
                        case 96: LAUNCH_TINYGEMM_KERNEL_VNNI(96); break;
                        case 64: LAUNCH_TINYGEMM_KERNEL_VNNI(64); break;
                        case 32: LAUNCH_TINYGEMM_KERNEL_VNNI(32); break;
                        default: fprintf(stderr, "Unexpected n block size!\n");
                    }
                }
            });
        });
        if (KS > 1) {
            ggml_barrier(params->threadpool);
            parallel_for_ggml(params, n_batch * M * N, [&](int begin, int end) {
                for (int j = begin; j < end; ++j) {
                    const int64_t batch_idx = j / ((int64_t) M * N), m = (j / N) % M, n = j % N;
                    float acc = 0.0f;
                    for (int ks = 0; ks < KS; ++ks) {
                        acc += partial[(((size_t) ks * n_batch + batch_idx) * M + m) * N + n];
                    }
                    ((float *)((char *) dst->data + ggml_batch_offset(dst, batch_idx, ne2)))[m * ldc + n] = acc;
                }
            });
        }
        return;
    }

    // handle 4 tiles at a tile
    constexpr int BLOCK_M = TILE_M * 2;
    constexpr int BLOCK_N = TILE_N * 2;
    const int MB = div_up(M, BLOCK_M);
    const int NB = div_up(N, BLOCK_N);

    parallel_for_ggml(params, n_batch * MB * NB, [&](int begin, int end) {
        // init tile config for each thread
        ggml_tile_config_init();

        GGML_DISPATCH_QTYPES(TYPE, [&] {
            const int KB = K / blck_size;
            const int TILE_SIZE = get_tile_size<type>();
            const int row_size_A = KB * sizeof(vec_dot_type);

            for (int i = begin; i < end; ++i) {
                int batch_idx = i / (MB * NB);
                int remaining = i % (MB * NB);
                int mb = remaining / NB;
                int nb = remaining % NB;

                int64_t src0_offset = 0;
                int64_t dst_offset  = ggml_batch_offset(dst,  batch_idx, ne2);
                const char * wdata_batch = (const char *)wdata + batch_idx * M * row_size_A;

                int mb_start = mb * BLOCK_M;
                int mb_size = std::min(BLOCK_M, M - mb_start);
                int nb_start = nb * BLOCK_N;
                int nb_size = BLOCK_N;

                tinygemm_kernel_amx<vec_dot_type, type, float, blck_size>(
                    mb_size, nb_size, KB,
                    wdata_batch + mb_start * row_size_A,
                    (const char *)src0->data + src0_offset + PACKED_INDEX(nb * 2, 0, KB, TILE_SIZE),
                    (float *)((char *) dst->data + dst_offset) + mb_start * ldc + nb_start, ldc);
            }
        });
    });
}

// MoE expert matmul: dst[:, slot, t] = W[ids[slot, t]] @ src1[:, slot % ne11, t]
// src0: experts {K, N, E} packed per expert, src1: {K, ne11, n_tokens} f32, ids: {n_used, n_tokens} i32
// Barrier-free MUL_MAT_ID for few rows (decode, MTP verify), for nw sibling ops that share src1 and ids
// (e.g. ffn gate and up): every thread builds the tiny expert layout itself, quantizes only the rows of its
// own work items into a private buffer and writes dst directly. Returns false (nothing done) when the rows
// do not fit the VNNI kernels; the decision depends only on ids, so all threads agree.
// shared expert computed as one more expert of the same op: dense weights of the same shape as one routed
// expert, one input row (src), output either a swiglu row (glu, with two weights) or a plain row (dst)
struct amx_shared_expert {
    const struct ggml_tensor * w[2];
    const float * src;
    float * dst;
    float * glu;
};

static bool amx_mmid_fast(const ggml_compute_params * params, struct ggml_tensor * const * dsts, int nw, struct ggml_tensor * glu = nullptr,
                          const amx_shared_expert * shx = nullptr) {
    const struct ggml_tensor * src0 = dsts[0]->src[0];
    const struct ggml_tensor * src1 = dsts[0]->src[1];
    const struct ggml_tensor * ids  = dsts[0]->src[2];
    const enum ggml_type TYPE = src0->type;
    const int K = src0->ne[0], N = src0->ne[1], E = src0->ne[2];
    const int n_used = ids->ne[0], n_tok = ids->ne[1], R = n_used * n_tok;
    // per-thread quantization repeats work as rows grow: measured +5-7% slower on the 4-token MTP verify,
    // so by default only single-token batches (GGML_AMX_MMID_FAST_TOK = max tokens)
    static const int max_tok = getenv("GGML_AMX_MMID_FAST_TOK") ? atoi(getenv("GGML_AMX_MMID_FAST_TOK")) : 1;
    if (n_tok > max_tok || R > 64 || N % 16 != 0) {
        return false;
    }
    auto vnni_rows = [&](int m) { return m == 1 || (m <= 4 && TYPE == GGML_TYPE_Q8_0); };

    int32_t ue[64], um[64], urow[64][4];
    int nu = 0;
    for (int t = 0; t < n_tok; ++t) {
        const int32_t * id = (const int32_t *) ((const char *) ids->data + t * ids->nb[1]);
        for (int s = 0; s < n_used; ++s) {
            GGML_ASSERT(id[s] >= 0 && id[s] < E);
            int j = 0;
            while (j < nu && ue[j] != id[s]) j++;
            if (j == nu) { ue[nu] = id[s]; um[nu] = 0; nu++; }
            if (um[j] == 4) return false;
            urow[j][um[j]++] = t * n_used + s;
        }
    }
    for (int j = 0; j < nu; ++j) {
        if (!vnni_rows(um[j])) return false;
    }
    // the shared expert is entry nu (one row)
    const int nent = nu + (shx ? 1 : 0);

    return GGML_DISPATCH_QTYPES(TYPE, [&] {
        const int KB = K / blck_size;
        const int TILE_SIZE = get_tile_size<type>();
        const int row_size_A = KB * sizeof(vec_dot_type);
        const size_t packed_size = (size_t) N * get_row_size<type, blck_size>(K);

        // column block 16/32/64 minimizing the busiest thread's columns; ties to the narrower block
        static const int bn_env = getenv("GGML_AMX_MMID_BN") ? atoi(getenv("GGML_AMX_MMID_BN")) : 0;
        int BN = 16;
        if (bn_env > 0 && N % bn_env == 0) {
            BN = bn_env;
        } else {
            int64_t best = INT64_MAX;
            for (int bn : { 16, 32, 64 }) {
                if (N % bn) continue;
                const int64_t cost = div_up((int64_t) nw * nent * (N / bn), (int64_t) params->nth) * bn;
                if (cost < best) { best = cost; BN = bn; }
            }
        }
        const int per = N / BN;
        int ib, ie;
        // with glu (gate, up, swiglu fused): one item computes both weights for its columns and writes silu(g)*u
        const int nwi = glu ? 1 : nw;
        balance211(nwi * nent * per, params->nth, params->ith, ib, ie);

        thread_local std::vector<char> qa_l;
        if (qa_l.size() < (size_t) 4 * row_size_A) qa_l.resize((size_t) 4 * row_size_A);
        float c_l[4 * 64], c_g[4 * 64];
        const float * cached[4] = { nullptr, nullptr, nullptr, nullptr };
        int cached_m = 0;

        // items ordered (expert, weight, column block): a thread's run covers few experts, so the
        // quantized rows are reused across gate/up of the same expert
        for (int i = ib; i < ie; ++i) {
            const int j = i / (nwi * per), w = (i / per) % nwi, nb = i % per;
            const bool sh = j == nu;
            const int M = sh ? 1 : um[j];
            const float * src[4];
            bool same = M == cached_m;
            for (int m = 0; m < M; ++m) {
                if (sh) {
                    src[m] = shx->src;
                } else {
                    const int t = urow[j][m] / n_used, s = urow[j][m] % n_used;
                    src[m] = (const float *) ((const char *) src1->data + (s % src1->ne[1]) * src1->nb[1] + t * src1->nb[2]);
                }
                same = same && src[m] == cached[m];
            }
            if (!same) {
                for (int m = 0; m < M; ++m) {
                    from_float<vec_dot_type>(src[m], qa_l.data() + (size_t) m * row_size_A, K);
                    cached[m] = src[m];
                }
                cached_m = M;
            }
            // which = 0/1: dsts[which] (gate/up or the single weight), 2: glu
            auto row_of = [&](int which, int m) {
                if (sh) {
                    return (which == 2 ? shx->glu : shx->dst) + nb * BN;
                }
                struct ggml_tensor * t = which == 2 ? glu : dsts[which];
                const int tk = urow[j][m] / n_used, s = urow[j][m] % n_used;
                return (float *) ((char *) t->data + s * t->nb[1] + tk * t->nb[2]) + nb * BN;
            };
            // compute weight w's block for the M rows into C (ldc), M == 1 straight into dst when not fusing
            auto block = [&](int w, float * C, int ldc) {
                const char * B = (sh ? (const char *) shx->w[w]->data : (const char *) dsts[w]->src[0]->data + ue[j] * packed_size) + PACKED_INDEX(nb * (BN / TILE_N), 0, KB, TILE_SIZE);
                if (M == 1) {
                    switch (BN) {
                        case 64: tinygemm_kernel_vnni<vec_dot_type, type, float, 1, 64, blck_size>::apply(KB, qa_l.data(), B, C, ldc); break;
                        case 32: tinygemm_kernel_vnni<vec_dot_type, type, float, 1, 32, blck_size>::apply(KB, qa_l.data(), B, C, ldc); break;
                        default: tinygemm_kernel_vnni<vec_dot_type, type, float, 1, 16, blck_size>::apply(KB, qa_l.data(), B, C, ldc); break;
                    }
                } else if constexpr (std::is_same<type, block_q8_0>::value) {
                    switch (BN) {
                        case 64: tinygemm_kernel_vnni_q8_0_m<4>(M, KB, 0, KB, qa_l.data(), B, C, ldc); break;
                        case 32: tinygemm_kernel_vnni_q8_0_m<2>(M, KB, 0, KB, qa_l.data(), B, C, ldc); break;
                        default: tinygemm_kernel_vnni_q8_0_m<1>(M, KB, 0, KB, qa_l.data(), B, C, ldc); break;
                    }
                }
            };
            if (glu) {
                block(0, c_g, BN);
                block(1, c_l, BN);
                for (int m = 0; m < M; ++m) {
                    ggml_vec_swiglu_f32(BN, row_of(2, m), c_g + m * BN, c_l + m * BN);
                }
            } else if (M == 1) {
                block(w, row_of(w, 0), N);
            } else {
                block(w, c_l, BN);
                for (int m = 0; m < M; ++m) {
                    memcpy(row_of(w, m), c_l + m * BN, BN * sizeof(float));
                }
            }
        }
        return true;
    });
}

// Barrier-free M=1 MUL_MAT for nw siblings sharing src1 (each thread quantizes the input row itself, no split-K).
// Callers check amx_mm1_fast_ok first.
// a sibling weight in a plain (non-AMX) Q8_0 buffer, e.g. too few columns for AMX packing (qwen4exp ssm_alpha/beta,
// hc inject): computed row by row with ggml's q8_0 dot product on the same quantized input
static bool amx_is_plain_q8_0(const struct ggml_tensor * w) {
    return w->type == GGML_TYPE_Q8_0 && (!w->buffer || ggml_backend_buffer_get_type(w->buffer) != ggml_backend_amx_buffer_type()) &&
        ggml_is_contiguous(w);
}
static bool amx_mm1_fast_ok(struct ggml_tensor * const * dsts, int nw) {
    const struct ggml_tensor * a = dsts[0]->src[0];
    if (!qtype_has_amx_kernels(a->type)) return false;
    if (!a->buffer || ggml_backend_buffer_get_type(a->buffer) != ggml_backend_amx_buffer_type()) return false;
    const bool q8_input = a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_Q4_0;  // input quantized as q8_0
    for (int w = 0; w < nw; ++w) {
        const struct ggml_tensor * d = dsts[w];
        const struct ggml_tensor * w0 = d->src[0];
        if (d->op != GGML_OP_MUL_MAT || w0->ne[0] != a->ne[0] || d->src[1] != dsts[0]->src[1]) return false;
        if (d->ne[1] != 1 || d->ne[2] != 1 || d->ne[3] != 1 || d->type != GGML_TYPE_F32) return false;
        if (w > 0 && q8_input && amx_is_plain_q8_0(w0)) continue;
        if (w0->type != a->type || w0->ne[1] % 16 != 0) return false;
        if (!w0->buffer || ggml_backend_buffer_get_type(w0->buffer) != ggml_backend_amx_buffer_type()) return false;
    }
    return dsts[0]->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(dsts[0]->src[1]);
}
static void amx_mm1_fast(const ggml_compute_params * params, struct ggml_tensor * const * dsts, int nw, struct ggml_tensor * glu) {
    const struct ggml_tensor * src1 = dsts[0]->src[1];
    const int K = dsts[0]->src[0]->ne[0];
    const enum ggml_type TYPE = dsts[0]->src[0]->type;
    GGML_DISPATCH_QTYPES(TYPE, [&] {
        const int KB = K / blck_size;
        const int TILE_SIZE = get_tile_size<type>();
        const int row_size_A = KB * sizeof(vec_dot_type);
        // with glu (gate, up, swiglu fused) an item covers the same columns of both weights
        const int nwi = glu ? 1 : nw;
        auto plain = [&](int w) { return w > 0 && amx_is_plain_q8_0(dsts[w]->src[0]); };
        int64_t cols = 0;
        for (int w = 0; w < nwi; ++w) if (!plain(w)) cols += dsts[w]->ne[0];
        int BN = 16;
        {
            int64_t best = INT64_MAX;
            for (int bn : { 16, 32, 64 }) {
                bool ok = true;
                for (int w = 0; w < nw; ++w) ok = ok && (plain(w) || dsts[w]->ne[0] % bn == 0);
                if (!ok) continue;
                const int64_t cost = div_up(cols / bn, (int64_t) params->nth) * bn;
                if (cost < best) { best = cost; BN = bn; }
            }
        }
        // plain q8_0 weights: one item per 16 rows, after the AMX column blocks
        int n_items = (int) (cols / BN);
        for (int w = 0; w < nwi; ++w) if (plain(w)) n_items += (int) div_up(dsts[w]->ne[0], (int64_t) 16);
        int ib, ie;
        balance211(n_items, params->nth, params->ith, ib, ie);
        if (ib >= ie) return;
        thread_local std::vector<char> qa_l;
        if (qa_l.size() < (size_t) row_size_A) qa_l.resize(row_size_A);
        from_float<vec_dot_type>((const float *) src1->data, qa_l.data(), K);
        auto block = [&](int w, int nb, float * C) {
            const char * B = (const char *) dsts[w]->src[0]->data + PACKED_INDEX(nb * (BN / TILE_N), 0, KB, TILE_SIZE);
            switch (BN) {
                case 64: tinygemm_kernel_vnni<vec_dot_type, type, float, 1, 64, blck_size>::apply(KB, qa_l.data(), B, C, 0); break;
                case 32: tinygemm_kernel_vnni<vec_dot_type, type, float, 1, 32, blck_size>::apply(KB, qa_l.data(), B, C, 0); break;
                default: tinygemm_kernel_vnni<vec_dot_type, type, float, 1, 16, blck_size>::apply(KB, qa_l.data(), B, C, 0); break;
            }
        };
        float c_g[64], c_u[64];
        for (int i = ib; i < ie; ++i) {
            int w = 0, nb = i;
            auto blocks = [&](int k) { return plain(k) ? 0 : (int) (dsts[k]->ne[0] / BN); };
            while (w < nwi && nb >= blocks(w)) { nb -= blocks(w); w++; }
            if (w == nwi) {
                // plain q8_0 rows
                w = 0;
                while (!plain(w)) w++;
                while (nb >= (int) div_up(dsts[w]->ne[0], (int64_t) 16)) { nb -= (int) div_up(dsts[w]->ne[0], (int64_t) 16); w++; while (!plain(w)) w++; }
                const struct ggml_tensor * W = dsts[w]->src[0];
                const int r0 = nb * 16, r1 = std::min<int>(r0 + 16, (int) dsts[w]->ne[0]);
                for (int r = r0; r < r1; ++r) {
                    ggml_vec_dot_q8_0_q8_0(K, (float *) dsts[w]->data + r, 0, (const char *) W->data + r * W->nb[1], 0, qa_l.data(), 0, 1);
                }
                continue;
            }
            if (glu) {
                block(0, nb, c_g);
                block(1, nb, c_u);
                ggml_vec_swiglu_f32(BN, (float *) glu->data + nb * BN, c_g, c_u);
            } else {
                block(w, nb, (float *) dsts[w]->data + nb * BN);
            }
        }
    });
}

// sibling fusion entry points for the CPU graph loop (adjacent MUL_MATs / MUL_MAT_IDs sharing src1, and ids)

// prefill siblings: dense Q8_0 matmuls reading the same input (qwen4exp attn_qkv + attn_gate, shared expert
// gate + up) as one bf16 matmul: A converted once, the strips of all weights numbered together and the
// (strip, 32-row block) items shared out evenly, row blocks outermost. GGML_AMX_BF16_SIB=0 disables (A/B: bf16sib)
static void amx_mm_bf16_multi(const ggml_compute_params * params, struct ggml_tensor * const * dsts, int nw);
static bool amx_mm_bf16_multi_ok(struct ggml_tensor * const * dsts, int nw) {
    static const int bf16_env = getenv("GGML_AMX_BF16") ? atoi(getenv("GGML_AMX_BF16")) : 0;
    static const int sib_env  = getenv("GGML_AMX_BF16_SIB") ? atoi(getenv("GGML_AMX_BF16_SIB")) : 1;
    if (!bf16_env || !sib_env || nw < 2 || nw > 4) return false;
    const struct ggml_tensor * x = dsts[0]->src[1];
    for (int w = 0; w < nw; ++w) {
        const struct ggml_tensor * d = dsts[w], * a = d->src[0];
        if (d->op != GGML_OP_MUL_MAT || d->src[1] != x || a->type != GGML_TYPE_Q8_0 || a->ne[0] != dsts[0]->src[0]->ne[0]) return false;
        if (!a->buffer || ggml_backend_buffer_get_type(a->buffer) != ggml_backend_amx_buffer_type()) return false;
        if (d->ne[0] % 32 || d->ne[1] < 32 || d->ne[2] != 1 || d->ne[3] != 1 || d->type != GGML_TYPE_F32 || d->nb[0] != sizeof(float)) return false;
    }
    return x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && dsts[0]->src[0]->ne[0] % 32 == 0;
}

static void amx_mm_bf16_multi(const ggml_compute_params * params, struct ggml_tensor * const * dsts, int nw) {
    const struct ggml_tensor * src1 = dsts[0]->src[1];
    const int M = dsts[0]->ne[1], K = dsts[0]->src[0]->ne[0], KB = K / QK8_0, Mp = GGML_PAD(M, 32), MB = Mp / 32;
    const int TILE_SIZE = get_tile_size<block_q8_0>();
    int off[5] = {0};
    for (int w = 0; w < nw; ++w) off[w + 1] = off[w] + (int) (dsts[w]->ne[0] / 32);
    const int NT = off[nw];
    const size_t a_bytes = GGML_PAD((size_t) Mp * K * sizeof(ggml_bf16_t), 4096);
    const size_t aoff = amx_ring_get(params, a_bytes);
    ggml_bf16_t * A = (ggml_bf16_t *) ((char *) params->wdata + aoff);
    {
        int rb, re;
        balance211(Mp, params->nth, params->ith, rb, re);
        for (int r = rb; r < re; ++r) {
            ggml_bf16_t * a = A + (size_t) r * K;
            if (r >= M) { memset(a, 0, K * sizeof(ggml_bf16_t)); continue; }
            const float * x = (const float *) ((const char *) src1->data + r * src1->nb[1]);
            for (int k = 0; k < K; k += 32) {
                _mm512_storeu_si512((__m512i *) (a + k), (__m512i) _mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + k + 16), _mm512_loadu_ps(x + k)));
            }
            amx_demote(a, (size_t) K * sizeof(ggml_bf16_t));
        }
    }
    ggml_barrier(params->threadpool);
    amx_ring_commit(params, aoff, a_bytes);

    // 2D grid (GGML_AMX_BF16_GRID=1, default): thread = rows [m0, m1) x strips [s0, s1). Every thread reading
    // all of A (1D) was bound by the aggregate L3 -> core traffic (~350-400 GB/s for 128 threads: attn_qkv reads
    // 10 MB of A per thread). Each thread dequantizes its own strips K-chunk by chunk (KC k-blocks), keeps the
    // partial sums of its (row block, strip) tiles in a private buffer and writes them at the end.
    static const int grid_env = getenv("GGML_AMX_BF16_GRID") ? atoi(getenv("GGML_AMX_BF16_GRID")) : 1;
    // with at least 2 strips per thread the 1D split is faster (attn_qkv 30.5 vs 27.9 TFLOPS), with fewer the grid
    // (ssm_out 19.2 -> 27.7, hc_down 4.8 -> 9.1). GGML_AMX_BF16_GRID=2 uses the grid for every shape
    if (ggml_cpu_ab_pick("bf16grid", grid_env) && (grid_env >= 2 || NT < 2 * params->nth)) {
        const int nth = params->nth;
        int RG = 1;
        double best = 1e300;
        for (int rg = 1; rg <= nth && rg <= MB; ++rg) {
            if (nth % rg) continue;
            const int cg = nth / rg;
            const double rows = (double) ((MB + rg - 1) / rg), strips = (double) ((NT + cg - 1) / cg);
            if (strips > 64 || rows * strips * 4096 > (1 << 20)) continue;
            // cycles per thread, measured on Xeon 6980P (128 threads): bytes written by other cores (A) or read
            // from memory (Q8_0 B, 608 B per tile) arrive at ~5.6 GB/s per thread = 0.36 cycles / byte; dequant
            // ~150 cycles / tile; tdpbf16ps ~66 cycles with operands in L2 (scripts/xread_bench.cpp, amx_tilebench.cpp)
            const double cost = 0.36 * (rows * 32 * K * 2 + strips * KB * 2 * 608.0) + strips * KB * 2 * 150.0 + rows * strips * KB * 4 * 66.0;
            if (cost < best) { best = cost; RG = rg; }
        }
        const int CG = nth / RG, rgi = params->ith / CG, cgi = params->ith % CG;
        static int grid_dbg = getenv("GGML_AMX_BF16_GRID_DBG") ? atoi(getenv("GGML_AMX_BF16_GRID_DBG")) : 0;
        if (grid_dbg && params->ith == 0) fprintf(stderr, "bf16grid M=%d K=%d NT=%d strips: RG=%d CG=%d\n", M, K, NT, RG, CG);
        const int m0 = (int) ((int64_t) rgi * MB / RG), m1 = (int) ((int64_t) (rgi + 1) * MB / RG);
        const int s0 = (int) ((int64_t) cgi * NT / CG), s1 = (int) ((int64_t) (cgi + 1) * NT / CG);
        const int nr = m1 - m0, ns = s1 - s0;
        if (nr <= 0 || ns <= 0) return;
        static const int kc_env = getenv("GGML_AMX_BF16_GRID_KC") ? atoi(getenv("GGML_AMX_BF16_GRID_KC")) : 8;
        const int KC = std::max(1, std::min(kc_env, KB));
        amx_tile_config_bf16();
        thread_local std::vector<ggml_bf16_t> Bc;
        thread_local std::vector<float> Cb;
        if (Bc.size() < (size_t) ns * 2 * KC * 512) Bc.resize((size_t) ns * 2 * KC * 512);
        if (Cb.size() < (size_t) nr * ns * 1024) Cb.resize((size_t) nr * ns * 1024);
        int wof[64], loc[64];
        GGML_ASSERT(ns <= 64);
        for (int si = 0; si < ns; ++si) {
            int w = 0;
            while (s0 + si >= off[w + 1]) ++w;
            wof[si] = w; loc[si] = s0 + si - off[w];
        }
        for (int kc = 0; kc < KB; kc += KC) {
            const int nk = std::min(KC, KB - kc);
            for (int si = 0; si < ns; ++si) {
                const char * W = (const char *) dsts[wof[si]]->src[0]->data;
                for (int t = 0; t < 2; ++t) {
                    for (int k = 0; k < nk; ++k) {
                        amx_dequant_q8_0_tile_bf16(Bc.data() + (((size_t) si * 2 + t) * KC + k) * 512, W + PACKED_INDEX(loc[si] * 2 + t, kc + k, KB, TILE_SIZE));
                    }
                }
            }
            for (int ri = 0; ri < nr; ++ri) {
                const int r = (m0 + ri) * 32;
                for (int si = 0; si < ns; ++si) {
                    float * cp = Cb.data() + ((size_t) ri * ns + si) * 1024;
                    const ggml_bf16_t * B = Bc.data() + (size_t) si * 2 * KC * 512;
                    if (kc == 0) {
                        _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
                    } else {
                        _tile_loadd(4, cp, 128); _tile_loadd(5, cp + 512, 128); _tile_loadd(6, cp + 16, 128); _tile_loadd(7, cp + 528, 128);
                    }
                    for (int k = 0; k < nk; ++k) {
                        _tile_loadd(2, A + (size_t) r * K + (kc + k) * 32, K * sizeof(ggml_bf16_t));
                        _tile_loadd(3, A + (size_t) (r + 16) * K + (kc + k) * 32, K * sizeof(ggml_bf16_t));
                        _tile_loadd(0, B + (size_t) k * 512, 64);
                        _tile_loadd(1, B + ((size_t) KC + k) * 512, 64);
                        _tile_dpbf16ps(4, 2, 0);
                        _tile_dpbf16ps(5, 3, 0);
                        _tile_dpbf16ps(6, 2, 1);
                        _tile_dpbf16ps(7, 3, 1);
                    }
                    _tile_stored(4, cp, 128); _tile_stored(5, cp + 512, 128); _tile_stored(6, cp + 16, 128); _tile_stored(7, cp + 528, 128);
                }
            }
        }
        for (int ri = 0; ri < nr; ++ri) {
            const int r = (m0 + ri) * 32;
            for (int si = 0; si < ns; ++si) {
                const struct ggml_tensor * d = dsts[wof[si]];
                const int ldc = d->nb[1] / sizeof(float);
                float * C = (float *) d->data + (size_t) r * ldc + loc[si] * 32;
                const float * cp = Cb.data() + ((size_t) ri * ns + si) * 1024;
                for (int rr = 0; rr < 32 && r + rr < M; ++rr) memcpy(C + (size_t) rr * ldc, cp + rr * 32, 32 * sizeof(float));
            }
        }
        return;
    }

    int i0, i1;
    balance211(NT * MB, params->nth, params->ith, i0, i1);
    if (i0 >= i1) return;
    const int gA = i0 / MB, gB = (i1 - 1) / MB + 1;
    amx_tile_config_bf16();
    alignas(64) float ctmp[32 * 32];
    thread_local std::vector<ggml_bf16_t> Bm;
    // the thread's strips in groups of up to 16 (huge N, e.g. an output layer: one group after another)
    for (int g0 = gA; g0 < gB; g0 += 16) {
    const int nst = std::min(16, gB - g0);
    if (Bm.size() < (size_t) nst * 2 * KB * 512) Bm.resize((size_t) nst * 2 * KB * 512);
    int wof[16];
    for (int si = 0; si < nst; ++si) {
        const int g = g0 + si;
        int w = 0;
        while (g >= off[w + 1]) ++w;
        wof[si] = w;
        const char * W = (const char *) dsts[w]->src[0]->data;
        for (int t = 0; t < 2; ++t) {
            for (int kb = 0; kb < KB; ++kb) {
                amx_dequant_q8_0_tile_bf16(Bm.data() + (((size_t) si * 2 + t) * KB + kb) * 512, W + PACKED_INDEX((g - off[w]) * 2 + t, kb, KB, TILE_SIZE));
            }
        }
    }
    for (int mb = 0; mb < MB; ++mb) {
        const int r = mb * 32;
        for (int si = 0; si < nst; ++si) {
            const int item = (g0 + si) * MB + mb;
            if (item < i0 || item >= i1) continue;
            const ggml_bf16_t * B = Bm.data() + (size_t) si * 2 * KB * 512;
            _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
            for (int kb = 0; kb < KB; ++kb) {
                _tile_loadd(2, A + (size_t) r * K + kb * 32, K * sizeof(ggml_bf16_t));
                _tile_loadd(3, A + (size_t) (r + 16) * K + kb * 32, K * sizeof(ggml_bf16_t));
                _tile_loadd(0, B + (size_t) kb * 512, 64);
                _tile_loadd(1, B + ((size_t) KB + kb) * 512, 64);
                _tile_dpbf16ps(4, 2, 0);
                _tile_dpbf16ps(5, 3, 0);
                _tile_dpbf16ps(6, 2, 1);
                _tile_dpbf16ps(7, 3, 1);
            }
            const struct ggml_tensor * d = dsts[wof[si]];
            const int ldc = d->nb[1] / sizeof(float);
            float * C = (float *) d->data + (size_t) r * ldc + (g0 + si - off[wof[si]]) * 32;
            if (r + 32 <= M) {
                _tile_stored(4, C, ldc * sizeof(float));
                _tile_stored(5, C + 16 * ldc, ldc * sizeof(float));
                _tile_stored(6, C + 16, ldc * sizeof(float));
                _tile_stored(7, C + 16 * ldc + 16, ldc * sizeof(float));
            } else {
                _tile_stored(4, ctmp, 32 * sizeof(float));
                _tile_stored(5, ctmp + 16 * 32, 32 * sizeof(float));
                _tile_stored(6, ctmp + 16, 32 * sizeof(float));
                _tile_stored(7, ctmp + 16 * 32 + 16, 32 * sizeof(float));
                for (int rr = 0; rr < M - r; ++rr) memcpy(C + (size_t) rr * ldc, ctmp + rr * 32, 32 * sizeof(float));
            }
        }
    }
    }
}

extern "C" int ggml_cpu_amx_siblings_ok(struct ggml_tensor * const * dsts, int nw) {
    if (dsts[0]->op == GGML_OP_MUL_MAT) {
        return amx_mm1_fast_ok(dsts, nw) || amx_mm_bf16_multi_ok(dsts, nw);
    }
    if (dsts[0]->op != GGML_OP_MUL_MAT_ID) return 0;
    const struct ggml_tensor * a = dsts[0]->src[0];
    for (int w = 0; w < nw; ++w) {
        const struct ggml_tensor * d = dsts[w], * w0 = d->src[0];
        if (d->op != GGML_OP_MUL_MAT_ID || d->src[1] != dsts[0]->src[1] || d->src[2] != dsts[0]->src[2]) return 0;
        if (w0->type != a->type || w0->ne[0] != a->ne[0] || w0->ne[1] != a->ne[1] || w0->ne[2] != a->ne[2]) return 0;
        if (!w0->buffer || ggml_backend_buffer_get_type(w0->buffer) != ggml_backend_amx_buffer_type()) return 0;
    }
    return qtype_has_amx_kernels(a->type);
}
// routed experts + shared expert in one op. kind 0: nodes = exp gate, exp up, exp swiglu, sh gate, sh up, sh swiglu;
// kind 1: nodes = exp down, sh down. Checked by ggml_cpu_amx_moe_shared_ok.
static bool amx_dense_like_expert(const struct ggml_tensor * mm, const struct ggml_tensor * mmid) {
    const struct ggml_tensor * w = mm->src[0], * we = mmid->src[0];
    return mm->op == GGML_OP_MUL_MAT && w->type == we->type && w->ne[0] == we->ne[0] && w->ne[1] == we->ne[1] &&
        w->buffer && ggml_backend_buffer_get_type(w->buffer) == ggml_backend_amx_buffer_type() &&
        mm->ne[1] == 1 && mm->ne[2] == 1 && mm->ne[3] == 1 && mm->type == GGML_TYPE_F32 &&
        mm->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(mm->src[1]);
}
extern "C" int ggml_cpu_amx_moe_shared_ok(struct ggml_tensor * const * n, int kind) {
    if (kind == 0) {
        return n[0]->op == GGML_OP_MUL_MAT_ID && amx_dense_like_expert(n[3], n[0]) && amx_dense_like_expert(n[4], n[1]) &&
            n[3]->src[1] == n[4]->src[1];
    }
    return n[0]->op == GGML_OP_MUL_MAT_ID && amx_dense_like_expert(n[1], n[0]) && ggml_cpu_amx_siblings_ok(n, 1);
}
extern "C" void ggml_cpu_amx_moe_shared(const struct ggml_compute_params * params, struct ggml_tensor * const * n, int kind) {
    amx_shared_expert shx;
    if (kind == 0) {
        shx = { { n[3]->src[0], n[4]->src[0] }, (const float *) n[3]->src[1]->data, nullptr, (float *) n[5]->data };
        if (amx_mmid_fast(params, n, 2, n[2], &shx)) return;
        ggml_cpu_amx_siblings(params, n, 2, n[2]);
        ggml_barrier(params->threadpool);
        ggml_cpu_amx_siblings(params, n + 3, 2, n[5]);
    } else {
        shx = { { n[1]->src[0], nullptr }, (const float *) n[1]->src[1]->data, (float *) n[1]->data, nullptr };
        if (amx_mmid_fast(params, n, 1, nullptr, &shx)) return;
        ggml_backend_amx_mul_mat_id(params, n[0]);
        ggml_barrier(params->threadpool);
        ggml_backend_amx_mul_mat(params, n[1]);
    }
}

static bool amx_mmid_rows(const ggml_compute_params * params, struct ggml_tensor * const * dsts, int nw, struct ggml_tensor * glu);

// glu: optional swiglu(dsts[0], dsts[1]) node computed in the same pass (gate/up outputs then are not written)
extern "C" void ggml_cpu_amx_siblings(const struct ggml_compute_params * params, struct ggml_tensor * const * dsts, int nw, struct ggml_tensor * glu) {
    if (dsts[0]->op == GGML_OP_MUL_MAT) {
        if (dsts[0]->ne[1] > 1 && amx_mm_bf16_multi_ok(dsts, nw)) {
            amx_mm_bf16_multi(params, dsts, nw);
            if (glu) {
                ggml_barrier(params->threadpool);
                const int nc = glu->ne[0], nr = ggml_nrows(glu);
                const int dr = (nr + params->nth - 1) / params->nth, r0 = std::min(nr, dr * params->ith), r1 = std::min(nr, r0 + dr);
                for (int r = r0; r < r1; ++r) {
                    ggml_vec_swiglu_f32(nc, (float *) ((char *) glu->data + r * glu->nb[1]),
                        (const float *) ((const char *) dsts[0]->data + r * dsts[0]->nb[1]), (const float *) ((const char *) dsts[1]->data + r * dsts[1]->nb[1]));
                }
            }
            return;
        }
        amx_mm1_fast(params, dsts, nw, glu);
        return;
    }
    static const int rows_env = getenv("GGML_AMX_MMID_ROWS") ? atoi(getenv("GGML_AMX_MMID_ROWS")) : 1;
    if (!amx_mmid_fast(params, dsts, nw, glu) && !(ggml_cpu_ab_pick("mmid_rows", rows_env) && amx_mmid_rows(params, dsts, nw, glu))) {
        for (int w = 0; w < nw; ++w) {
            ggml_backend_amx_mul_mat_id(params, dsts[w]);
            ggml_barrier(params->threadpool);
        }
        if (glu) {
            // same per-row swiglu as the GLU op
            const int nc = glu->ne[0], nr = ggml_nrows(glu);
            for (int r = params->ith; r < nr; r += params->nth) {
                ggml_vec_swiglu_f32(nc, (float *) ((char *) glu->data + r * glu->nb[1]),
                    (const float *) ((const char *) dsts[0]->data + r * dsts[0]->nb[1]), (const float *) ((const char *) dsts[1]->data + r * dsts[1]->nb[1]));
            }
        }
    }
}

// MUL_MAT_ID for many rows (prefill, MTP verify), int8 path, for one op or a gate/up pair with its swiglu: one
// counting pass and one quantization of the rows shared by the pair, work items (expert, 32-row block, 32-col block)
// computing both weights, results (or silu(g)*u) written straight to dst rows - no c buffer, no scatter pass.
// GGML_AMX_MMID_ROWS=0 falls back to the previous path (A/B: mmid_rows)
static bool amx_mmid_rows(const ggml_compute_params * params, struct ggml_tensor * const * dsts, int nw, struct ggml_tensor * glu) {
    if (nw == 2 && !glu) return false;
    const struct ggml_tensor * src0 = dsts[0]->src[0];
    const struct ggml_tensor * src1 = dsts[0]->src[1];
    const struct ggml_tensor * ids  = dsts[0]->src[2];
    const enum ggml_type TYPE = src0->type;
    const int K = src0->ne[0], N = src0->ne[1], E = src0->ne[2];
    const int n_used = ids->ne[0], n_tok = ids->ne[1], R = n_used * n_tok;
    if (N % 32 != 0) return false;
    return GGML_DISPATCH_QTYPES(TYPE, [&] {
        const int KB = K / blck_size;
        const int TILE_SIZE = get_tile_size<type>();
        const int row_size_A = KB * sizeof(vec_dot_type);
        const size_t packed_size = (size_t) N * get_row_size<type, blck_size>(K);
        const amx_mmid_layout L = amx_mmid_get_layout(dsts[0], row_size_A);
        // work buffer from the shared ring (see amx_ring_get); GGML_AMX_MMID_RING=0 keeps offset 0 (A/B: mmidring)
        static const int ring_env = getenv("GGML_AMX_MMID_RING") ? atoi(getenv("GGML_AMX_MMID_RING")) : 1;
        const bool ring = ggml_cpu_ab_pick("mmidring", ring_env) != 0;
        const size_t ring_off = ring ? amx_ring_get(params, L.total) : 0;
        char    * wdata  = (char *) params->wdata + ring_off;
        char    * qa     = wdata + L.qa;
        int32_t * counts = (int32_t *) (wdata + L.counts);
        int32_t * offs   = (int32_t *) (wdata + L.offs);
        int32_t * rows   = (int32_t *) (wdata + L.rows);
        int64_t * items  = (int64_t *) (wdata + L.items);
        GGML_ASSERT(params->wsize >= ring_off + L.total);
        const int NB = N / 32;
        auto vnni_rows = [&](int m) { return m == 1 || (m <= 4 && TYPE == GGML_TYPE_Q8_0); };

        if (params->ith == 0) {
            memset(counts, 0, E * sizeof(int32_t));
            for (int t = 0; t < n_tok; ++t) {
                const int32_t * id = (const int32_t *) ((const char *) ids->data + t * ids->nb[1]);
                for (int s = 0; s < n_used; ++s) {
                    GGML_ASSERT(id[s] >= 0 && id[s] < E);
                    counts[id[s]]++;
                }
            }
            offs[0] = 0;
            items[0] = 0;
            for (int e = 0; e < E; ++e) {
                offs[e + 1]  = offs[e] + counts[e];
                items[e + 1] = items[e] + (int64_t) div_up(counts[e], 32) * NB;
            }
            std::vector<int32_t> cur(offs, offs + E);
            for (int t = 0; t < n_tok; ++t) {
                const int32_t * id = (const int32_t *) ((const char *) ids->data + t * ids->nb[1]);
                for (int s = 0; s < n_used; ++s) {
                    rows[cur[id[s]]++] = t * n_used + s;
                }
            }
        }
        ggml_barrier(params->threadpool);
        if (ring) amx_ring_commit(params, ring_off, L.total);  // every thread has its wdata pointer

        parallel_for_ggml(params, R, [&](int begin, int end) {
            for (int r = begin; r < end; ++r) {
                const int t = rows[r] / n_used, s = rows[r] % n_used;
                from_float<vec_dot_type>((const float *) ((const char *) src1->data + (s % src1->ne[1]) * src1->nb[1] + t * src1->nb[2]),
                                         qa + (size_t) r * row_size_A, K);
            }
        });
        ggml_barrier(params->threadpool);

        parallel_for_ggml(params, (int) items[E], [&](int begin, int end) {
            if (begin >= end) return;
            alignas(64) float cg[32 * 32], cu[32 * 32];
            int e = (int) (std::upper_bound(items, items + E + 1, (int64_t) begin) - items) - 1;
            // column block outer, row block inner (GGML_AMX_MMID_NB_OUTER=1, default): a thread runs all row blocks of an
            // expert with each weight block it loads, so a weight block is read once instead of once per row block
            // owner (weights come from memory: ~26 MB per thread per layer at pp2048). A/B: mmidnb
            static const int nbo_env = getenv("GGML_AMX_MMID_NB_OUTER") ? atoi(getenv("GGML_AMX_MMID_NB_OUTER")) : 1;
            const bool nbo = ggml_cpu_ab_pick("mmidnb", nbo_env) != 0;
            for (int i = begin; i < end; ++i) {
                while (items[e + 1] <= i) ++e;
                const int mbe = div_up(counts[e], 32);
                const int mb = nbo ? (int) (i - items[e]) % mbe : (int) (i - items[e]) / NB;
                const int nb = nbo ? (int) (i - items[e]) / mbe : (int) (i - items[e]) % NB;
                const int r0 = offs[e] + mb * 32, mr = std::min(32, offs[e + 1] - r0);
                const char * A = qa + (size_t) r0 * row_size_A;
                auto run = [&](int w, float * C) {
                    const char * B = (const char *) dsts[w]->src[0]->data + e * packed_size + PACKED_INDEX(nb * 2, 0, KB, TILE_SIZE);
                    if (mr == 1) {
                        tinygemm_kernel_vnni<vec_dot_type, type, float, 1, 32, blck_size>::apply(KB, A, B, C, 32);
                    } else if (vnni_rows(mr)) {
                        if constexpr (std::is_same<type, block_q8_0>::value) {
                            tinygemm_kernel_vnni_q8_0_m<2>(mr, KB, 0, KB, A, B, C, 32);
                        }
                    } else {
                        ggml_tile_config_init();
                        tinygemm_kernel_amx<vec_dot_type, type, float, blck_size>(mr, 32, KB, A, B, C, 32);
                    }
                };
                run(0, cg);
                if (glu) run(1, cu);
                struct ggml_tensor * out = glu ? glu : dsts[0];
                for (int m = 0; m < mr; ++m) {
                    const int t = rows[r0 + m] / n_used, s = rows[r0 + m] % n_used;
                    float * y = (float *) ((char *) out->data + s * out->nb[1] + t * out->nb[2]) + nb * 32;
                    if (glu) ggml_vec_swiglu_f32(32, y, cg + m * 32, cu + m * 32);
                    else memcpy(y, cg + m * 32, 32 * sizeof(float));
                }
            }
        });
        return true;
    });
}

// MUL_MAT_ID prefill on AMX-BF16 (see amx_mm_bf16): rows grouped by expert and converted to bf16, one work item per
// (expert, 32-column strip) dequantizes that strip of the expert once and runs all its rows; results go straight
// to dst[:, slot, token] (no scatter pass). Q8_0 experts only.
static void amx_mmid_bf16(const ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids  = dst->src[2];
    const int K = src0->ne[0], N = src0->ne[1], E = src0->ne[2];
    const int n_used = ids->ne[0], n_tok = ids->ne[1], R = n_used * n_tok;
    const int KB = K / QK8_0;
    const int TILE_SIZE = get_tile_size<block_q8_0>();
    const size_t packed_size = (size_t) N * get_row_size<block_q8_0, QK8_0>(K);
    const int NBc = N / 32;

    const amx_mmid_layout L = amx_mmid_get_layout(dst, KB * sizeof(block_q8_0));
    char * wdata = (char *) params->wdata;
    ggml_bf16_t * A  = (ggml_bf16_t *) wdata;
    int32_t * counts = (int32_t *) (wdata + L.counts);
    int32_t * offs   = (int32_t *) (wdata + L.offs);
    int32_t * rows   = (int32_t *) (wdata + L.rows);
    int64_t * items  = (int64_t *) (wdata + L.items);
    GGML_ASSERT(params->wsize >= L.total);

    if (params->ith == 0) {
        memset(counts, 0, E * sizeof(int32_t));
        for (int t = 0; t < n_tok; ++t) {
            const int32_t * id = (const int32_t *) ((const char *) ids->data + t * ids->nb[1]);
            for (int s = 0; s < n_used; ++s) {
                GGML_ASSERT(id[s] >= 0 && id[s] < E);
                counts[id[s]]++;
            }
        }
        offs[0] = 0;
        items[0] = 0;
        for (int e = 0; e < E; ++e) {
            offs[e + 1]  = offs[e] + counts[e];
            items[e + 1] = items[e] + (counts[e] ? NBc : 0);
        }
        std::vector<int32_t> cur(offs, offs + E);
        for (int t = 0; t < n_tok; ++t) {
            const int32_t * id = (const int32_t *) ((const char *) ids->data + t * ids->nb[1]);
            for (int s = 0; s < n_used; ++s) {
                rows[cur[id[s]]++] = t * n_used + s;
            }
        }
    }
    ggml_barrier(params->threadpool);

    // rows in expert order -> bf16 (plus 32 zero rows so tile loads past an expert's last row stay in bounds)
    {
        int rb, re;
        balance211(R + 32, params->nth, params->ith, rb, re);
        for (int r = rb; r < re; ++r) {
            ggml_bf16_t * a = A + (size_t) r * K;
            if (r >= R) { memset(a, 0, K * sizeof(ggml_bf16_t)); continue; }
            const int t = rows[r] / n_used, s = rows[r] % n_used;
            const float * x = (const float *) ((const char *) src1->data + (s % src1->ne[1]) * src1->nb[1] + t * src1->nb[2]);
            int k = 0;
            for (; k + 32 <= K; k += 32) {
                _mm512_storeu_si512((__m512i *) (a + k), (__m512i) _mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + k + 16), _mm512_loadu_ps(x + k)));
            }
            for (; k < K; ++k) a[k] = GGML_FP32_TO_BF16(x[k]);
        }
    }
    ggml_barrier(params->threadpool);

    int ib, ie;
    balance211((int) items[E], params->nth, params->ith, ib, ie);
    if (ib >= ie) return;
    amx_tile_config_bf16();
    thread_local std::vector<ggml_bf16_t> Bt;
    if (Bt.size() < (size_t) 2 * KB * 512) Bt.resize((size_t) 2 * KB * 512);
    alignas(64) float ctmp[32 * 32];
    int e = (int) (std::upper_bound(items, items + E + 1, (int64_t) ib) - items) - 1;
    for (int i = ib; i < ie; ++i) {
        while (items[e + 1] <= i) ++e;
        const int cb = (int) (i - items[e]);
        const char * W = (const char *) src0->data + e * packed_size;
        for (int t = 0; t < 2; ++t) {
            for (int kb = 0; kb < KB; ++kb) {
                amx_dequant_q8_0_tile_bf16(Bt.data() + ((size_t) t * KB + kb) * 512, W + PACKED_INDEX(cb * 2 + t, kb, KB, TILE_SIZE));
            }
        }
        for (int r = offs[e]; r < offs[e + 1]; r += 32) {
            const int nr = std::min(32, offs[e + 1] - r);
            _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
            for (int kb = 0; kb < KB; ++kb) {
                _tile_loadd(2, A + (size_t) r * K + kb * 32, K * sizeof(ggml_bf16_t));
                _tile_loadd(0, Bt.data() + (size_t) kb * 512, 64);
                _tile_loadd(1, Bt.data() + ((size_t) KB + kb) * 512, 64);
                _tile_dpbf16ps(4, 2, 0);
                _tile_dpbf16ps(6, 2, 1);
                if (nr > 16) {
                    _tile_loadd(3, A + (size_t) (r + 16) * K + kb * 32, K * sizeof(ggml_bf16_t));
                    _tile_dpbf16ps(5, 3, 0);
                    _tile_dpbf16ps(7, 3, 1);
                }
            }
            _tile_stored(4, ctmp, 32 * sizeof(float));
            _tile_stored(6, ctmp + 16, 32 * sizeof(float));
            if (nr > 16) {
                _tile_stored(5, ctmp + 16 * 32, 32 * sizeof(float));
                _tile_stored(7, ctmp + 16 * 32 + 16, 32 * sizeof(float));
            }
            for (int rr = 0; rr < nr; ++rr) {
                const int t = rows[r + rr] / n_used, s = rows[r + rr] % n_used;
                memcpy((float *) ((char *) dst->data + s * dst->nb[1] + t * dst->nb[2]) + cb * 32, ctmp + rr * 32, 32 * sizeof(float));
            }
        }
    }
}

void ggml_backend_amx_mul_mat_id(const ggml_compute_params * params, struct ggml_tensor * dst) {
    {
        // experts get ~10 rows each at ubatch 512, too few to amortize the dequantization: off by default
        // (measured +11% on pp512), GGML_AMX_BF16_MOE=1 enables
        static const int bf16_env   = getenv("GGML_AMX_BF16_MOE") ? atoi(getenv("GGML_AMX_BF16_MOE")) : 0;
        static const int bf16_min_t = getenv("GGML_AMX_BF16_MIN_M") ? atoi(getenv("GGML_AMX_BF16_MIN_M")) : 32;
        if (dst->src[0]->type == GGML_TYPE_Q8_0 && dst->src[2]->ne[1] >= bf16_min_t && dst->src[1]->type == GGML_TYPE_F32 &&
            dst->src[0]->ne[1] % 32 == 0 && ggml_cpu_ab_pick("bf16_moe", bf16_env)) {
            amx_mmid_bf16(params, dst);
            return;
        }
    }
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids  = dst->src[2];

    const enum ggml_type TYPE = src0->type;
    const int K      = src0->ne[0];
    const int N      = src0->ne[1];
    const int E      = src0->ne[2];
    const int n_used = ids->ne[0];
    const int n_tok  = ids->ne[1];
    const int R      = n_used * n_tok;

    GGML_DISPATCH_QTYPES(TYPE, [&] {
        const int KB          = K / blck_size;
        const int TILE_SIZE   = get_tile_size<type>();
        const int row_size_A  = KB * sizeof(vec_dot_type);
        const size_t packed_size = (size_t) N * get_row_size<type, blck_size>(K);

        const amx_mmid_layout L = amx_mmid_get_layout(dst, row_size_A);
        char    * wdata  = (char *) params->wdata;
        char    * qa     = wdata + L.qa;
        float   * c      = (float   *) (wdata + L.c);
        int32_t * counts = (int32_t *) (wdata + L.counts);
        int32_t * offs   = (int32_t *) (wdata + L.offs);
        int32_t * rows   = (int32_t *) (wdata + L.rows);
        int64_t * items  = (int64_t *) (wdata + L.items);
        int32_t * bn_v   = (int32_t *) (wdata + L.bn);
        GGML_ASSERT(params->wsize >= L.total);

        // one row (M == 1, or 2..4 rows of Q8_0): VNNI kernel over bn_v columns; more rows: AMX tiles of 32 x 32
        auto vnni_rows = [&](int m) { return m == 1 || (m <= 4 && TYPE == GGML_TYPE_Q8_0); };
        auto block_n = [&](int m) { return vnni_rows(m) && N % *bn_v == 0 ? *bn_v : 32; };
        constexpr int BLOCK_M = TILE_M * 2;

        // few rows (decode, MTP verify): barrier-free path, see amx_mmid_fast
        static const bool fast_on = !getenv("GGML_AMX_MMID_FAST") || atoi(getenv("GGML_AMX_MMID_FAST")) != 0;
        struct ggml_tensor * dsts[1] = { dst };
        if (ggml_cpu_ab_pick("mmid_fast", fast_on) && amx_mmid_fast(params, dsts, 1)) {
            return;
        }
        static const int rows_env = getenv("GGML_AMX_MMID_ROWS") ? atoi(getenv("GGML_AMX_MMID_ROWS")) : 1;
        if (ggml_cpu_ab_pick("mmid_rows", rows_env) && amx_mmid_rows(params, dsts, 1, nullptr)) {
            return;
        }

        if (params->ith == 0) {
            memset(counts, 0, E * sizeof(int32_t));
            for (int t = 0; t < n_tok; ++t) {
                const int32_t * id = (const int32_t *) ((const char *) ids->data + t * ids->nb[1]);
                for (int s = 0; s < n_used; ++s) {
                    GGML_ASSERT(id[s] >= 0 && id[s] < E);
                    counts[id[s]]++;
                }
            }
            // VNNI column block: 64, 32 or 16, whichever minimizes the columns of the busiest thread
            // (e.g. 10 experts x 640 cols on 32 threads: 64 -> 100 items, 4 x 64 = 256; 32 -> 200 items, 7 x 32 = 224)
            // GGML_AMX_MMID_BN forces one (0 = auto)
            static const int bn_env = getenv("GGML_AMX_MMID_BN") ? atoi(getenv("GGML_AMX_MMID_BN")) : 0;
            int n_vnni = 0;
            for (int e = 0; e < E; ++e) {
                n_vnni += counts[e] > 0 && vnni_rows(counts[e]);
            }
            *bn_v = 16;
            if (bn_env > 0) {
                *bn_v = bn_env;
            } else if (n_vnni > 0) {
                int64_t best = INT64_MAX;
                // ties go to the narrower block: measured 19.4 (16) vs 17.3 (64) t/s decode at 32 threads
                for (int bn : { 16, 32, 64 }) {
                    if (N % bn) continue;
                    const int64_t cost = div_up((int64_t) n_vnni * (N / bn), (int64_t) params->nth) * bn;
                    if (cost < best) { best = cost; *bn_v = bn; }
                }
            }
            offs[0]  = 0;
            items[0] = 0;
            for (int e = 0; e < E; ++e) {
                offs[e + 1]  = offs[e] + counts[e];
                items[e + 1] = items[e] + (counts[e] ? (int64_t) div_up(counts[e], BLOCK_M) * (N / block_n(counts[e])) : 0);
            }
            std::vector<int32_t> cur(offs, offs + E);
            for (int t = 0; t < n_tok; ++t) {
                const int32_t * id = (const int32_t *) ((const char *) ids->data + t * ids->nb[1]);
                for (int s = 0; s < n_used; ++s) {
                    rows[cur[id[s]]++] = t * n_used + s;
                }
            }
        }
        ggml_barrier(params->threadpool);

        // quantize activations in expert order
        // fewer rows than threads (decode): split rows into S block ranges
        const int S = std::max(1, std::min(params->nth / R, KB / 8));
        parallel_for_ggml(params, R * S, [&](int begin, int end) {
            for (int it = begin; it < end; ++it) {
                const int r = it / S, p = it % S;
                const int kb0 = (int) ((int64_t) p * KB / S), kb1 = (int) ((int64_t) (p + 1) * KB / S);
                const int t = rows[r] / n_used, s = rows[r] % n_used;
                const float * a = (const float *) ((const char *) src1->data + (s % src1->ne[1]) * src1->nb[1] + t * src1->nb[2]);
                from_float<vec_dot_type>(a + kb0 * blck_size, qa + (size_t) r * row_size_A + kb0 * sizeof(vec_dot_type), (kb1 - kb0) * blck_size);
            }
        });
        ggml_barrier(params->threadpool);

        // (expert, row block, col block) work items
        parallel_for_ggml(params, (int) items[E], [&](int begin, int end) {
            if (begin >= end) {
                return;
            }
            ggml_tile_config_init();
            int e = (int) (std::upper_bound(items, items + E + 1, (int64_t) begin) - items) - 1;
            for (int i = begin; i < end; ++i) {
                while (items[e + 1] <= i) {
                    ++e;
                }
                const int M  = counts[e];
                const int BN = block_n(M);
                const int NB = N / BN;
                const int mb = (int) (i - items[e]) / NB;
                const int nb = (int) (i - items[e]) % NB;
                const int r0 = offs[e] + mb * BLOCK_M;

                const char * A = qa + (size_t) r0 * row_size_A;
                const char * B = (const char *) src0->data + e * packed_size + PACKED_INDEX(nb * (BN / TILE_N), 0, KB, TILE_SIZE);
                float      * C = c + (size_t) r0 * N + nb * BN;
                if (M == 1) {
                    switch (BN) {
                        case 64: tinygemm_kernel_vnni<vec_dot_type, type, float, 1, 64, blck_size>::apply(KB, A, B, C, N); break;
                        case 32: tinygemm_kernel_vnni<vec_dot_type, type, float, 1, 32, blck_size>::apply(KB, A, B, C, N); break;
                        default: tinygemm_kernel_vnni<vec_dot_type, type, float, 1, 16, blck_size>::apply(KB, A, B, C, N); break;
                    }
                } else if (vnni_rows(M) && N % BN == 0 && BN == *bn_v) {
                    if constexpr (std::is_same<type, block_q8_0>::value) {
                        switch (BN) {
                            case 64: tinygemm_kernel_vnni_q8_0_m<4>(M, KB, 0, KB, A, B, C, N); break;
                            case 32: tinygemm_kernel_vnni_q8_0_m<2>(M, KB, 0, KB, A, B, C, N); break;
                            default: tinygemm_kernel_vnni_q8_0_m<1>(M, KB, 0, KB, A, B, C, N); break;
                        }
                    }
                } else {
                    tinygemm_kernel_amx<vec_dot_type, type, float, blck_size>(std::min(BLOCK_M, offs[e + 1] - r0), BN, KB, A, B, C, N);
                }
            }
        });
        ggml_barrier(params->threadpool);

        // scatter back to dst[:, slot, t]
        parallel_for_ggml(params, R, [&](int begin, int end) {
            for (int r = begin; r < end; ++r) {
                const int t = rows[r] / n_used, s = rows[r] % n_used;
                memcpy((char *) dst->data + s * dst->nb[1] + t * dst->nb[2], c + (size_t) r * N, N * sizeof(float));
            }
        });
    });
}


// prefill flash attention on AMX-BF16 (f32 q, f16 k/v, optional f16 mask; no softcap / ALiBi / sinks).
// (1) all threads repack K and V of every kv head into bf16 B tiles in a shared buffer, 32 keys per block:
//     K block = [DK/32 k-steps][2 key tiles][16 d pairs][16 keys][2], V block = [DV/16 d tiles][16 key pairs][16 d][2];
// (2) work item = (q head, 32 q rows), largest causal items first: S = Q K^T in 4 tiles, online softmax on
//     AVX-512, P (bf16) V accumulated into an f32 O buffer through tiles. GGML_CPU_FA_AMX=0 disables (A/B: fa_amx)
static bool amx_fa_shape_ok(const struct ggml_tensor * dst) {
    const struct ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
    float softcap, max_bias;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    const int64_t DK = k->ne[0], DV = v->ne[0];
    return q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
        DK % 32 == 0 && DV % 32 == 0 && DK <= 512 && DV <= 512 && softcap == 0.0f && max_bias == 0.0f &&
        dst->src[4] == nullptr && q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 && q->ne[1] >= 32 &&
        q->ne[2] % k->ne[2] == 0 && k->ne[2] == v->ne[2] && (!dst->src[3] || dst->src[3]->type == GGML_TYPE_F16) &&
        k->nb[0] == 2 && v->nb[0] == 2 && q->nb[0] == 4;
}

static int amx_fa_env() {
    static const int e = getenv("GGML_CPU_FA_AMX") ? atoi(getenv("GGML_CPU_FA_AMX")) : 1;
    return e;
}

// precision of S = Q K^T: 0 = bf16 Q and K, 1 = Q as bf16 hi + lo (2 products), 2 = Q and K both split (3 products)
static int amx_fa_split() {
    static const int e = getenv("GGML_CPU_FA_AMX_SPLIT") ? atoi(getenv("GGML_CPU_FA_AMX_SPLIT")) : 0;
    return e;
}

static size_t amx_fa_scratch(int64_t DK, int64_t DV) {
    return GGML_PAD((size_t) 2 * 32 * DK * 2 + 32 * 32 * 4 + 32 * 32 * 2 + (size_t) 32 * DV * 4, 64);
}

extern "C" size_t ggml_cpu_amx_fa_wsize(const struct ggml_tensor * dst, int nth) {
    if (!amx_fa_env() || !amx_fa_shape_ok(dst)) return 0;
    const int64_t DK = dst->src[1]->ne[0], DV = dst->src[2]->ne[0], NB = (dst->src[1]->ne[1] + 31) / 32;
    return (size_t) dst->src[1]->ne[2] * NB * (2 * DK + DV) * 64 + (size_t) nth * amx_fa_scratch(DK, DV) + 64;
}

extern "C" int ggml_cpu_amx_flash_attn(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!ggml_cpu_ab_pick("fa_amx", amx_fa_env()) || !amx_fa_shape_ok(dst)) return 0;
    const struct ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    const int64_t DK = k->ne[0], DV = v->ne[0], N = q->ne[1], H = q->ne[2], HK = k->ne[2], NK = k->ne[1];
    const int64_t NB = (NK + 31) / 32, NQT = (N + 31) / 32, KS = DK / 32;
    if (params->wsize < ggml_cpu_amx_fa_wsize(dst, params->nth)) return 0;
    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int split = amx_fa_split();
    const size_t kblk = (size_t) DK * 32 * (split >= 2 ? 2 : 1), vblk = (size_t) DV * 32;  // bf16 elements per block (K hi [+ lo])
    ggml_bf16_t * KV = (ggml_bf16_t *) GGML_PAD((uintptr_t) params->wdata, 64);
    char * scratch = (char *) (KV + (size_t) HK * NB * (kblk + vblk));
    auto kpk = [&](int64_t h, int64_t b) { return KV + ((size_t) h * NB + b) * (kblk + vblk); };

    if (params->ith == 0) ggml_threadpool_chunk_set(params->threadpool, params->nth);
    {
        int ib, ie;
        balance211((int) (HK * NB), params->nth, params->ith, ib, ie);
        const __m512i pair_idx = _mm512_set_epi16(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8,
                                                  23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
        const __m512i col_idx = _mm512_set_epi32(15 * 16, 14 * 16, 13 * 16, 12 * 16, 11 * 16, 10 * 16, 9 * 16, 8 * 16,
                                                 7 * 16, 6 * 16, 5 * 16, 4 * 16, 3 * 16, 2 * 16, 16, 0);
        for (int it = ib; it < ie; ++it) {
            const int64_t h = it / NB, b = it % NB;
            ggml_bf16_t * Kp = kpk(h, b), * Vp = Kp + kblk;
            // K: key j of tile t -> dword column j of rows r (d pair 2r, 2r+1) in k-step s
            for (int j = 0; j < 32; ++j) {
                const int64_t key = b * 32 + j;
                const ggml_fp16_t * kr = key < NK ? (const ggml_fp16_t *) ((const char *) k->data + key * k->nb[1] + h * k->nb[2]) : nullptr;
                for (int64_t sk = 0; sk < KS; ++sk) {
                    __m512i w = _mm512_setzero_si512(), wl = _mm512_setzero_si512();
                    if (kr) {
                        const __m512 lo = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kr + sk * 32)));
                        const __m512 hi = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kr + sk * 32 + 16)));
                        const __m512bh b = _mm512_cvtne2ps_pbh(hi, lo);
                        w = (__m512i) b;
                        if (split >= 2) {
                            // residual: x - bf16(x), bf16 -> f32 is a 16-bit shift
                            const __m512 blo = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(w)), 16));
                            const __m512 bhi = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(w, 1)), 16));
                            wl = (__m512i) _mm512_cvtne2ps_pbh(_mm512_sub_ps(hi, bhi), _mm512_sub_ps(lo, blo));
                        }
                    }
                    int32_t * tile = (int32_t *) (Kp + ((size_t) sk * 2 + j / 16) * 512);
                    _mm512_i32scatter_epi32(tile + (j % 16), col_idx, w, 4);
                    if (split >= 2) _mm512_i32scatter_epi32(tile + (size_t) DK * 16 + (j % 16), col_idx, wl, 4);
                }
            }
            // V: key pair r, d tile u -> row r = interleave(V[2r][16u..], V[2r+1][16u..])
            for (int r = 0; r < 16; ++r) {
                const int64_t k0 = b * 32 + 2 * r, k1 = k0 + 1;
                const ggml_fp16_t * v0 = k0 < NK ? (const ggml_fp16_t *) ((const char *) v->data + k0 * v->nb[1] + h * v->nb[2]) : nullptr;
                const ggml_fp16_t * v1 = k1 < NK ? (const ggml_fp16_t *) ((const char *) v->data + k1 * v->nb[1] + h * v->nb[2]) : nullptr;
                for (int64_t u = 0; u < DV / 16; ++u) {
                    const __m512 a = v0 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (v0 + u * 16))) : _mm512_setzero_ps();
                    const __m512 c = v1 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (v1 + u * 16))) : _mm512_setzero_ps();
                    const __m512i ab = (__m512i) _mm512_cvtne2ps_pbh(c, a);  // lo 16 = a, hi 16 = c
                    _mm512_storeu_si512((__m512i *) (Vp + (size_t) u * 512 + r * 32), _mm512_permutexvar_epi16(pair_idx, ab));
                }
            }
        }
    }
    ggml_barrier(params->threadpool);

    amx_tile_config_bf16();
    ggml_bf16_t * Qb = (ggml_bf16_t *) (scratch + (size_t) params->ith * amx_fa_scratch(DK, DV));
    ggml_bf16_t * Ql = Qb + 32 * DK;  // residual of Q (split >= 1)
    float * S = (float *) (Ql + 32 * DK);
    ggml_bf16_t * P = (ggml_bf16_t *) (S + 32 * 32);
    float * O = (float *) (P + 32 * 32);
    float m[32], l[32];
    const int64_t n_items = H * NQT, gq = H / HK;
    for (int64_t item = params->ith; item < n_items; item = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t qt = NQT - 1 - item / H, hq = item % H, hk = hq / gq;
        const int64_t q0 = qt * 32, nq = std::min<int64_t>(32, N - q0);
        for (int r = 0; r < 32; ++r) {
            ggml_bf16_t * qb = Qb + (size_t) r * DK;
            ggml_bf16_t * ql = Ql + (size_t) r * DK;
            if (r >= nq) { memset(qb, 0, DK * 2); memset(ql, 0, DK * 2); continue; }
            const float * qr = (const float *) ((const char *) q->data + (q0 + r) * q->nb[1] + hq * q->nb[2]);
            const __m512 sc = _mm512_set1_ps(scale);
            for (int64_t d = 0; d < DK; d += 32) {
                const __m512 lo = _mm512_mul_ps(_mm512_loadu_ps(qr + d), sc), hi = _mm512_mul_ps(_mm512_loadu_ps(qr + d + 16), sc);
                const __m512i w = (__m512i) _mm512_cvtne2ps_pbh(hi, lo);
                _mm512_storeu_si512((__m512i *) (qb + d), w);
                if (split >= 1) {
                    const __m512 blo = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(w)), 16));
                    const __m512 bhi = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(w, 1)), 16));
                    _mm512_storeu_si512((__m512i *) (ql + d), (__m512i) _mm512_cvtne2ps_pbh(_mm512_sub_ps(hi, bhi), _mm512_sub_ps(lo, blo)));
                }
            }
        }
        memset(O, 0, (size_t) 32 * DV * 4);
        for (int r = 0; r < 32; ++r) { m[r] = -INFINITY; l[r] = 0.0f; }

        for (int64_t b = 0; b < NB; ++b) {
            // mask (f16 -> f32 into S after the product); skip blocks fully masked for every valid row
            const ggml_fp16_t * mrow[32];
            if (mask) {
                bool all_inf = true;
                for (int r = 0; r < nq; ++r) {
                    mrow[r] = (const ggml_fp16_t *) ((const char *) mask->data + (q0 + r) * mask->nb[1] + (hq % mask->ne[2]) * mask->nb[2]) + b * 32;
                    if (all_inf) {
                        // -inf in f16 is 0xFC00; any other value in the 32 keys -> keep the block
                        const int nk = (int) std::min<int64_t>(32, NK - b * 32);
                        for (int j = 0; j < nk; ++j) if (mrow[r][j] != 0xFC00) { all_inf = false; break; }
                    }
                }
                if (all_inf) continue;
            }
            const ggml_bf16_t * Kp = kpk(hk, b), * Vp = Kp + kblk;
            _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
            for (int64_t sk = 0; sk < KS; ++sk) {
                _tile_loadd(2, Qb + sk * 32, DK * 2);
                _tile_loadd(3, Qb + 16 * DK + sk * 32, DK * 2);
                _tile_loadd(0, Kp + (sk * 2 + 0) * 512, 64);
                _tile_loadd(1, Kp + (sk * 2 + 1) * 512, 64);
                _tile_dpbf16ps(4, 2, 0);
                _tile_dpbf16ps(5, 3, 0);
                _tile_dpbf16ps(6, 2, 1);
                _tile_dpbf16ps(7, 3, 1);
                if (split >= 2) {  // Q hi x K lo
                    _tile_loadd(0, Kp + (size_t) DK * 32 + (sk * 2 + 0) * 512, 64);
                    _tile_loadd(1, Kp + (size_t) DK * 32 + (sk * 2 + 1) * 512, 64);
                    _tile_dpbf16ps(4, 2, 0);
                    _tile_dpbf16ps(5, 3, 0);
                    _tile_dpbf16ps(6, 2, 1);
                    _tile_dpbf16ps(7, 3, 1);
                    _tile_loadd(0, Kp + (sk * 2 + 0) * 512, 64);
                    _tile_loadd(1, Kp + (sk * 2 + 1) * 512, 64);
                }
                if (split >= 1) {  // Q lo x K hi
                    _tile_loadd(2, Ql + sk * 32, DK * 2);
                    _tile_loadd(3, Ql + 16 * DK + sk * 32, DK * 2);
                    _tile_dpbf16ps(4, 2, 0);
                    _tile_dpbf16ps(5, 3, 0);
                    _tile_dpbf16ps(6, 2, 1);
                    _tile_dpbf16ps(7, 3, 1);
                }
            }
            _tile_stored(4, S, 128);
            _tile_stored(5, S + 16 * 32, 128);
            _tile_stored(6, S + 16, 128);
            _tile_stored(7, S + 16 * 32 + 16, 128);

            const int nk = (int) std::min<int64_t>(32, NK - b * 32);
            const __mmask16 km0 = nk >= 16 ? 0xFFFF : (__mmask16) ((1u << nk) - 1);
            const __mmask16 km1 = nk >= 32 ? 0xFFFF : nk <= 16 ? 0 : (__mmask16) ((1u << (nk - 16)) - 1);
            const __m512 ninf = _mm512_set1_ps(-INFINITY);
            for (int r = 0; r < 32; ++r) {
                __m512 s0 = _mm512_mask_mov_ps(ninf, km0, _mm512_loadu_ps(S + r * 32));
                __m512 s1 = _mm512_mask_mov_ps(ninf, km1, _mm512_loadu_ps(S + r * 32 + 16));
                if (mask && r < nq) {
                    s0 = _mm512_add_ps(s0, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(km0, mrow[r])));
                    s1 = _mm512_add_ps(s1, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(km1, mrow[r] + 16)));
                }
                const float mx = _mm512_reduce_max_ps(_mm512_max_ps(s0, s1));
                if (mx == -INFINITY) {
                    _mm512_storeu_si512((__m512i *) (P + r * 32), _mm512_setzero_si512());
                    continue;
                }
                const float mn = std::max(m[r], mx);
                const float alpha = m[r] == -INFINITY ? 0.0f : expf(m[r] - mn);
                const __m512 vmn = _mm512_set1_ps(mn), lo = _mm512_set1_ps(-88.0f);
                const __m512 p0 = _mm512_mask_mov_ps(_mm512_setzero_ps(), _mm512_cmp_ps_mask(s0, ninf, _CMP_NEQ_OQ),
                                                     ggml_v_expf(_mm512_max_ps(_mm512_sub_ps(s0, vmn), lo)));
                const __m512 p1 = _mm512_mask_mov_ps(_mm512_setzero_ps(), _mm512_cmp_ps_mask(s1, ninf, _CMP_NEQ_OQ),
                                                     ggml_v_expf(_mm512_max_ps(_mm512_sub_ps(s1, vmn), lo)));
                l[r] = l[r] * alpha + _mm512_reduce_add_ps(_mm512_add_ps(p0, p1));
                m[r] = mn;
                if (alpha != 1.0f) {
                    const __m512 va = _mm512_set1_ps(alpha);
                    float * o = O + (size_t) r * DV;
                    for (int64_t d = 0; d < DV; d += 16) _mm512_storeu_ps(o + d, _mm512_mul_ps(_mm512_loadu_ps(o + d), va));
                }
                _mm512_storeu_si512((__m512i *) (P + r * 32), (__m512i) _mm512_cvtne2ps_pbh(p1, p0));
            }

            _tile_loadd(2, P, 64);
            _tile_loadd(3, P + 16 * 32, 64);
            for (int64_t c = 0; c < DV; c += 32) {
                _tile_loadd(4, O + c, DV * 4);
                _tile_loadd(5, O + 16 * DV + c, DV * 4);
                _tile_loadd(6, O + c + 16, DV * 4);
                _tile_loadd(7, O + 16 * DV + c + 16, DV * 4);
                _tile_loadd(0, Vp + (c / 16) * 512, 64);
                _tile_loadd(1, Vp + (c / 16 + 1) * 512, 64);
                _tile_dpbf16ps(4, 2, 0);
                _tile_dpbf16ps(5, 3, 0);
                _tile_dpbf16ps(6, 2, 1);
                _tile_dpbf16ps(7, 3, 1);
                _tile_stored(4, O + c, DV * 4);
                _tile_stored(5, O + 16 * DV + c, DV * 4);
                _tile_stored(6, O + c + 16, DV * 4);
                _tile_stored(7, O + 16 * DV + c + 16, DV * 4);
            }
        }
        for (int r = 0; r < nq; ++r) {
            const __m512 inv = _mm512_set1_ps(l[r] == 0.0f ? 0.0f : 1.0f / l[r]);
            float * out = (float *) ((char *) dst->data + (hq + (q0 + r) * dst->ne[1]) * dst->nb[1]);
            const float * o = O + (size_t) r * DV;
            for (int64_t d = 0; d < DV; d += 16) _mm512_storeu_ps(out + d, _mm512_mul_ps(_mm512_loadu_ps(o + d), inv));
        }
    }
    return 1;
}


// f32 x f32 prefill matmul (qwen4exp router ffn_gate_inp [2560 -> 512]) on AMX-BF16 with near-f32 precision: both
// operands split into bf16 hi + lo, C = Ahi Bhi + Ahi Blo + Alo Bhi (3 products, fp32 accumulation).
// GGML_CPU_F32_AMX=0 disables (A/B: f32amx)
static bool amx_mm_f32_ok(const struct ggml_tensor * dst) {
    const struct ggml_tensor * a = dst->src[0], * b = dst->src[1];
    // 3 (default): weights split once and cached, A in the work-buffer ring. 1 (convert both per call) measured
    // slower (router 2560x512x512: 384 -> 663 us), 2 diagnostic
    static const int env = getenv("GGML_CPU_F32_AMX") ? atoi(getenv("GGML_CPU_F32_AMX")) : 3;
    if (env == 3 && !(a->buffer && ggml_backend_buffer_get_usage(a->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) return false;
    // f32 weights (router), or bf16 weights in the cached mode (qwen4exp indexer q / k projections)
    const bool wbf16 = a->type == GGML_TYPE_BF16 && env == 3 && a->nb[0] == 2;
    return env && (a->type == GGML_TYPE_F32 || wbf16) && b->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        a->ne[2] == 1 && a->ne[3] == 1 && b->ne[2] == 1 && b->ne[3] == 1 && a->ne[0] % 32 == 0 && a->ne[1] % 32 == 0 &&
        b->ne[1] >= 32 && (a->nb[0] == 4 || wbf16) && b->nb[0] == 4 && dst->nb[0] == 4;
}

extern "C" size_t ggml_cpu_amx_mm_f32_wsize(const struct ggml_tensor * dst) {
    if (!amx_mm_f32_ok(dst)) return 0;
    const int64_t K = dst->src[0]->ne[0], N = dst->src[0]->ne[1], Mp = GGML_PAD(dst->src[1]->ne[1], 32);
    return std::max((size_t) 2 * (Mp + N) * K * sizeof(ggml_bf16_t) + 64, 3 * GGML_PAD((size_t) 2 * Mp * K * sizeof(ggml_bf16_t), 4096));
}

static inline __m512 amx_bf16_lo_f32(__m512i w) {  // first 16 bf16 of w -> f32
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(w)), 16));
}
static inline __m512 amx_bf16_hi_f32(__m512i w) {  // last 16 bf16 of w -> f32
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(w, 1)), 16));
}

extern "C" int ggml_cpu_amx_mm_f32(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!amx_mm_f32_ok(dst) || !ggml_cpu_ab_pick("f32amx", 1)) return 0;
    if (params->wsize < ggml_cpu_amx_mm_f32_wsize(dst)) return 0;
    const struct ggml_tensor * W = dst->src[0], * X = dst->src[1];
    const int64_t K = W->ne[0], N = W->ne[1], M = X->ne[1], Mp = GGML_PAD(M, 32), KB = K / 32, NBc = N / 32, MB = Mp / 32;
    ggml_bf16_t * Ah = (ggml_bf16_t *) GGML_PAD((uintptr_t) params->wdata, 64);
    ggml_bf16_t * Al = Ah + (size_t) Mp * K;
    ggml_bf16_t * Bs = Al + (size_t) Mp * K;  // per strip: [hi, lo][2 tiles][KB][512]
    const size_t strip = (size_t) 2 * 2 * KB * 512;
    const __m512i col_idx = _mm512_set_epi32(15 * 16, 14 * 16, 13 * 16, 12 * 16, 11 * 16, 10 * 16, 9 * 16, 8 * 16,
                                             7 * 16, 6 * 16, 5 * 16, 4 * 16, 3 * 16, 2 * 16, 16, 0);
    static const int dbg = getenv("GGML_CPU_F32_AMX_DBG") ? atoi(getenv("GGML_CPU_F32_AMX_DBG")) : 0;
    static const int priv = getenv("GGML_CPU_F32_AMX") ? atoi(getenv("GGML_CPU_F32_AMX")) == 2 : 0;
    const int64_t t0 = dbg ? ggml_time_us() : 0;
    int64_t t1 = 0, t2 = 0;
    static const int cached = getenv("GGML_CPU_F32_AMX") ? atoi(getenv("GGML_CPU_F32_AMX")) == 3 : 1;
    if (cached) {
        // weights: bf16 hi / lo tiles made by all threads on the first call and kept per weight tensor
        static std::mutex mtx;
        static std::unordered_map<const void *, std::vector<ggml_bf16_t>> cache;
        static std::atomic<ggml_bf16_t *> cur_b{nullptr};
        static std::atomic<int> cur_new{0};
        if (params->ith == 0) {
            std::lock_guard<std::mutex> lk(mtx);
            auto it = cache.find(W->data);
            int fresh = 0;
            if (it == cache.end()) {
                it = cache.emplace(W->data, std::vector<ggml_bf16_t>((size_t) NBc * strip)).first;
                fresh = 1;
            }
            cur_b.store(it->second.data(), std::memory_order_relaxed);
            cur_new.store(fresh, std::memory_order_relaxed);
        }
        const int64_t c0 = dbg ? ggml_time_us() : 0;
        int64_t c1 = 0, c2 = 0, c3 = 0;
        // A rows in the shared work-buffer ring
        const size_t a_bytes = GGML_PAD((size_t) 2 * Mp * K * sizeof(ggml_bf16_t), 4096);
        const size_t aoff = amx_ring_get(params, a_bytes);
        ggml_bf16_t * ah0 = (ggml_bf16_t *) ((char *) params->wdata + aoff), * al0 = ah0 + (size_t) Mp * K;
        ggml_barrier(params->threadpool);
        amx_ring_commit(params, aoff, a_bytes);
        ggml_bf16_t * B = cur_b.load(std::memory_order_relaxed);
        if (dbg) c1 = ggml_time_us();
        int ib, ie;
        if (cur_new.load(std::memory_order_relaxed)) {
            balance211((int) (NBc * 2 * KB), params->nth, params->ith, ib, ie);
            for (int i = ib; i < ie; ++i) {
                const int64_t cb = i / (2 * KB), t = (i / KB) % 2, kb = i % KB;
                ggml_bf16_t * base = B + cb * strip;
                int32_t * th = (int32_t *) (base + (t * KB + kb) * 512), * tl = (int32_t *) (base + ((2 + t) * KB + kb) * 512);
                for (int j = 0; j < 16; ++j) {
                    __m512i w, wl;
                    if (W->type == GGML_TYPE_BF16) {
                        w = _mm512_loadu_si512((const char *) W->data + (cb * 32 + t * 16 + j) * W->nb[1] + kb * 64);
                        wl = _mm512_setzero_si512();
                    } else {
                        const float * wr = (const float *) ((const char *) W->data + (cb * 32 + t * 16 + j) * W->nb[1]) + kb * 32;
                        const __m512 lo = _mm512_loadu_ps(wr), hi = _mm512_loadu_ps(wr + 16);
                        w = (__m512i) _mm512_cvtne2ps_pbh(hi, lo);
                        wl = (__m512i) _mm512_cvtne2ps_pbh(_mm512_sub_ps(hi, amx_bf16_hi_f32(w)), _mm512_sub_ps(lo, amx_bf16_lo_f32(w)));
                    }
                    _mm512_i32scatter_epi32(th + j, col_idx, w, 4);
                    _mm512_i32scatter_epi32(tl + j, col_idx, wl, 4);
                }
            }
        }
        balance211((int) Mp, params->nth, params->ith, ib, ie);
        for (int i = ib; i < ie; ++i) {
            ggml_bf16_t * ah = ah0 + (size_t) i * K, * al = al0 + (size_t) i * K;
            if (i >= M) { memset(ah, 0, K * 2); memset(al, 0, K * 2); continue; }
            const float * x = (const float *) ((const char *) X->data + i * X->nb[1]);
            for (int64_t k = 0; k < K; k += 32) {
                const __m512 lo = _mm512_loadu_ps(x + k), hi = _mm512_loadu_ps(x + k + 16);
                const __m512i w = (__m512i) _mm512_cvtne2ps_pbh(hi, lo);
                _mm512_storeu_si512((__m512i *) (ah + k), w);
                _mm512_storeu_si512((__m512i *) (al + k), (__m512i) _mm512_cvtne2ps_pbh(
                    _mm512_sub_ps(hi, amx_bf16_hi_f32(w)), _mm512_sub_ps(lo, amx_bf16_lo_f32(w))));
            }
            amx_demote(ah, (size_t) K * sizeof(ggml_bf16_t));
            amx_demote(al, (size_t) K * sizeof(ggml_bf16_t));
        }
        if (dbg) c2 = ggml_time_us();
        ggml_barrier(params->threadpool);
        if (dbg) c3 = ggml_time_us();
        amx_tile_config_bf16();
        alignas(64) float ctmp[32 * 32];
        const int ldc = dst->nb[1] / sizeof(float);
        balance211((int) (NBc * MB), params->nth, params->ith, ib, ie);
        struct f32_timer { int on, ith; int64_t c0, c1, c2, c3; ~f32_timer() { if (on) fprintf(stderr, "f32amx ith=%d first-barrier %lld convert %lld wait %lld compute %lld\n", ith,
            (long long) (c1 - c0), (long long) (c2 - c1), (long long) (c3 - c2), (long long) (ggml_time_us() - c3)); } }
            ft { dbg && (params->ith == 0 || params->ith == params->nth - 1), params->ith, c0, c1, c2, c3 };
        for (int it = ib; it < ie; ++it) {
            const int64_t cb = it / MB, mb = it % MB, r = mb * 32;
            const ggml_bf16_t * Bh = B + cb * strip, * Bl = Bh + 2 * KB * 512;
            _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
            // GGML_CPU_F32_AMX_PREC=1: one bf16 product (as SGLang's bf16 router) instead of 3 (hi/lo split)
            // GGML_CPU_F32_AMX_PREC=2: A hi x B + A lo x B (no B lo: bf16-exact weights, e.g. a bf16 checkpoint, have none)
            static const int prec  = getenv("GGML_CPU_F32_AMX_PREC") ? atoi(getenv("GGML_CPU_F32_AMX_PREC")) : 2;  // the router weights are bf16-exact: KLD equal to 3
            static const int prec1 = prec == 1;
            for (int64_t kb = 0; kb < KB; ++kb) {
                _tile_loadd(2, ah0 + (size_t) r * K + kb * 32, K * 2);
                _tile_loadd(3, ah0 + (size_t) (r + 16) * K + kb * 32, K * 2);
                _tile_loadd(0, Bh + kb * 512, 64);
                _tile_loadd(1, Bh + (KB + kb) * 512, 64);
                _tile_dpbf16ps(4, 2, 0); _tile_dpbf16ps(5, 3, 0); _tile_dpbf16ps(6, 2, 1); _tile_dpbf16ps(7, 3, 1);
                if (prec1) continue;
                if (prec != 2) {
                    _tile_loadd(0, Bl + kb * 512, 64);
                    _tile_loadd(1, Bl + (KB + kb) * 512, 64);
                    _tile_dpbf16ps(4, 2, 0); _tile_dpbf16ps(5, 3, 0); _tile_dpbf16ps(6, 2, 1); _tile_dpbf16ps(7, 3, 1);
                }
                _tile_loadd(2, al0 + (size_t) r * K + kb * 32, K * 2);
                _tile_loadd(3, al0 + (size_t) (r + 16) * K + kb * 32, K * 2);
                _tile_loadd(0, Bh + kb * 512, 64);
                _tile_loadd(1, Bh + (KB + kb) * 512, 64);
                _tile_dpbf16ps(4, 2, 0); _tile_dpbf16ps(5, 3, 0); _tile_dpbf16ps(6, 2, 1); _tile_dpbf16ps(7, 3, 1);
            }
            float * C = (float *) dst->data + (size_t) r * ldc + cb * 32;
            if (r + 32 <= M) {
                _tile_stored(4, C, ldc * 4); _tile_stored(5, C + 16 * ldc, ldc * 4);
                _tile_stored(6, C + 16, ldc * 4); _tile_stored(7, C + 16 * ldc + 16, ldc * 4);
            } else {
                _tile_stored(4, ctmp, 128); _tile_stored(5, ctmp + 16 * 32, 128);
                _tile_stored(6, ctmp + 16, 128); _tile_stored(7, ctmp + 16 * 32 + 16, 128);
                for (int64_t rr = 0; rr < M - r; ++rr) memcpy(C + rr * ldc, ctmp + rr * 32, 32 * sizeof(float));
            }
        }
        return 1;
    }
    if (priv) {
        // diagnostic: every thread converts the A rows and B strip of its own items into thread-local buffers
        // (no data written by other cores is read in the compute loop)
        thread_local std::vector<ggml_bf16_t> pa, pb;
        if (pa.size() < (size_t) 2 * 32 * K) pa.resize((size_t) 2 * 32 * K);
        if (pb.size() < strip) pb.resize(strip);
        amx_tile_config_bf16();
        alignas(64) float ctmp[32 * 32];
        const int ldc = dst->nb[1] / sizeof(float);
        int ib, ie;
        balance211((int) (NBc * MB), params->nth, params->ith, ib, ie);
        int64_t cur_cb = -1;
        for (int it = ib; it < ie; ++it) {
            const int64_t cb = it / MB, mb = it % MB, r = mb * 32;
            if (cb != cur_cb) {
                for (int64_t t = 0; t < 2; ++t) for (int64_t kb = 0; kb < KB; ++kb) {
                    int32_t * th = (int32_t *) (pb.data() + (t * KB + kb) * 512), * tl = (int32_t *) (pb.data() + ((2 + t) * KB + kb) * 512);
                    for (int j = 0; j < 16; ++j) {
                        const float * wr = (const float *) ((const char *) W->data + (cb * 32 + t * 16 + j) * W->nb[1]) + kb * 32;
                        const __m512 lo = _mm512_loadu_ps(wr), hi = _mm512_loadu_ps(wr + 16);
                        const __m512i w = (__m512i) _mm512_cvtne2ps_pbh(hi, lo);
                        const __m512i wl = (__m512i) _mm512_cvtne2ps_pbh(_mm512_sub_ps(hi, amx_bf16_hi_f32(w)), _mm512_sub_ps(lo, amx_bf16_lo_f32(w)));
                        _mm512_i32scatter_epi32(th + j, col_idx, w, 4);
                        _mm512_i32scatter_epi32(tl + j, col_idx, wl, 4);
                    }
                }
                cur_cb = cb;
            }
            ggml_bf16_t * ah = pa.data(), * al = pa.data() + 32 * K;
            for (int64_t i = 0; i < 32; ++i) {
                if (r + i >= M) { memset(ah + i * K, 0, K * 2); memset(al + i * K, 0, K * 2); continue; }
                const float * x = (const float *) ((const char *) X->data + (r + i) * X->nb[1]);
                for (int64_t k = 0; k < K; k += 32) {
                    const __m512 lo = _mm512_loadu_ps(x + k), hi = _mm512_loadu_ps(x + k + 16);
                    const __m512i w = (__m512i) _mm512_cvtne2ps_pbh(hi, lo);
                    _mm512_storeu_si512((__m512i *) (ah + i * K + k), w);
                    _mm512_storeu_si512((__m512i *) (al + i * K + k), (__m512i) _mm512_cvtne2ps_pbh(
                        _mm512_sub_ps(hi, amx_bf16_hi_f32(w)), _mm512_sub_ps(lo, amx_bf16_lo_f32(w))));
                }
            }
            if (dbg && it == ib) t1 = ggml_time_us();
            const ggml_bf16_t * Bh = pb.data(), * Bl = Bh + 2 * KB * 512;
            _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
            for (int64_t kb = 0; kb < KB; ++kb) {
                _tile_loadd(2, ah + kb * 32, K * 2);
                _tile_loadd(3, ah + 16 * K + kb * 32, K * 2);
                _tile_loadd(0, Bh + kb * 512, 64);
                _tile_loadd(1, Bh + (KB + kb) * 512, 64);
                _tile_dpbf16ps(4, 2, 0); _tile_dpbf16ps(5, 3, 0); _tile_dpbf16ps(6, 2, 1); _tile_dpbf16ps(7, 3, 1);
                _tile_loadd(0, Bl + kb * 512, 64);
                _tile_loadd(1, Bl + (KB + kb) * 512, 64);
                _tile_dpbf16ps(4, 2, 0); _tile_dpbf16ps(5, 3, 0); _tile_dpbf16ps(6, 2, 1); _tile_dpbf16ps(7, 3, 1);
                _tile_loadd(2, al + kb * 32, K * 2);
                _tile_loadd(3, al + 16 * K + kb * 32, K * 2);
                _tile_loadd(0, Bh + kb * 512, 64);
                _tile_loadd(1, Bh + (KB + kb) * 512, 64);
                _tile_dpbf16ps(4, 2, 0); _tile_dpbf16ps(5, 3, 0); _tile_dpbf16ps(6, 2, 1); _tile_dpbf16ps(7, 3, 1);
            }
            if (dbg && it == ib) t2 = ggml_time_us();
            float * C = (float *) dst->data + (size_t) r * ldc + cb * 32;
            if (r + 32 <= M) {
                _tile_stored(4, C, ldc * 4); _tile_stored(5, C + 16 * ldc, ldc * 4);
                _tile_stored(6, C + 16, ldc * 4); _tile_stored(7, C + 16 * ldc + 16, ldc * 4);
            } else {
                _tile_stored(4, ctmp, 128); _tile_stored(5, ctmp + 16 * 32, 128);
                _tile_stored(6, ctmp + 16, 128); _tile_stored(7, ctmp + 16 * 32 + 16, 128);
                for (int64_t rr = 0; rr < M - r; ++rr) memcpy(C + rr * ldc, ctmp + rr * 32, 32 * sizeof(float));
            }
        }
        if (dbg && (params->ith == 0 || params->ith == params->nth - 1)) {
            fprintf(stderr, "f32amx priv ith %d: first item convert %lld us, compute %lld us; total %lld us (items %d)\n", params->ith,
                (long long) (t1 - t0), (long long) (t2 - t1), (long long) (ggml_time_us() - t0), ie - ib);
        }
        return 1;
    }
    {
        // A rows, then B tiles (one thread per 16-col x 32-k tile, so no two threads write the same cache line),
        // split into bf16 hi / lo
        int ib, ie;
        balance211((int) Mp, params->nth, params->ith, ib, ie);
        for (int i = ib; i < ie; ++i) {
            ggml_bf16_t * ah = Ah + (size_t) i * K, * al = Al + (size_t) i * K;
            if (i >= M) { memset(ah, 0, K * 2); memset(al, 0, K * 2); continue; }
            const float * x = (const float *) ((const char *) X->data + i * X->nb[1]);
            for (int64_t k = 0; k < K; k += 32) {
                const __m512 lo = _mm512_loadu_ps(x + k), hi = _mm512_loadu_ps(x + k + 16);
                const __m512i w = (__m512i) _mm512_cvtne2ps_pbh(hi, lo);
                _mm512_storeu_si512((__m512i *) (ah + k), w);
                _mm512_storeu_si512((__m512i *) (al + k), (__m512i) _mm512_cvtne2ps_pbh(
                    _mm512_sub_ps(hi, amx_bf16_hi_f32(w)), _mm512_sub_ps(lo, amx_bf16_lo_f32(w))));
            }
        }
        balance211((int) (NBc * 2 * KB), params->nth, params->ith, ib, ie);
        for (int i = ib; i < ie; ++i) {
            const int64_t cb = i / (2 * KB), t = (i / KB) % 2, kb = i % KB;
            ggml_bf16_t * base = Bs + cb * strip;
            int32_t * th = (int32_t *) (base + (t * KB + kb) * 512), * tl = (int32_t *) (base + ((2 + t) * KB + kb) * 512);
            for (int j = 0; j < 16; ++j) {
                const float * wr = (const float *) ((const char *) W->data + (cb * 32 + t * 16 + j) * W->nb[1]) + kb * 32;
                const __m512 lo = _mm512_loadu_ps(wr), hi = _mm512_loadu_ps(wr + 16);
                const __m512i w = (__m512i) _mm512_cvtne2ps_pbh(hi, lo);
                const __m512i wl = (__m512i) _mm512_cvtne2ps_pbh(_mm512_sub_ps(hi, amx_bf16_hi_f32(w)), _mm512_sub_ps(lo, amx_bf16_lo_f32(w)));
                _mm512_i32scatter_epi32(th + j, col_idx, w, 4);
                _mm512_i32scatter_epi32(tl + j, col_idx, wl, 4);
            }
        }
    }
    if (dbg) t1 = ggml_time_us();
    ggml_barrier(params->threadpool);
    if (dbg) t2 = ggml_time_us();

    amx_tile_config_bf16();
    alignas(64) float ctmp[32 * 32];
    const int ldc = dst->nb[1] / sizeof(float);
    int ib, ie;
    balance211((int) (NBc * MB), params->nth, params->ith, ib, ie);
    for (int it = ib; it < ie; ++it) {
        const int64_t cb = it / MB, mb = it % MB, r = mb * 32;
        const ggml_bf16_t * Bh = Bs + cb * strip, * Bl = Bh + 2 * KB * 512;
        _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
        for (int64_t kb = 0; kb < KB; ++kb) {
            _tile_loadd(2, Ah + (size_t) r * K + kb * 32, K * 2);
            _tile_loadd(3, Ah + (size_t) (r + 16) * K + kb * 32, K * 2);
            _tile_loadd(0, Bh + kb * 512, 64);
            _tile_loadd(1, Bh + (KB + kb) * 512, 64);
            _tile_dpbf16ps(4, 2, 0); _tile_dpbf16ps(5, 3, 0); _tile_dpbf16ps(6, 2, 1); _tile_dpbf16ps(7, 3, 1);
            _tile_loadd(0, Bl + kb * 512, 64);
            _tile_loadd(1, Bl + (KB + kb) * 512, 64);
            _tile_dpbf16ps(4, 2, 0); _tile_dpbf16ps(5, 3, 0); _tile_dpbf16ps(6, 2, 1); _tile_dpbf16ps(7, 3, 1);
            _tile_loadd(2, Al + (size_t) r * K + kb * 32, K * 2);
            _tile_loadd(3, Al + (size_t) (r + 16) * K + kb * 32, K * 2);
            _tile_loadd(0, Bh + kb * 512, 64);
            _tile_loadd(1, Bh + (KB + kb) * 512, 64);
            _tile_dpbf16ps(4, 2, 0); _tile_dpbf16ps(5, 3, 0); _tile_dpbf16ps(6, 2, 1); _tile_dpbf16ps(7, 3, 1);
        }
        float * C = (float *) dst->data + (size_t) r * ldc + cb * 32;
        if (r + 32 <= M) {
            _tile_stored(4, C, ldc * 4); _tile_stored(5, C + 16 * ldc, ldc * 4);
            _tile_stored(6, C + 16, ldc * 4); _tile_stored(7, C + 16 * ldc + 16, ldc * 4);
        } else {
            _tile_stored(4, ctmp, 128); _tile_stored(5, ctmp + 16 * 32, 128);
            _tile_stored(6, ctmp + 16, 128); _tile_stored(7, ctmp + 16 * 32 + 16, 128);
            for (int64_t rr = 0; rr < M - r; ++rr) memcpy(C + rr * ldc, ctmp + rr * 32, 32 * sizeof(float));
        }
    }
    if (dbg && (params->ith == 0 || params->ith == params->nth - 1)) {
        fprintf(stderr, "f32amx ith %d: convert %lld us, barrier %lld us, compute %lld us (items %d)\n", params->ith,
            (long long) (t1 - t0), (long long) (t2 - t1), (long long) (ggml_time_us() - t2), ie - ib);
    }
    return 1;
}

#endif // if defined(__AMX_INT8__) && defined(__AVX512VNNI__)
