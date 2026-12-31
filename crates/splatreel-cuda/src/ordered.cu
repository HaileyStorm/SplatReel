// Each CTA handles up to 256 records. Plane boundaries need not be aligned.
// Four independent modular byte sums fit in one register (__vadd4).
using U = unsigned int;
using Byte = unsigned char;
struct Job {
    U offset, count, key, key_count, pred, time, stride, copy;
    U first_tile, tiles, key_tile;
};
static_assert(sizeof(Job) == 11 * sizeof(U), "Job layout");

__device__ __forceinline__ const Job& job_for_tile(const Job *jobs, U count) {
    const U *owners = reinterpret_cast<const U *>(jobs + count);
    return jobs[owners[blockIdx.x]];
}

__device__ __forceinline__ U expand(U mask, U k) {
    U m = mask >> (4 * k);
    return (m & 1) * 255u | ((m >> 1) & 1) * 0xff00u |
           ((m >> 2) & 1) * 0xff0000u | ((m >> 3) & 1) * 0xff000000u;
}

template<int W>
__device__ __forceinline__ U residual(const U *src, const Job &j, U i, U k, U mask) {
    U key = i < j.key_count ? src[j.key / 4 + i * W + k] : 0;
    return __vsub4(src[j.offset / 4 + i * W + k], key & mask);
}

template<int W>
__device__ __forceinline__ void forward(const Job &j, const U *src, Byte *dst) {
    U i = (blockIdx.x - j.first_tile) * 256 + threadIdx.x;
    #pragma unroll
    for (U k = 0; k < W; ++k) {
        U mask = expand(j.time, k);
        U x = i < j.count ? residual<W>(src, j, i, k, mask) : 0;
        U prev = __shfl_up_sync(0xffffffffu, x, 1);
        if ((threadIdx.x & 31) == 0)
            prev = i && i < j.count ? residual<W>(src, j, i - 1, k, mask) : 0;
        U d = __vsub4(x, prev & expand(j.pred, k));
        if (i < j.count) {
            #pragma unroll
            for (U b = 0; b < 4; ++b)
                dst[j.offset + (k * 4 + b) * j.count + i] = Byte(d >> (b * 8));
        }
    }
}

extern "C" __global__ void encode(const Job *jobs, U count, const U *src, Byte *dst) {
    const Job &j = job_for_tile(jobs, count);
    if (j.stride == 16) forward<4>(j, src, dst);
    else forward<8>(j, src, dst);
}

template<int N>
__device__ __forceinline__ U prefix(U x) {
    #pragma unroll
    for (U d = 1; d < N; d *= 2) {
        U other = __shfl_up_sync(0xffffffffu, x, d, N);
        if ((threadIdx.x & (N - 1)) >= d) x = __vadd4(x, other);
    }
    return x;
}

// Inverse step 1: transpose and integrate within a tile. No block ever
// waits for another block, even on a million-record drawing.
template<int W>
__device__ __forceinline__ void local(const Job &j, const Byte *src, U *dst, U *totals) {
    __shared__ U sums[W][8];
    U i = (blockIdx.x - j.first_tile) * 256 + threadIdx.x;
    U warp = threadIdx.x / 32;
    U val[W];
    #pragma unroll
    for (U k = 0; k < W; ++k) {
        U x = 0;
        if (i < j.count) {
            if (j.copy) x = reinterpret_cast<const U *>(src + j.offset)[i * W + k];
            else {
                #pragma unroll
                for (U b = 0; b < 4; ++b)
                    x |= U(src[j.offset + (k * 4 + b) * j.count + i]) << (8 * b);
            }
        }
        U mask = expand(j.pred, k);
        U y = prefix<32>(x & mask);
        if ((threadIdx.x & 31) == 31) sums[k][warp] = y;
        val[k] = (x & ~mask) | y;
    }
    __syncthreads();
    if (threadIdx.x < 8 * W) {
        U k = threadIdx.x / 8;
        U lane = threadIdx.x % 8;
        U x = sums[k][lane];
        U y = prefix<8>(x);
        sums[k][lane] = __vsub4(y, x);
        if (lane == 7) totals[blockIdx.x * W + k] = y;
    }
    __syncthreads();
    if (i < j.count) {
        #pragma unroll
        for (U k = 0; k < W; ++k)
            dst[j.offset / 4 + i * W + k] = __vadd4(val[k], sums[k][warp]);
    }
}

extern "C" __global__ void decode(const Job *jobs, U count, const Byte *src, U *dst, U *totals) {
    const Job &j = job_for_tile(jobs, count);
    if (j.stride == 16) local<4>(j, src, dst, totals);
    else local<8>(j, src, dst, totals);
}

// Inverse step 2: one warp per word column, exclusive prefix of tile totals.
extern "C" __global__ void carry(const Job *jobs, U *totals) {
    const Job &j = jobs[blockIdx.x];
    U k = threadIdx.x / 32;
    U w = j.stride / 4;
    if (k >= w) return;
    U c = 0;
    for (U first = 0; first < j.tiles; first += 32) {
        U tile = first + (threadIdx.x & 31);
        U at = (j.first_tile + tile) * w + k;
        U x = tile < j.tiles ? totals[at] : 0;
        U y = __vadd4(c, prefix<32>(x));
        if (tile < j.tiles) totals[at] = __vsub4(y, x);
        c = __shfl_sync(0xffffffffu, y, 31);
    }
}

// Inverse step 3: add carries and temporal bytes. Keys come from the
// immutable partial sums, never a racing read of the destination.
template<int W>
__device__ __forceinline__ void restore(const Job &j, const U *src, U *dst, const U *totals) {
    U tile = blockIdx.x - j.first_tile;
    U i = tile * 256 + threadIdx.x;
    if (i >= j.count) return;
    #pragma unroll
    for (U k = 0; k < W; ++k) {
        U at = j.offset / 4 + i * W + k;
        U x = __vadd4(src[at], totals[blockIdx.x * W + k]);
        if (i < j.key_count) {
            U key = __vadd4(src[j.key / 4 + i * W + k], totals[(j.key_tile + tile) * W + k]);
            x = __vadd4(x, key & expand(j.time, k));
        }
        dst[at] = x;
    }
}

extern "C" __global__ void finish(const Job *jobs, U count, const U *src, U *dst, const U *totals) {
    const Job &j = job_for_tile(jobs, count);
    if (j.stride == 16) restore<4>(j, src, dst, totals);
    else restore<8>(j, src, dst, totals);
}

// Shift a CRC by 2^p bytes. All lookup tables are generated by the host
// reader. Folding the input four bytes at a time avoids byte serial loops.
__device__ __forceinline__ U advance_crc(const U *table, U p, U x) {
    const U *t = table + p * 1024;
    return t[x & 255] ^ t[256 + ((x >> 8) & 255)]
         ^ t[512 + ((x >> 16) & 255)] ^ t[768 + (x >> 24)];
}

// One checksum per 256 records. Left-pad a partial tile with the identity
// CRC of an empty string so that each merge has a fixed right-hand length.
extern "C" __global__ void checksums(const Job *jobs, U count, const U *data,
                                     const U *table, U *out) {
    __shared__ U partial[256];
    const Job &j = job_for_tile(jobs, count);
    const U base = (blockIdx.x - j.first_tile) * 256;
    const U t = threadIdx.x;
    const U size = (j.count - base < 256) ? j.count - base : 256;
    const U i = t + size - 256;
    U c = ~0u;
    if (i < size) {
        const U start = (j.offset + (base + i) * j.stride) / 4;
        for (U k = 0; k < j.stride/4; ++k) c = advance_crc(table, 2, c ^ data[start + k]);
    }
    partial[t] = ~c;
    __syncthreads();
    U p = j.stride == 16 ? 4 : 5;
    #pragma unroll
    for (U distance=1; distance<256; distance*=2, ++p) {
        U index = t * (2 * distance);
        if (index < 256)
            partial[index] = advance_crc(table, p, partial[index]) ^ partial[index + distance];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = partial[0];
}
