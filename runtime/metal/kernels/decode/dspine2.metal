#include "metal/abi/DSpine2.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/Sampling.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gdn_decode.h"
#include "metal/kernels/common/gguf_staged.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_nvfp4.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/verify_tree.h"

// The DSpine2 draft (Tencent/DSpine, dspine_mlx/qwen4/drafter.py): bf16 rows, fp32 sums.

constant constexpr uint kHidden = DSPINE2_HIDDEN;
constant constexpr uint kRows = DSPINE2_ROWS;
constant constexpr uint kGdnDim = DSPINE2_GDN_DIM;

// Sums what each simdgroup's lane 0 left in `parts`; every thread calls it.
template <ushort Simdgroups>
inline float dspine2_total(threadgroup float *parts, float value, uint lane, uint simd_group) {
  const float sum = simd_sum(value);
  if (lane == 0)
    parts[simd_group] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < Simdgroups; ++i)
    total += parts[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

kernel void dspine2_norm(device const bfloat *input [[buffer(0)]], device const bfloat *weight [[buffer(1)]],
                         device bfloat *output [[buffer(2)]], constant DSpine2NormParams &p [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float parts[8];
  device const bfloat *in = input + ulong(row) * p.in_stride;
  device const bfloat *w = weight + ulong(row) * p.weight_stride;
  device bfloat *out = output + ulong(row) * p.out_stride + p.out_offset;
  const float squares = dspine2_total<8>(parts, row_squares(in, p.width, thread_index), lane, simd_group);
  const float inverse = rsqrt(squares / p.width + kRmsEpsilon);
  for (uint c = thread_index; c < p.width; c += 256)
    out[c] = bfloat(float(in[c]) * inverse * float(w[c]));
}

kernel void dspine2_silu(device const bfloat *input [[buffer(0)]], device bfloat *output [[buffer(1)]],
                         constant uint &count [[buffer(2)]], uint index [[thread_position_in_grid]]) {
  if (index < count)
    output[index] = bfloat(splash_silu(float(input[index])));
}

kernel void dspine2_add(device const bfloat *x [[buffer(0)]], device const bfloat *y [[buffer(1)]],
                        device const uchar *gate [[buffer(2)]], device const float *gains [[buffer(3)]],
                        device bfloat *output [[buffer(4)]], constant DSpine2AddParams &p [[buffer(5)]],
                        uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, column = index % p.width;
  float value = float(y[ulong(row) * p.y_stride + column]);
  if (p.gate_kind == 1)
    value *= float(reinterpret_cast<device const bfloat *>(gate)[column]);
  else if (p.gate_kind == 2)
    value *= reinterpret_cast<device const float *>(gate)[column];
  if (p.gain != DSPINE2_NONE)
    value *= gains[p.gain];
  output[index] = bfloat(float(x[index]) + value);
}

// Stores the taps and the final hidden row of a path's last rows in the lane's ring.
kernel void dspine2_tap_commit(device const bfloat *captured [[buffer(0)]], device const bfloat *final_hidden [[buffer(1)]],
                               device bfloat *taps [[buffer(2)]], device const uint *retained_rows [[buffer(3)]],
                               device const SplashLaneRows *lane_rows [[buffer(4)]],
                               constant DSpine2TapCommitParams &p [[buffer(5)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint thread_index [[thread_index_in_threadgroup]]) {
  const uint path = retained_rows[0];
  const uint rows = min(min(uint(popcount(path)), lane_rows[0].rows), p.cap);
  // group.y counts back from the path's last row.
  if (group.y >= rows)
    return;
  const uint depth = rows - 1 - group.y, width = p.captured + kHidden;
  const uint column = group.x * 256 + thread_index;
  if (column >= width)
    return;
  const ulong row = ulong(lane_rows[0].first) + splash_path_row(path, depth);
  taps[ulong((p.position + depth) % DSPINE2_TAP_SLOTS) * width + column] =
      column < p.captured ? captured[row * p.captured + column] : final_hidden[row * kHidden + column - p.captured];
}

// Each layer's context: the projected taps plus the layer's own mean of them.
kernel void dspine2_context(device const bfloat *taps [[buffer(0)]], device const bfloat *projected [[buffer(1)]],
                            device const float *fusion [[buffer(2)]], device bfloat *output [[buffer(3)]],
                            uint2 at [[thread_position_in_grid]]) {
  constexpr uint Taps = DSPINE2_AUX + 1;
  device const float *logits = fusion + at.y * Taps;
  float best = logits[0], mass = 0.0f, sum = 0.0f;
  for (uint k = 1; k < Taps; ++k)
    best = max(best, logits[k]);
  for (uint k = 0; k < Taps; ++k) {
    const float weight = exp(logits[k] - best);
    mass += weight;
    sum += weight * float(taps[k * kHidden + at.x]);
  }
  output[at.y * kHidden + at.x] = bfloat(float(projected[at.x]) + sum / mass);
}

// The block's first rows: the anchor's embedding plus its shift, then the slots, each with the first layer's context.
kernel void dspine2_entry(device const bfloat *embedding [[buffer(0)]], device const bfloat *shift [[buffer(1)]],
                          device const bfloat *shift_gate [[buffer(2)]], device const bfloat *latent [[buffer(3)]],
                          device const bfloat *slot_up [[buffer(4)]], device const bfloat *slot_embedding [[buffer(5)]],
                          device const bfloat *context [[buffer(6)]], device const bfloat *context_gate [[buffer(7)]],
                          device bfloat *output [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                          uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float parts[8];
  const float squares = dspine2_total<8>(parts, row_squares(embedding, kHidden, thread_index), lane, simd_group);
  const float anchor = sqrt(max(squares / kHidden, 1.0e-6f));
  const uint column = group.x * 256 + thread_index, row = group.y;
  float value;
  if (row == 0) {
    value = float(embedding[column]) + float(shift[column]) * float(shift_gate[column]);
  } else {
    const uint slot = row - 1;
    float sum = 0.0f;
    device const bfloat *up = slot_up + (ulong(slot) * DSPINE2_SLOT_RANK) * kHidden + column;
    for (uint r = 0; r < DSPINE2_SLOT_RANK; ++r)
      sum += float(latent[slot * DSPINE2_SLOT_RANK + r]) * float(up[r * kHidden]);
    value = anchor * (float(slot_embedding[slot * kHidden + column]) + sum);
  }
  output[row * kHidden + column] =
      bfloat(value + float(context[column]) * float(context_gate[column]));
}

// Normalizes, rotates and scales a block row's queries and keys. Groups: every row's query heads, then its KV heads.
kernel void dspine2_attention_prepare(
    device const bfloat *packed [[buffer(0)]], device const bfloat *block_keys [[buffer(1)]],
    device const bfloat *query_norm [[buffer(2)]], device const bfloat *key_norm [[buffer(3)]],
    device const bfloat *query_scale [[buffer(4)]], device bfloat *queries [[buffer(5)]],
    device bfloat *keys [[buffer(6)]], constant DSpine2AttentionParams &p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Dim = DSPINE2_HEAD_DIM, Pairs = DSPINE2_ROPE_PAIRS, QueryTasks = kRows * DSPINE2_QUERY_HEADS;
  threadgroup float parts[8];
  threadgroup bfloat head[Dim];
  const bool query = group < QueryTasks;
  const uint task = query ? group : group - QueryTasks, heads = query ? DSPINE2_QUERY_HEADS : DSPINE2_KV_HEADS;
  const uint row = task / heads, at = task % heads;
  device const bfloat *source = query ? packed + (ulong(row) * DSPINE2_QUERY_HEADS + at) * 2 * Dim
                                      : block_keys + (row * DSPINE2_KV_HEADS + at) * Dim;
  const float value = float(source[thread_index]);
  const float squares = dspine2_total<8>(parts, value * value, lane, simd_group);
  const float weight = 1.0f + float(query ? query_norm[thread_index] : key_norm[thread_index]);
  head[thread_index] = bfloat(value * rsqrt(squares / Dim + kRmsEpsilon) * weight);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float result = float(head[thread_index]);
  if (thread_index < 2 * Pairs) {
    const uint pair = thread_index % Pairs;
    const float angle = float(p.position + row) * precise::pow(1.0e7f, -float(pair) / float(Pairs));
    const float cosine = precise::cos(angle), sine = precise::sin(angle);
    const float first = float(head[pair]), second = float(head[pair + Pairs]);
    result = thread_index < Pairs ? first * cosine - second * sine : second * cosine + first * sine;
  }
  if (query)
    queries[task * Dim + thread_index] =
        bfloat(float(bfloat(result)) * float(bfloat(1.0f + float(query_scale[at * Dim + thread_index]))));
  else
    keys[task * Dim + thread_index] = bfloat(result);
}

// The rows a long history's layer reads: the selected blocks' before the local rows, then those.
kernel void dspine2_positions(device const uint *mask [[buffer(0)]], device uint *positions [[buffer(1)]],
                              constant DSpine2PositionsParams &p [[buffer(2)]],
                              uint index [[thread_position_in_threadgroup]]) {
  if (index)
    return;
  uint count = 0;
  const uint sparse = p.top * SPLASH_ATTENTION_BLOCK_TOKENS;
  for (uint word = 0; word * 32 < p.blocks && count < sparse; ++word)
    for (uint bits = mask[word]; bits && count < sparse; bits &= bits - 1) {
      const uint block = word * 32 + ctz(bits);
      if (block >= p.blocks)
        break;
      for (uint i = 0; i < SPLASH_ATTENTION_BLOCK_TOKENS; ++i)
        positions[count++] = block * SPLASH_ATTENTION_BLOCK_TOKENS + i;
    }
  while (count < sparse)
    positions[count++] = DSPINE2_NONE;
  for (uint at = p.local; at < p.end; ++at)
    positions[count++] = at;
}

template <class Element> struct DSpine2KvValue;
template <> struct DSpine2KvValue<bfloat> {
  static float read(device const bfloat *data, device const float *, uint token, uint d) {
    return float(data[splash_kv_key_index<DSPINE2_HEAD_DIM>(token, d)]);
  }
};
template <> struct DSpine2KvValue<int8_t> {
  static float read(device const int8_t *data, device const float *scales, uint token, uint d) {
    return float(data[splash_kv_key_index<DSPINE2_HEAD_DIM, true>(token, d)]) * scales[token];
  }
};
template <> struct DSpine2KvValue<SplashKvNvfp4> {
  static float read(device const uchar *data, device const uchar *scales, uint token, uint d) {
    const uint byte = data[(token * DSPINE2_HEAD_DIM + d) / 2], code = d % 2 ? byte >> 4 : byte & 15u;
    const float value = float(as_type<half>(ushort((code & 7u) << 9))) *
                        splash_nvfp4_scaled_of(scales[(token * DSPINE2_HEAD_DIM + d) / 16]);
    return code & 8u ? -value : value;
  }
};

// Copies the read rows of one attention layer's cache as bf16 [KV head][row][dimension]. A row of an absent page is
// marked, and attention skips it.
template <class Element>
inline void dspine2_gather(device const SplashKvPage *pages, device const uint *positions, device bfloat *keys,
                           device bfloat *values, device uchar *valid, constant DSpine2GatherParams &p, uint2 group,
                           uint thread_index) {
  constexpr uint Dim = DSPINE2_HEAD_DIM;
  const uint row = group.x, head = group.y;
  const uint position = p.listed ? positions[row] : row;
  const SplashKvPage entry =
      position == DSPINE2_NONE ? SPLASH_KV_PAGE_ABSENT : pages[position / SplashKvPageTokens];
  const bool present = entry != SPLASH_KV_PAGE_ABSENT;
  if (head == 0 && thread_index == 0)
    valid[row] = present;
  if (!present)
    return;
  const SplashKvAddressing<DSPINE2_KV_HEADS, Dim, Element> addressing(p.kv, head);
  const SplashKvPageTensors<Element> page = addressing.page(entry);
  const uint token = position % SplashKvPageTokens;
  const ulong at = (ulong(head) * DSPINE2_SELECTED + row) * Dim + thread_index;
  keys[at] = bfloat(DSpine2KvValue<Element>::read(page.keys, page.key_scales, token, thread_index));
  values[at] = bfloat(DSpine2KvValue<Element>::read(page.values, page.value_scales, token, thread_index));
}
#define DSPINE2_GATHER(NAME, ELEMENT)                                                                            \
  kernel void NAME(device const SplashKvPage *pages [[buffer(0)]], device const uint *positions [[buffer(1)]],   \
                   device bfloat *keys [[buffer(2)]], device bfloat *values [[buffer(3)]],                       \
                   device uchar *valid [[buffer(4)]], constant DSpine2GatherParams &p [[buffer(5)]],             \
                   uint2 group [[threadgroup_position_in_grid]],                                                 \
                   uint thread_index [[thread_index_in_threadgroup]]) {                                          \
    dspine2_gather<ELEMENT>(pages, positions, keys, values, valid, p, group, thread_index);                      \
  }
DSPINE2_GATHER(dspine2_gather_int8, int8_t)
DSPINE2_GATHER(dspine2_gather_bf16, bfloat)
DSPINE2_GATHER(dspine2_gather_nvfp4, SplashKvNvfp4)
#undef DSPINE2_GATHER

constant constexpr uint kQueriesPerKv = DSPINE2_QUERY_HEADS / DSPINE2_KV_HEADS;
constant constexpr uint kTileQueries = kQueriesPerKv * kRows;
// A tile leaves each query's sums of values, then its largest score and its mass.
constant constexpr uint kTilePartial = kTileQueries * (DSPINE2_HEAD_DIM + 2);

// One tile of cache rows under one KV head: a simdgroup takes a query head's rows. Grid {tiles, KV heads}.
kernel void dspine2_attention_tile(device const bfloat *queries [[buffer(0)]], device const bfloat *keys [[buffer(1)]],
                                   device const bfloat *values [[buffer(2)]], device const uchar *valid [[buffer(3)]],
                                   device float *partials [[buffer(4)]], constant DSpine2AttentionParams &p [[buffer(5)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint thread_index [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Dim = DSPINE2_HEAD_DIM, Keys = DSPINE2_TILE_KEYS, Stage = 32, Stages = Keys / Stage;
  threadgroup bfloat4 stage[Stage * Dim / 4];
  threadgroup float scores[kTileQueries * Keys];
  const uint first = group.x * Keys;
  const ulong origin = (ulong(group.y) * DSPINE2_SELECTED + first) * Dim;
  const uint head = group.y * kQueriesPerKv + simd_group;
  for (uint s = 0; s < Stages; ++s) {
    device const bfloat4 *source = reinterpret_cast<device const bfloat4 *>(keys + origin + s * Stage * Dim);
    for (uint i = thread_index; i < Stage * Dim / 4; i += 256)
      stage[i] = source[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint key = first + s * Stage + lane;
    const bool read = key < p.count && valid[key];
    for (uint row = 0; row < kRows; ++row) {
      device const bfloat4 *query =
          reinterpret_cast<device const bfloat4 *>(queries + (row * DSPINE2_QUERY_HEADS + head) * Dim);
      float score = 0.0f;
      for (uint i = 0; i < Dim / 4; ++i)
        score += dot(float4(query[i]), float4(stage[lane * (Dim / 4) + i]));
      scores[(simd_group * kRows + row) * Keys + s * Stage + lane] = read ? score * (1.0f / 16.0f) : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  device float *partial = partials + (ulong(group.y) * (DSPINE2_SELECTED / Keys) + group.x) * kTilePartial;
  for (uint row = 0; row < kRows; ++row) {
    const uint query = simd_group * kRows + row;
    threadgroup float *own = scores + query * Keys;
    const float a = own[lane], b = own[Stage + lane];
    const float best = simd_max(max(a, b));
    const bool empty = best == -INFINITY;
    const float ea = empty || a == -INFINITY ? 0.0f : exp(a - best), eb = empty || b == -INFINITY ? 0.0f : exp(b - best);
    own[lane] = ea;
    own[Stage + lane] = eb;
    const float mass = simd_sum(ea + eb);
    if (lane == 0) {
      partial[kTileQueries * Dim + 2 * query] = best;
      partial[kTileQueries * Dim + 2 * query + 1] = mass;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 sums[kRows][2] = {};
  for (uint s = 0; s < Stages; ++s) {
    device const bfloat4 *source = reinterpret_cast<device const bfloat4 *>(values + origin + s * Stage * Dim);
    for (uint i = thread_index; i < Stage * Dim / 4; i += 256)
      stage[i] = first + s * Stage + i / (Dim / 4) < p.count ? source[i] : bfloat4(bfloat(0.0f));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = 0; row < kRows; ++row) {
      threadgroup const float *own = scores + (simd_group * kRows + row) * Keys + s * Stage;
      for (uint k = 0; k < Stage; ++k) {
        const float weight = own[k];
        if (weight == 0.0f)
          continue;
        sums[row][0] += weight * float4(stage[k * (Dim / 4) + 2 * lane]);
        sums[row][1] += weight * float4(stage[k * (Dim / 4) + 2 * lane + 1]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint row = 0; row < kRows; ++row) {
    device float4 *out = reinterpret_cast<device float4 *>(partial + (simd_group * kRows + row) * Dim) + 2 * lane;
    out[0] = sums[row][0];
    out[1] = sums[row][1];
  }
}

// Joins the tiles, the block's own causal rows and the learned sink. Grid: a row's query heads, row by row.
kernel void dspine2_attention_join(
    device const bfloat *queries [[buffer(0)]], device const bfloat *block_keys [[buffer(1)]],
    device const bfloat *block_values [[buffer(2)]], device const float *partials [[buffer(3)]],
    device const float *sinks [[buffer(4)]], device const bfloat *packed [[buffer(5)]],
    device bfloat *output [[buffer(6)]], constant DSpine2AttentionParams &p [[buffer(7)]],
    uint task [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Dim = DSPINE2_HEAD_DIM, Keys = DSPINE2_TILE_KEYS;
  threadgroup float parts[8 * kRows];
  const uint row = task / DSPINE2_QUERY_HEADS, head = task % DSPINE2_QUERY_HEADS;
  const uint kv = head / kQueriesPerKv, query = head % kQueriesPerKv * kRows + row;
  const uint tiles = (p.count + Keys - 1) / Keys;
  const float q = float(queries[task * Dim + d]);
  for (uint j = 0; j <= row; ++j) {
    const float sum = simd_sum(q * float(block_keys[(j * DSPINE2_KV_HEADS + kv) * Dim + d]));
    if (lane == 0)
      parts[j * 8 + simd_group] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float scores[kRows];
  const float sink = sinks[head];
  float best = sink;
  for (uint j = 0; j <= row; ++j) {
    float sum = 0.0f;
    for (uint i = 0; i < 8; ++i)
      sum += parts[j * 8 + i];
    scores[j] = sum * (1.0f / 16.0f);
    best = max(best, scores[j]);
  }
  device const float *tile = partials + ulong(kv) * (DSPINE2_SELECTED / Keys) * kTilePartial;
  for (uint t = 0; t < tiles; ++t)
    best = max(best, tile[ulong(t) * kTilePartial + kTileQueries * Dim + 2 * query]);
  float mass = exp(sink - best), value = 0.0f;
  for (uint j = 0; j <= row; ++j) {
    const float weight = exp(scores[j] - best);
    mass += weight;
    value += weight * float(block_values[(j * DSPINE2_KV_HEADS + kv) * Dim + d]);
  }
  for (uint t = 0; t < tiles; ++t) {
    device const float *partial = tile + ulong(t) * kTilePartial;
    const float top = partial[kTileQueries * Dim + 2 * query];
    if (top == -INFINITY)
      continue;
    const float weight = exp(top - best);
    mass += weight * partial[kTileQueries * Dim + 2 * query + 1];
    value += weight * partial[query * Dim + d];
  }
  const float gate = float(packed[ulong(task) * 2 * Dim + Dim + d]);
  output[task * Dim + d] = bfloat(value / mass * (1.0f / (1.0f + exp(-gate))));
}

// The state of one of the target's recurrent layers after the lane's accepted rows, which wait on its tape.
template <class State>
inline void dspine2_fold(device const uchar *state, device uchar *tape, device bfloat *output,
                         constant DSpine2FoldParams &p, uint value_head, uint lane, uint simd_group,
                         threadgroup GdnPendingShared<kGdnDim, SPLASH_TARGET_VERIFY_ROWS> &pending) {
  constexpr uint KeyHeads = DSPINE2_GDN_KEY_HEADS, ValueHeads = DSPINE2_GDN_VALUE_HEADS;
  constexpr uint ConvDim = (2 * KeyHeads + ValueHeads) * kGdnDim, Steps = 4, Columns = kGdnDim / Steps;
  const GdnTape step = gdn_tape<KeyHeads, ValueHeads, kGdnDim, ConvDim>(tape, p.tape_offset);
  for (uint token = simd_group; token < p.rows; token += kDecodeSimdgroups)
    gdn_load_pending<KeyHeads, ValueHeads, kGdnDim, SPLASH_TARGET_VERIFY_ROWS>(
        step, pending, token, splash_path_row(p.path, token), value_head, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const State *in = reinterpret_cast<device const State *>(state + p.state_offset);
  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const uint column = gdn_first_column<Steps>(at);
  for (uint batch = simd_group; batch < kGdnDim / 2; batch += kDecodeSimdgroups) {
    const uint value_dim = 2 * batch + at.fm / 4;
    const ulong cell = (ulong(value_head) * kGdnDim + value_dim) * kGdnDim + column;
    float2 values[Steps];
    for (uint i = 0; i < Steps; ++i)
      values[i] = float2(*reinterpret_cast<device const vec<State, 2> *>(in + cell + Columns * i));
    gdn_fold_rows(values, pending, p.rows, value_dim, at);
    for (uint i = 0; i < Steps; ++i)
      *reinterpret_cast<device bfloat2 *>(output + cell + Columns * i) = bfloat2(values[i]);
  }
}
#define DSPINE2_FOLD(NAME, STATE)                                                                             \
  kernel void NAME(device const uchar *state [[buffer(0)]], device uchar *tape [[buffer(1)]],                 \
                   device bfloat *output [[buffer(2)]], constant DSpine2FoldParams &p [[buffer(3)]],          \
                   uint value_head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {                                      \
    threadgroup GdnPendingShared<kGdnDim, SPLASH_TARGET_VERIFY_ROWS> pending;                                 \
    dspine2_fold<STATE>(state, tape, output, p, value_head, lane, simd_group, pending);                       \
  }
DSPINE2_FOLD(dspine2_state_fold, float)
DSPINE2_FOLD(dspine2_state_fold_bf16_state, bfloat)
#undef DSPINE2_FOLD

// The short convolution over the boundary rows and the block's, then silu, fp32; unit heads are scaled to length 1.
kernel void dspine2_state_conv(device const bfloat *rows [[buffer(0)]], device const bfloat *taps [[buffer(1)]],
                               device float *output [[buffer(2)]], constant DSpine2ConvParams &p [[buffer(3)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint thread_index [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS;
  static_assert(Taps == DSPINE2_BOUNDARY + 1, "the block's first row reads every boundary row");
  threadgroup float parts[4];
  const uint row = group.x, head = group.y, channel = head * kGdnDim + thread_index;
  float sum = 0.0f;
  for (uint tap = 0; tap < Taps; ++tap)
    if (row + tap + p.boundary >= DSPINE2_BOUNDARY)
      sum += float(taps[channel * Taps + tap]) * float(rows[ulong(row + tap) * p.channels + channel]);
  sum = splash_silu(sum);
  const float squares = dspine2_total<4>(parts, sum * sum, lane, simd_group);
  output[row * p.channels + channel] = head < p.unit_heads ? sum * rsqrt(squares + 1.0e-6f) : sum;
}

// out[r] = {A x_r, B x_r}, fp32, for projections too narrow for the quantized tiles.
kernel void dspine2_gates(device const bfloat *rows [[buffer(0)]], device const bfloat *a [[buffer(1)]],
                          device const bfloat *b [[buffer(2)]], device float *output [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                          uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Heads = DSPINE2_GDN_VALUE_HEADS;
  device const bfloat4 *x = reinterpret_cast<device const bfloat4 *>(rows + row * kHidden);
  for (uint n = simd_group; n < 2 * Heads; n += 8) {
    device const bfloat4 *w =
        reinterpret_cast<device const bfloat4 *>((n < Heads ? a : b) + ulong(n % Heads) * kHidden);
    float sum = 0.0f;
    for (uint i = lane; i < kHidden / 4; i += 32)
      sum += dot(float4(w[i]), float4(x[i]));
    sum = simd_sum(sum);
    if (lane == 0)
      output[row * 2 * Heads + n] = sum;
  }
}

// Reads the target's state for each block row. Where the block advances it, row t also reads what rows 0 to t wrote:
// with E = exp(sum of decays), its output is E_t S q_t + sum_s<=t (q_t . k_s) E_t / E_s delta_s.
kernel void dspine2_state_read(device const bfloat *state [[buffer(0)]], device const float *queries [[buffer(1)]],
                               device const float *key_values [[buffer(2)]], device const float *gates [[buffer(3)]],
                               device const float *time_bias [[buffer(4)]], device const float *log_decay [[buffer(5)]],
                               device const bfloat *output_gate [[buffer(6)]], device const bfloat *norm [[buffer(7)]],
                               device bfloat *output [[buffer(8)]], constant DSpine2ReadParams &p [[buffer(9)]],
                               uint head [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint KeyHeads = DSPINE2_GDN_KEY_HEADS, ValueHeads = DSPINE2_GDN_VALUE_HEADS, Dim = kGdnDim;
  constexpr uint KeyWidth = KeyHeads * Dim, KvWidth = KeyWidth + ValueHeads * Dim;
  threadgroup float dots[2][kRows * kRows][4];
  threadgroup float parts[4 * kRows];
  const float scale = rsqrt(float(Dim));
  const uint key_head = head / (ValueHeads / KeyHeads);
  device const bfloat4 *cells = reinterpret_cast<device const bfloat4 *>(state + (ulong(head) * Dim + d) * Dim);
  float outputs[kRows];
  float deltas[kRows];
  for (uint t = 0; t < kRows; ++t) {
    device const float4 *q = reinterpret_cast<device const float4 *>(queries + t * KeyWidth + key_head * Dim);
    float read = 0.0f;
    for (uint i = 0; i < Dim / 4; ++i)
      read += dot(float4(bfloat4(q[i])), float4(cells[i]));
    outputs[t] = read * scale;
  }
  if (p.advances) {
    for (uint t = 0; t < kRows; ++t)
      for (uint s = 0; s <= t; ++s) {
        const float key = key_values[s * KvWidth + key_head * Dim + d];
        const float kk = simd_sum(key_values[t * KvWidth + key_head * Dim + d] * key);
        const float qk = simd_sum(queries[t * KeyWidth + key_head * Dim + d] * key);
        if (lane == 0) {
          dots[0][t * kRows + s][simd_group] = kk;
          dots[1][t * kRows + s][simd_group] = qk;
        }
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const auto total = [&](uint which, uint t, uint s) {
      threadgroup const float *own = dots[which][t * kRows + s];
      return own[0] + own[1] + own[2] + own[3];
    };
    float decay[kRows], beta[kRows];
    float sum = 0.0f;
    for (uint t = 0; t < kRows; ++t) {
      const float x = gates[t * 2 * ValueHeads + head] + time_bias[head];
      const float softplus = x > 20.0f ? x : log(1.0f + exp(min(x, 20.0f)));
      sum -= exp(log_decay[head]) * softplus;
      decay[t] = sum;
      beta[t] = 1.0f / (1.0f + exp(-gates[t * 2 * ValueHeads + ValueHeads + head]));
    }
    for (uint t = 0; t < kRows; ++t) {
      device const float4 *k = reinterpret_cast<device const float4 *>(key_values + t * KvWidth + key_head * Dim);
      float read = 0.0f;
      for (uint i = 0; i < Dim / 4; ++i)
        read += dot(float4(bfloat4(k[i])), float4(cells[i]));
      const float grown = exp(decay[t]);
      float delta = key_values[t * KvWidth + KeyWidth + head * Dim + d] - read * grown;
      float inside = 0.0f;
      for (uint s = 0; s < t; ++s) {
        const float ratio = exp(decay[t] - decay[s]);
        delta -= total(0, t, s) * ratio * deltas[s];
        inside += total(1, t, s) * ratio * deltas[s];
      }
      deltas[t] = delta * beta[t];
      outputs[t] = outputs[t] * grown + scale * (inside + total(1, t, t) * deltas[t]);
    }
  }
  for (uint t = 0; t < kRows; ++t) {
    const float squares = simd_sum(outputs[t] * outputs[t]);
    if (lane == 0)
      parts[t * 4 + simd_group] = squares;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint t = 0; t < kRows; ++t) {
    const float squares = parts[t * 4] + parts[t * 4 + 1] + parts[t * 4 + 2] + parts[t * 4 + 3];
    const float gate = float(output_gate[ulong(t) * ValueHeads * Dim + head * Dim + d]);
    output[ulong(t) * ValueHeads * Dim + head * Dim + d] =
        bfloat(outputs[t] * rsqrt(squares / Dim + kRmsEpsilon) * float(norm[d]) / (1.0f + exp(-gate)));
  }
}

// Row n of a head stored in tiles of planes, times each of `Count` rows of x; a simdgroup a row n.
template <class F, uint Count>
inline void dspine2_head_row(device uchar *plane0, device uchar *plane1, device uchar *meta, uint n, uint groups,
                             device const bfloat *x, threadgroup half2 *pairs, uint lane, thread float (&sums)[Count]) {
  const uint tile = n / QUANT_TILE_ROWS, row = n % QUANT_TILE_ROWS;
  for (uint i = 0; i < Count; ++i)
    sums[i] = 0.0f;
  for (uint g = lane; g < groups; g += 32) {
    const ulong at = (ulong(tile) * groups + g) * QUANT_TILE_ROWS + row;
    const ulong unit = (ulong(tile) * (groups / F::MetaGroups) + g / F::MetaGroups) * QUANT_TILE_ROWS + row;
    device const bfloat4 *own = reinterpret_cast<device const bfloat4 *>(x + g * 32);
    const typename F::Payload payload = F::load(plane0 + at * F::P0, plane1 + at * F::P1);
    const typename F::Meta scales = F::loadMeta(meta + unit * F::MetaBytes);
    dequant32_chunks<F, false>(payload, scales, ushort(g % F::MetaGroups), pairs,
                               [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
      for (uint i = 0; i < Count; ++i) {
        device const bfloat4 *values = own + i * (kHidden / 4);
        sums[i] += dot(float4(lo), float4(values[c])) + dot(float4(hi), float4(values[4 + c]));
      }
    });
  }
  for (uint i = 0; i < Count; ++i)
    sums[i] = simd_sum(sums[i]);
}

// The bridge's logits of its shortlist, fp32 [row][core token].
template <class F>
inline void dspine2_core_body(device const bfloat *x, device uchar *plane0, device uchar *plane1, device uchar *meta,
                              device const uint2 *core, device float *output, constant DSpine2HeadParams &p,
                              uint group, uint thread_index, uint lane, uint simd_group, threadgroup half2 *pairs) {
  quant_pair_table<F>(pairs, thread_index, 256);
  const uint token = group * 8 + simd_group;
  float sums[kRows - 1];
  dspine2_head_row<F, kRows - 1>(plane0, plane1, meta, core[token].x, p.groups, x, pairs, lane, sums);
  if (lane == 0)
    for (uint i = 0; i < kRows - 1; ++i)
      output[i * DSPINE2_CORE + token] = sums[i];
}

inline ulong dspine2_noise_hash(ulong value) {
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ul;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebul;
  return value ^ (value >> 31);
}

// Scores one position's candidates after its predecessor, keeps the best 16 for the lane's tree and names the next
// predecessor: the candidate the tree puts first, under a sampled lane's noise as draft_select_tree weighs it.
template <class F>
inline void dspine2_tail_body(device const bfloat *x, device uchar *plane0, device uchar *plane1, device uchar *meta,
                              device const uint *partial_ids, device uint *candidates, device float *unary,
                              device uint *next, constant DSpine2HeadParams &p, uint thread_index, uint lane,
                              uint simd_group, threadgroup half2 *pairs, threadgroup float *scores,
                              threadgroup uint *best_ids, threadgroup float *best_values) {
  constexpr uint Simdgroups = DSPINE2_TAIL_THREADS / 32, Keep = SPLASH_DRAFT_CANDIDATES;
  quant_pair_table<F>(pairs, thread_index, DSPINE2_TAIL_THREADS);
  device const uint *ids = partial_ids + ulong(p.row) * p.entries;
  for (uint entry = simd_group; entry < p.entries; entry += Simdgroups) {
    const uint token = ids[entry];
    float sums[1] = {-INFINITY};
    if (token != DSPINE2_NONE)
      dspine2_head_row<F, 1>(plane0, plane1, meta, token, p.groups, x, pairs, lane, sums);
    if (lane == 0)
      scores[entry] = sums[0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The rank of an entry is the entries before it in (score, entry) order.
  if (thread_index < p.entries) {
    const float own = scores[thread_index];
    uint rank = 0;
    for (uint other = 0; other < p.entries; ++other)
      rank += scores[other] > own || (scores[other] == own && other < thread_index);
    if (rank < Keep) {
      best_ids[rank] = ids[thread_index];
      best_values[rank] = own;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < Keep) {
    candidates[p.row * Keep + thread_index] = best_ids[thread_index];
    unary[p.row * Keep + thread_index] = best_values[thread_index];
  }
  if (thread_index == 0) {
    uint chosen = 0;
    if (p.temperature > 0.0f) {
      const ulong key = dspine2_noise_hash(as_type<ulong>(uint2(p.noise[0], p.noise[1])) + SPLASH_NOISE_STRIDE * p.position);
      float best = -INFINITY;
      for (uint i = 0; i < Keep; ++i) {
        const uint bits = uint(dspine2_noise_hash(key ^ 0xd1b54a32d192ed03ul * (ulong(best_ids[i]) + 1)) >> 32);
        const float u = (float(bits) + 0.5f) * 0x1p-32f;
        const float noise = u < 0x1p-10f ? u + 0.5f * u * u : -log(max(1.0f - u, 0x1p-25f));
        const float score = best_values[i] / p.temperature - 0.5f * log(noise);
        if (score > best) {
          best = score;
          chosen = i;
        }
      }
    }
    next[0] = best_ids[chosen];
  }
}

#define DSPINE2_HEAD_KERNELS(F, NAME)                                                                               \
  kernel void dspine2_core_##NAME(                                                                                  \
      device const bfloat *x [[buffer(0)]], device uchar *plane0 [[buffer(1)]], device uchar *plane1 [[buffer(2)]], \
      device uchar *meta [[buffer(3)]], device const uint2 *core [[buffer(4)]], device float *output [[buffer(5)]], \
      constant DSpine2HeadParams &p [[buffer(6)]], uint group [[threadgroup_position_in_grid]],                     \
      uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                   \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                                         \
    threadgroup half2 pairs[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];                                 \
    dspine2_core_body<F>(x, plane0, plane1, meta, core, output, p, group, thread_index, lane, simd_group, pairs);   \
  }                                                                                                                 \
  kernel void dspine2_tail_##NAME(                                                                                  \
      device const bfloat *x [[buffer(0)]], device uchar *plane0 [[buffer(1)]], device uchar *plane1 [[buffer(2)]], \
      device uchar *meta [[buffer(3)]], device const uint *partial_ids [[buffer(4)]],                               \
      device uint *candidates [[buffer(5)]], device float *unary [[buffer(6)]], device uint *next [[buffer(7)]],    \
      constant DSpine2HeadParams &p [[buffer(8)]], uint thread_index [[thread_index_in_threadgroup]],               \
      uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {                \
    threadgroup half2 pairs[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];                                 \
    threadgroup float scores[SPLASH_DRAFT_SAMPLING_MOST_SHARDS * SPLASH_DRAFT_CANDIDATES];                          \
    threadgroup uint best_ids[SPLASH_DRAFT_CANDIDATES];                                                             \
    threadgroup float best_values[SPLASH_DRAFT_CANDIDATES];                                                         \
    dspine2_tail_body<F>(x, plane0, plane1, meta, partial_ids, candidates, unary, next, p, thread_index, lane,      \
                         simd_group, pairs, scores, best_ids, best_values);                                         \
  }
QUANT_REGISTER_FORMATS(DSPINE2_HEAD_KERNELS)
DSPINE2_HEAD_KERNELS(FmtQ4KUniform, q4ku)
#undef DSPINE2_HEAD_KERNELS

// Each row's likeliest shortlist tokens and their probabilities.
kernel void dspine2_core_top(device const float *logits [[buffer(0)]], device const uint2 *core [[buffer(1)]],
                             device const float *inverse_temperature [[buffer(2)]], device uint *tokens [[buffer(3)]],
                             device float *chances [[buffer(4)]], constant uint &hop [[buffer(5)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Own = DSPINE2_CORE / 256;
  threadgroup float bests[2][8];
  threadgroup uint places[2][8];
  threadgroup float top[DSPINE2_CORE_TOP];
  float values[Own];
  for (uint i = 0; i < Own; ++i)
    values[i] = logits[row * DSPINE2_CORE + i * 256 + thread_index];
  for (uint rank = 0; rank < DSPINE2_CORE_TOP; ++rank) {
    float best = values[0];
    uint at = 0;
    for (uint i = 1; i < Own; ++i)
      if (values[i] > best) {
        best = values[i];
        at = i;
      }
    const float simd_best = simd_max(best);
    const uint place = simd_min(best == simd_best ? at * 256 + thread_index : DSPINE2_NONE);
    const uint slot = rank & 1;
    if (lane == 0) {
      bests[slot][simd_group] = simd_best;
      places[slot][simd_group] = place;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float winner = bests[slot][0];
    uint won = places[slot][0];
    for (uint i = 1; i < 8; ++i)
      if (bests[slot][i] > winner) {
        winner = bests[slot][i];
        won = places[slot][i];
      }
    if (thread_index == 0) {
      top[rank] = winner;
      tokens[row * DSPINE2_CORE_TOP + rank] = core[won].x;
    }
    if (won % 256 == thread_index)
      values[won / 256] = -INFINITY;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    const float beta = 0.5f + 11.5f / (1.0f + exp(-inverse_temperature[hop]));
    float mass = 0.0f;
    for (uint i = 0; i < DSPINE2_CORE_TOP; ++i)
      mass += exp((top[i] - top[0]) * beta);
    for (uint i = 0; i < DSPINE2_CORE_TOP; ++i)
      chances[row * DSPINE2_CORE_TOP + i] = exp((top[i] - top[0]) * beta) / mass;
  }
}

// The expected embedding of each row's token: the anchor's, then those the rows before predict.
kernel void dspine2_expected(device const bfloat *anchor [[buffer(0)]], device const bfloat *embeddings [[buffer(1)]],
                             device const float *chances [[buffer(2)]], device bfloat *output [[buffer(3)]],
                             uint2 at [[thread_position_in_grid]]) {
  float value = 0.0f;
  if (at.y == 0) {
    value = float(anchor[at.x]);
  } else {
    const uint first = (at.y - 1) * DSPINE2_CORE_TOP;
    for (uint i = 0; i < DSPINE2_CORE_TOP; ++i)
      value += chances[first + i] * float(embeddings[ulong(first + i) * kHidden + at.x]);
  }
  output[at.y * kHidden + at.x] = bfloat(value);
}

// Causal attention from the block's rows to the expected tokens; a simdgroup a head.
kernel void dspine2_spine(device const bfloat *queries [[buffer(0)]], device const bfloat *key_values [[buffer(1)]],
                          device bfloat *output [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint head [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Dim = DSPINE2_SPINE / DSPINE2_SPINE_HEADS;
  static_assert(Dim == 64 && DSPINE2_SPINE_HEADS == 8, "two dimensions a lane");
  const float slope = -0.25f * exp2(float(head) / float(DSPINE2_SPINE_HEADS - 1));
  const uint at = head * Dim + 2 * lane;
  const float2 q = float2(float(queries[row * DSPINE2_SPINE + at]), float(queries[row * DSPINE2_SPINE + at + 1]));
  float scores[kRows];
  float best = -INFINITY;
  for (uint s = 0; s <= row; ++s) {
    device const bfloat *key = key_values + s * 2 * DSPINE2_SPINE + at;
    scores[s] = simd_sum(dot(q, float2(float(key[0]), float(key[1])))) * 0.125f + slope * float(row - s);
    best = max(best, scores[s]);
  }
  float mass = 0.0f;
  float2 value = 0.0f;
  for (uint s = 0; s <= row; ++s) {
    const float weight = exp(scores[s] - best);
    device const bfloat *own = key_values + (s * 2 + 1) * DSPINE2_SPINE + at;
    mass += weight;
    value += weight * float2(float(own[0]), float(own[1]));
  }
  output[row * DSPINE2_SPINE + at] = bfloat(value.x / mass);
  output[row * DSPINE2_SPINE + at + 1] = bfloat(value.y / mass);
}

// rows += rms(rows) * scale * delta, in place.
kernel void dspine2_bridge_write(device bfloat *rows [[buffer(0)]], device const bfloat *delta [[buffer(1)]],
                                 device const float *scales [[buffer(2)]], constant uint &hop [[buffer(3)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint thread_index [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float parts[8];
  device bfloat *own = rows + row * kHidden;
  const float squares =
      dspine2_total<8>(parts, row_squares(static_cast<device const bfloat *>(own), kHidden, thread_index), lane, simd_group);
  const float factor = sqrt(max(squares / kHidden, 1.0e-30f)) * scales[hop];
  for (uint c = thread_index; c < kHidden; c += 256)
    own[c] = bfloat(float(own[c]) + factor * float(delta[row * kHidden + c]));
}

// The tail's input: the row's normed hidden, then its predecessor's normed embedding.
kernel void dspine2_tail_input(device const bfloat *hidden [[buffer(0)]], device const bfloat *embedding [[buffer(1)]],
                               device const bfloat *hidden_norm [[buffer(2)]],
                               device const bfloat *embedding_norm [[buffer(3)]], device bfloat *output [[buffer(4)]],
                               uint part [[threadgroup_position_in_grid]],
                               uint thread_index [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float parts[8];
  device const bfloat *in = part ? embedding : hidden;
  device const bfloat *weight = part ? embedding_norm : hidden_norm;
  const float squares = dspine2_total<8>(parts, row_squares(in, kHidden, thread_index), lane, simd_group);
  const float inverse = rsqrt(squares / kHidden + kRmsEpsilon);
  for (uint c = thread_index; c < kHidden; c += 256)
    output[part * kHidden + c] = bfloat(float(in[c]) * inverse * float(weight[c]));
}

// The tree's edges between candidates are none: a position's scores already follow its predecessor.
kernel void dspine2_clear(device float *values [[buffer(0)]], uint index [[thread_position_in_grid]]) {
  values[index] = 0.0f;
}
