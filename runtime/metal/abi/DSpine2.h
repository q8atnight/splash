#pragma once

// Parameter layouts of the DSpine2 draft kernels, shared by host dispatch code and Metal. The draft reads the target's
// own attention cache and recurrent states; one lane a dispatch.
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KvExtent.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define DSPINE2_HIDDEN 2048u
#define DSPINE2_ROWS 7u              // proposals a step
#define DSPINE2_LAYERS 5u
#define DSPINE2_AUX 5u               // target taps beside the final hidden row
#define DSPINE2_SLOTS 6u             // rows after the first
#define DSPINE2_SLOT_RANK 512u
#define DSPINE2_QUERY_HEADS 16u
#define DSPINE2_KV_HEADS 2u
#define DSPINE2_HEAD_DIM 256u
#define DSPINE2_ROPE_PAIRS 32u       // of the first 64 dimensions of a head
#define DSPINE2_SELECTED 2048u       // cache rows a layer reads at most
#define DSPINE2_LOCAL 512u           // the last of them, always read
#define DSPINE2_TILE_KEYS 64u
#define DSPINE2_BOUNDARY 3u          // committed rows before the block that the short convolutions read
#define DSPINE2_GDN_KEY_HEADS 16u
#define DSPINE2_GDN_VALUE_HEADS 32u
#define DSPINE2_GDN_DIM 128u
#define DSPINE2_CORE 8192u           // tokens of the bridge's shortlist
#define DSPINE2_CORE_TOP 16u
#define DSPINE2_SPINE 512u
#define DSPINE2_SPINE_HEADS 8u
// A lane keeps the taps of its last committed rows, row p in slot p % DSPINE2_TAP_SLOTS.
#define DSPINE2_TAP_SLOTS 4u
#define DSPINE2_NONE 0xffffffffu

// out[r][out_offset + c] = norm(in[r])[c] * weight[r][c], bf16; strides are in values, 0 repeats a row.
struct DSpine2NormParams {
  uint32_t rows;
  uint32_t width;
  uint32_t in_stride;
  uint32_t weight_stride;
  uint32_t out_stride;
  uint32_t out_offset;
};

// out = x + gate * gain * y. gate_kind: 0 none, 1 bf16 columns, 2 fp32 columns; gain: an index or DSPINE2_NONE.
struct DSpine2AddParams {
  uint32_t rows;
  uint32_t width;
  uint32_t y_stride;
  uint32_t gate_kind;
  uint32_t gain;
};

struct DSpine2TapCommitParams {
  uint32_t captured;      // values of a captured row
  uint32_t cap;           // the most path rows to store
  uint32_t position;      // of the path's first row
};

struct DSpine2GatherParams {
  SplashKvLayer kv;
  uint32_t count;
  uint32_t listed;        // 0: rows 0 to count - 1
};

struct DSpine2PositionsParams {
  uint32_t blocks;        // complete blocks before the local rows
  uint32_t top;           // blocks to take
  uint32_t local;         // the first local row
  uint32_t end;           // the committed rows
};

struct DSpine2AttentionParams {
  uint32_t count;         // valid cache rows
  uint32_t position;      // of the block's first row
};

struct DSpine2FoldParams {
  uint64_t tape_offset;
  uint64_t state_offset;
  uint32_t path;
  uint32_t rows;
};

struct DSpine2ConvParams {
  uint32_t channels;
  uint32_t unit_heads;    // heads of unit norm; the others keep their values
  uint32_t boundary;      // boundary rows that exist
};

struct DSpine2ReadParams {
  uint32_t advances;      // whether the block's rows advance the state
};

struct DSpine2HeadParams {
  uint32_t groups;        // of 32 inputs
  uint32_t row;           // tail: the proposal's row among the step's
  uint32_t position;      // tail: the proposal's position in its lane
  uint32_t entries;       // tail: candidates of the row
  float temperature;
  uint32_t noise[2];
};

#define DSPINE2_TAIL_THREADS 512u

static_assert(sizeof(DSpine2NormParams) == 24 && sizeof(DSpine2AddParams) == 20 && sizeof(DSpine2TapCommitParams) == 12 &&
                  sizeof(DSpine2GatherParams) == 16 && sizeof(DSpine2PositionsParams) == 16 &&
                  sizeof(DSpine2AttentionParams) == 8 && sizeof(DSpine2FoldParams) == 24 &&
                  sizeof(DSpine2ConvParams) == 12 && sizeof(DSpine2ReadParams) == 4 && sizeof(DSpine2HeadParams) == 28,
              "DSpine2 parameters are the same size on both sides");
