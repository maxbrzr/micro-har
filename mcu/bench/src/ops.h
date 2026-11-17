#pragma once
#include <stdint.h>

enum op_kind { OP_CONV, OP_DW, OP_FC, OP_ADD, OP_MAXPOOL, OP_AVGPOOL, OP_REDUCEMAX, OP_TRANSPOSE, OP_SOFTMAX, OP_MUL, OP_LEAKYRELU, OP_LUT };

typedef struct {
	const char *model, *dataset, *name, *group;
	uint8_t kind;
	int32_t h, w, c;          /* input NHWC (N = 1): time, axes, maps */
	int32_t kh, kw, s, ph, pw; /* kernel, stride along time, padding */
	int32_t oc, mult;         /* CONV output channels, DW channel multiplier */
	int32_t rows, n_in, n_out; /* FC batches, inputs, outputs; SOFTMAX rows, row size */
	int32_t elems;            /* ADD, MUL, TRANSPOSE */
	int32_t macs;
} op_t;
