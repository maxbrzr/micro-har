/*
 * Int8 random forest, the same post-training quantization as the networks (micro_har.baselines.random_forest,
 * quantize_forest and predict_int8 are the reference, bit-exact):
 *
 *   input       float32 window, quantized per tensor: q = sat8(roundf(x / INPUT_SCALE) + INPUT_ZERO_POINT),
 *               as TFLite's QUANTIZE op at the networks' FP32 graph input
 *   features    the ten minimal features per channel in integer arithmetic on v = q - INPUT_ZERO_POINT
 *               (int32 sums, int64 spread, exact integer sqrt), requantized to int8 per feature with an int32
 *               mantissa and shift, rounding half up, as an int8 layer requantizes its int32 accumulator
 *   trees       int8 thresholds in their feature's scale, go left while feature <= threshold
 *   leaves      uint8 probabilities summed as integers, argmax with ties to the first class
 *
 * Included by main.c (board) and host_test.c (bit-exactness against Python on the host). Needs forest_gen.h.
 */
#pragma once
#include <math.h>
#include <stdint.h>

#define N_FEATURES (10 * N_CHANNELS)

static int16_t column[N_STEPS];  /* one channel of the int8 window as v = q - zero point */
static int8_t features[N_FEATURES];
static uint32_t votes[N_CLASSES]; /* at most N_TREES * 255 */

/* k-th smallest of v[0..n), reordering v (Hoare's selection). */
static int16_t select_kth(int16_t *v, int n, int k)
{
	int lo = 0, hi = n - 1;
	while (lo < hi) {
		int16_t pivot = v[(lo + hi) / 2];
		int i = lo, j = hi;
		while (i <= j) {
			while (v[i] < pivot) {
				i++;
			}
			while (v[j] > pivot) {
				j--;
			}
			if (i <= j) {
				int16_t t = v[i];
				v[i++] = v[j];
				v[j--] = t;
			}
		}
		if (k <= j) {
			hi = j;
		} else if (k >= i) {
			lo = i;
		} else {
			break;
		}
	}
	return v[k];
}

/* floor(sqrt(n)), exact, bit by bit. */
static uint32_t isqrt64(uint64_t n)
{
	uint64_t r = 0, bit = (uint64_t)1 << 62;
	while (bit > n) {
		bit >>= 2;
	}
	while (bit) {
		if (n >= r + bit) {
			n -= r + bit;
			r = (r >> 1) + bit;
		} else {
			r >>= 1;
		}
		bit >>= 2;
	}
	return (uint32_t)r;
}

static int8_t requantize(int32_t n, int f)
{
	int64_t p = (int64_t)n * FEATURE_MANTISSA[f];
	int32_t q = (int32_t)((p + ((int64_t)1 << (FEATURE_SHIFT[f] - 1))) >> FEATURE_SHIFT[f]) + FEATURE_ZERO_POINT[f];
	return (int8_t)(q > 127 ? 127 : q < -128 ? -128 : q);
}

/* sum, median, mean, length, standard deviation, variance, RMS, maximum, absolute maximum, minimum (tsfresh order). */
static void extract_features(const float *window)
{
	for (int c = 0; c < N_CHANNELS; c++) {
		int32_t sum = 0, sq = 0, mx = -256, mn = 256;
		for (int t = 0; t < N_STEPS; t++) {
			int32_t q = (int32_t)roundf(window[t * N_CHANNELS + c] / INPUT_SCALE) + INPUT_ZERO_POINT;
			q = q > 127 ? 127 : q < -128 ? -128 : q;
			int32_t v = q - INPUT_ZERO_POINT;
			column[t] = (int16_t)v;
			sum += v;
			sq += v * v;
			mx = v > mx ? v : mx;
			mn = v < mn ? v : mn;
		}
		int64_t spread = (int64_t)N_STEPS * sq - (int64_t)sum * sum;
		int32_t hi = select_kth(column, N_STEPS, N_STEPS / 2), lo = hi;
		if (N_STEPS % 2 == 0) { /* the lower middle is the largest value below the upper middle */
			lo = column[0];
			for (int t = 1; t < N_STEPS / 2; t++) {
				lo = column[t] > lo ? column[t] : lo;
			}
		}
		int32_t n[10] = {
			sum,
			lo + hi,
			sum,
			N_STEPS,
			(int32_t)isqrt64((uint64_t)spread),
			(int32_t)((spread + N_STEPS / 2) / N_STEPS),
			(int32_t)isqrt64((uint64_t)N_STEPS * (uint64_t)sq),
			mx,
			mx > -mn ? mx : -mn,
			mn,
		};
		for (int i = 0; i < 10; i++) {
			features[10 * c + i] = requantize(n[i], 10 * c + i);
		}
	}
}

/* Nodes in scikit-learn's depth-first order: the left child of node i is i + 1, NODE_NEXT holds the right child,
 * or at a leaf (NODE_FEATURE < 0) the leaf's row in LEAF_PROBA. Ties go to the first class, as numpy's argmax. */
static int predict(void)
{
	for (int k = 0; k < N_CLASSES; k++) {
		votes[k] = 0;
	}
	for (int tree = 0; tree < N_TREES; tree++) {
		int node = TREE_ROOT[tree];
		while (NODE_FEATURE[node] >= 0) {
			node = features[NODE_FEATURE[node]] <= NODE_THRESHOLD[node] ? node + 1 : TREE_ROOT[tree] + NODE_NEXT[node];
		}
		const uint8_t *p = LEAF_PROBA[NODE_NEXT[node]];
		for (int k = 0; k < N_CLASSES; k++) {
			votes[k] += p[k];
		}
	}
	int best = 0;
	for (int k = 1; k < N_CLASSES; k++) {
		best = votes[k] > votes[best] ? k : best;
	}
	return CLASS_LABEL[best];
}
