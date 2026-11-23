/*
 * Random forest inference on the nRF5340 application core (Cortex-M33, single-precision FPU, 128 MHz).
 *
 * One fitted forest per firmware (forest_gen.h, written by mcu/forest/gen_forest.py from a run's checkpoint):
 * per window, the ten tsfresh MinimalFCParameters of every channel (nano_har.baselines.random_forest), then a walk
 * of every tree and the argmax of the summed leaf probabilities, as scikit-learn predicts, with the probabilities
 * stored as uint8 (p * 255) like the networks' int8 weights. The window arrives in
 * float32 in RAM, like the TFLM deployments; the forest is const data in flash, like TFLM's weights.
 * Timed with the DWT cycle counter while interrupts are locked.
 *
 * Output:  F,dataset,min_cycles,median_cycles,predicted,expected,max_feature_error_ppm,nodes,leaves,model_bytes,ram_bytes
 */
#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>
#include <cmsis_core.h>
#include <hal/nrf_clock.h>
#include <math.h>
#include <stdint.h>

#include "forest_gen.h"

#define RUNS 9
#define WARMUP 2
#define N_FEATURES (10 * N_CHANNELS)

static float window[N_STEPS * N_CHANNELS]; /* (T, D) row-major, as the network deployments receive it */
static float column[N_STEPS];              /* one channel, reordered in place by the median */
static float features[N_FEATURES];
static uint32_t votes[N_CLASSES]; /* at most N_TREES * 255 */

/* k-th smallest of v[0..n), reordering v (Hoare's selection). */
static float select_kth(float *v, int n, int k)
{
	int lo = 0, hi = n - 1;
	while (lo < hi) {
		float pivot = v[(lo + hi) / 2];
		int i = lo, j = hi;
		while (i <= j) {
			while (v[i] < pivot) {
				i++;
			}
			while (v[j] > pivot) {
				j--;
			}
			if (i <= j) {
				float t = v[i];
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

/* sum, median, mean, length, standard deviation, variance, RMS, maximum, absolute maximum, minimum (tsfresh order). */
static void extract_features(void)
{
	for (int c = 0; c < N_CHANNELS; c++) {
		float sum = 0.0f, sq = 0.0f, mx = -INFINITY, mn = INFINITY;
		for (int t = 0; t < N_STEPS; t++) {
			float x = window[t * N_CHANNELS + c];
			column[t] = x;
			sum += x;
			sq += x * x;
			mx = x > mx ? x : mx;
			mn = x < mn ? x : mn;
		}
		float mean = sum / N_STEPS;
		float var = 0.0f;
		for (int t = 0; t < N_STEPS; t++) {
			float d = column[t] - mean;
			var += d * d;
		}
		var /= N_STEPS;
		float hi = select_kth(column, N_STEPS, N_STEPS / 2);
		float median = hi;
		if (N_STEPS % 2 == 0) { /* the lower middle is the largest value below the upper middle */
			float lo = column[0];
			for (int t = 1; t < N_STEPS / 2; t++) {
				lo = column[t] > lo ? column[t] : lo;
			}
			median = 0.5f * (lo + hi);
		}
		float *f = &features[10 * c];
		f[0] = sum;
		f[1] = median;
		f[2] = mean;
		f[3] = (float)N_STEPS;
		f[4] = sqrtf(var);
		f[5] = var;
		f[6] = sqrtf(sq / N_STEPS);
		f[7] = mx;
		f[8] = fabsf(mx) > fabsf(mn) ? fabsf(mx) : fabsf(mn);
		f[9] = mn;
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

static uint32_t median_of(uint32_t *v, int n)
{
	for (int i = 1; i < n; i++) {
		uint32_t x = v[i];
		int j = i - 1;
		while (j >= 0 && v[j] > x) {
			v[j + 1] = v[j];
			j--;
		}
		v[j + 1] = x;
	}
	return v[n / 2];
}

int main(void)
{
	nrf_clock_hfclk_div_set(NRF_CLOCK, NRF_CLOCK_HFCLK_DIV_1); /* 128 MHz application core */
	CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
	DWT->CYCCNT = 0;
	DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
	k_msleep(2000); /* time to open the serial port */
	printk("\nFOREST start %s, HFCLK div %u\n", DATASET, (unsigned)nrf_clock_hfclk_div_get(NRF_CLOCK));

	uint32_t t[RUNS], best = UINT32_MAX;
	int predicted = -1;
	for (int r = 0; r < WARMUP + RUNS; r++) {
		for (int i = 0; i < N_STEPS * N_CHANNELS; i++) {
			window[i] = WINDOW[i]; /* a fresh copy each run: the window arrives in RAM */
		}
		unsigned int key = irq_lock();
		uint32_t start = DWT->CYCCNT;
		extract_features();
		predicted = predict();
		uint32_t cycles = DWT->CYCCNT - start;
		irq_unlock(key);
		if (r >= WARMUP) {
			t[r - WARMUP] = cycles;
			best = MIN(best, cycles);
		}
	}
	float err = 0.0f;
	for (int i = 0; i < N_FEATURES; i++) {
		float e = fabsf(features[i] - EXPECTED_FEATURES[i]) / (fabsf(EXPECTED_FEATURES[i]) + 1e-3f);
		err = e > err ? e : err;
	}
	uint32_t model_bytes = sizeof(TREE_ROOT) + sizeof(NODE_FEATURE) + sizeof(NODE_THRESHOLD) + sizeof(NODE_NEXT) +
			       sizeof(LEAF_PROBA) + sizeof(CLASS_LABEL);
	uint32_t ram_bytes = sizeof(window) + sizeof(column) + sizeof(features) + sizeof(votes);
	printk("F,%s,%u,%u,%d,%d,%u,%d,%d,%u,%u\n", DATASET, best, median_of(t, RUNS), predicted, EXPECTED_CLASS,
	       (unsigned)(err * 1e6f), N_NODES, N_LEAVES, model_bytes, ram_bytes);
	printk("FOREST done\n");
	return 0;
}
