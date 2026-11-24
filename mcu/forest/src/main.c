/*
 * Random forest inference on the nRF5340 application core (Cortex-M33, single-precision FPU, 128 MHz).
 *
 * One fitted forest per firmware (forest_gen.h, written by mcu/forest/gen_forest.py from a run's checkpoint):
 * per window, int8 quantization of the float32 input, the ten tsfresh MinimalFCParameters of every channel in
 * integer arithmetic, requantized to int8, then a walk of every tree on int8 thresholds and the argmax of the summed
 * uint8 leaf probabilities (forest_int8.h, the networks' int8 post-training quantization). The window arrives in
 * float32 in RAM, like the TFLM deployments; the forest is const data in flash, like TFLM's weights.
 * Timed with the DWT cycle counter while interrupts are locked.
 *
 * Output:  F,dataset,min_cycles,median_cycles,predicted,expected,feature_mismatches,nodes,leaves,model_bytes,ram_bytes
 */
#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>
#include <cmsis_core.h>
#include <hal/nrf_clock.h>
#include <stdint.h>

#include "forest_gen.h"
#include "forest_int8.h"

#define RUNS 9
#define WARMUP 2

static float window[N_STEPS * N_CHANNELS]; /* (T, D) row-major float32, as the network deployments receive it */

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
		extract_features(window);
		predicted = predict();
		uint32_t cycles = DWT->CYCCNT - start;
		irq_unlock(key);
		if (r >= WARMUP) {
			t[r - WARMUP] = cycles;
			best = MIN(best, cycles);
		}
	}
	unsigned mismatches = 0;
	for (int i = 0; i < N_FEATURES; i++) {
		mismatches += features[i] != EXPECTED_FEATURES[i];
	}
	uint32_t model_bytes = sizeof(TREE_ROOT) + sizeof(NODE_FEATURE) + sizeof(NODE_THRESHOLD) + sizeof(NODE_NEXT) +
			       sizeof(LEAF_PROBA) + sizeof(CLASS_LABEL) + sizeof(FEATURE_MANTISSA) + sizeof(FEATURE_SHIFT) +
			       sizeof(FEATURE_ZERO_POINT) + 2 * sizeof(int32_t);
	uint32_t ram_bytes = sizeof(window) + sizeof(column) + sizeof(features) + sizeof(votes);
	printk("F,%s,%u,%u,%d,%d,%u,%d,%d,%u,%u\n", DATASET, best, median_of(t, RUNS), predicted, EXPECTED_CLASS,
	       mismatches, N_NODES, N_LEAVES, model_bytes, ram_bytes);
	printk("FOREST done\n");
	return 0;
}
