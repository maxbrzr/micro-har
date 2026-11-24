/* Host check of forest_int8.h against the Python reference: the same C code on N test windows written by
 * gen_forest.py --host-test N. Prints the number of feature and class mismatches (both must be 0). */
#include <stdio.h>
#include <stdlib.h>

#include "forest_gen.h"
#include "forest_int8.h"

static void *load(const char *dir, const char *name, size_t bytes)
{
	char path[1024];
	snprintf(path, sizeof path, "%s/%s", dir, name);
	FILE *f = fopen(path, "rb");
	void *p = malloc(bytes);
	if (!f || fread(p, 1, bytes, f) != bytes) {
		fprintf(stderr, "cannot read %s\n", path);
		exit(2);
	}
	fclose(f);
	return p;
}

int main(int argc, char **argv)
{
	(void)argc;
	int n = atoi(argv[2]);
	float *w = load(argv[1], "windows.f32", (size_t)n * N_STEPS * N_CHANNELS * sizeof(float));
	int8_t *feat = load(argv[1], "features.i8", (size_t)n * N_FEATURES);
	int32_t *cls = load(argv[1], "classes.i32", (size_t)n * sizeof(int32_t));
	long feature_mismatches = 0, class_mismatches = 0;
	for (int i = 0; i < n; i++) {
		extract_features(w + (size_t)i * N_STEPS * N_CHANNELS);
		for (int f = 0; f < N_FEATURES; f++) {
			feature_mismatches += features[f] != feat[(size_t)i * N_FEATURES + f];
		}
		class_mismatches += predict() != cls[i];
	}
	printf("%s: %d windows, feature mismatches %ld of %ld, class mismatches %ld\n", DATASET, n, feature_mismatches,
	       (long)n * N_FEATURES, class_mismatches);
	return feature_mismatches || class_mismatches;
}
