#include "dl_model_base.hpp"
#include "esp_log.h"
#include "esp_timer.h"

static const char *TAG = "benchmark";

extern const uint8_t model_espdl[] asm("_binary_model_espdl_start");
extern const uint8_t model_w16a16_espdl[] asm("_binary_model_w16a16_espdl_start");
extern const uint8_t pruned_1_espdl[] asm("_binary_pruned_1_espdl_start");
extern const uint8_t pruned_1_w16a16_espdl[] asm("_binary_pruned_1_w16a16_espdl_start");
extern const uint8_t pruned_2_espdl[] asm("_binary_pruned_2_espdl_start");
extern const uint8_t pruned_2_w16a16_espdl[] asm("_binary_pruned_2_w16a16_espdl_start");
extern const uint8_t pruned_3_espdl[] asm("_binary_pruned_3_espdl_start");
extern const uint8_t pruned_3_w16a16_espdl[] asm("_binary_pruned_3_w16a16_espdl_start");
extern const uint8_t pruned_4_espdl[] asm("_binary_pruned_4_espdl_start");
extern const uint8_t pruned_4_w16a16_espdl[] asm("_binary_pruned_4_w16a16_espdl_start");
extern const uint8_t pruned_5_espdl[] asm("_binary_pruned_5_espdl_start");
extern const uint8_t pruned_5_w16a16_espdl[] asm("_binary_pruned_5_w16a16_espdl_start");
extern const uint8_t pruned_6_espdl[] asm("_binary_pruned_6_espdl_start");
extern const uint8_t pruned_6_w16a16_espdl[] asm("_binary_pruned_6_w16a16_espdl_start");
extern const uint8_t pruned_7_espdl[] asm("_binary_pruned_7_espdl_start");
extern const uint8_t pruned_7_w16a16_espdl[] asm("_binary_pruned_7_w16a16_espdl_start");
extern const uint8_t pruned_8_espdl[] asm("_binary_pruned_8_espdl_start");
extern const uint8_t pruned_8_w16a16_espdl[] asm("_binary_pruned_8_w16a16_espdl_start");
extern const uint8_t aligned_1_espdl[] asm("_binary_aligned_1_espdl_start");
extern const uint8_t aligned_1_w16a16_espdl[] asm("_binary_aligned_1_w16a16_espdl_start");
extern const uint8_t aligned_2_espdl[] asm("_binary_aligned_2_espdl_start");
extern const uint8_t aligned_2_w16a16_espdl[] asm("_binary_aligned_2_w16a16_espdl_start");
extern const uint8_t aligned_3_espdl[] asm("_binary_aligned_3_espdl_start");
extern const uint8_t aligned_3_w16a16_espdl[] asm("_binary_aligned_3_w16a16_espdl_start");

static void benchmark(const char *name, const uint8_t *espdl)
{
    dl::Model *model = new dl::Model((const char *)espdl, fbs::MODEL_LOCATION_IN_FLASH_RODATA);

    esp_err_t ret = model->test();
    if (ret == ESP_OK) {
        ESP_LOGI(TAG, "%s: Model test passed!", name);
    } else {
        ESP_LOGE(TAG, "%s: Model test failed!", name);
    }

    model->profile_memory();

    int64_t start = esp_timer_get_time();
    for (int i = 0; i < 100; i++) {
        model->run();
    }
    ESP_LOGI(TAG, "%s: latency %.1f us", name, (esp_timer_get_time() - start) / 100.0);

    model->profile_module();
    delete model;
}

extern "C" void app_main(void)
{
    benchmark("model", model_espdl);
    benchmark("model_w16a16", model_w16a16_espdl);
    benchmark("pruned_1", pruned_1_espdl);
    benchmark("pruned_1_w16a16", pruned_1_w16a16_espdl);
    benchmark("pruned_2", pruned_2_espdl);
    benchmark("pruned_2_w16a16", pruned_2_w16a16_espdl);
    benchmark("pruned_3", pruned_3_espdl);
    benchmark("pruned_3_w16a16", pruned_3_w16a16_espdl);
    benchmark("pruned_4", pruned_4_espdl);
    benchmark("pruned_4_w16a16", pruned_4_w16a16_espdl);
    benchmark("pruned_5", pruned_5_espdl);
    benchmark("pruned_5_w16a16", pruned_5_w16a16_espdl);
    benchmark("pruned_6", pruned_6_espdl);
    benchmark("pruned_6_w16a16", pruned_6_w16a16_espdl);
    benchmark("pruned_7", pruned_7_espdl);
    benchmark("pruned_7_w16a16", pruned_7_w16a16_espdl);
    benchmark("pruned_8", pruned_8_espdl);
    benchmark("pruned_8_w16a16", pruned_8_w16a16_espdl);
    benchmark("aligned_1", aligned_1_espdl);
    benchmark("aligned_1_w16a16", aligned_1_w16a16_espdl);
    benchmark("aligned_2", aligned_2_espdl);
    benchmark("aligned_2_w16a16", aligned_2_w16a16_espdl);
    benchmark("aligned_3", aligned_3_espdl);
    benchmark("aligned_3_w16a16", aligned_3_w16a16_espdl);
}
