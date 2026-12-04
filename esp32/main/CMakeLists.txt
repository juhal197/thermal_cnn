idf_build_get_property(component_targets __COMPONENT_TARGETS)
if ("___idf_espressif__esp-dl" IN_LIST component_targets)
   idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
elseif("___idf_esp-dl" IN_LIST component_targets)
   idf_component_get_property(espdl_dir esp-dl COMPONENT_DIR)
endif()
set(cmake_dir ${espdl_dir}/fbs_loader/cmake)
include(${cmake_dir}/utilities.cmake)
set(embed_files ../../quantization/model.espdl
                ../../quantization/model_w16a16.espdl
                ../../quantization/pruned_1.espdl
                ../../quantization/pruned_1_w16a16.espdl
                ../../quantization/pruned_2.espdl
                ../../quantization/pruned_2_w16a16.espdl
                ../../quantization/pruned_3.espdl
                ../../quantization/pruned_3_w16a16.espdl
                ../../quantization/pruned_4.espdl
                ../../quantization/pruned_4_w16a16.espdl
                ../../quantization/pruned_5.espdl
                ../../quantization/pruned_5_w16a16.espdl
                ../../quantization/pruned_6.espdl
                ../../quantization/pruned_6_w16a16.espdl
                ../../quantization/pruned_7.espdl
                ../../quantization/pruned_7_w16a16.espdl
                ../../quantization/pruned_8.espdl
                ../../quantization/pruned_8_w16a16.espdl
                ../../quantization/aligned_1.espdl
                ../../quantization/aligned_1_w16a16.espdl
                ../../quantization/aligned_2.espdl
                ../../quantization/aligned_2_w16a16.espdl
                ../../quantization/aligned_3.espdl
                ../../quantization/aligned_3_w16a16.espdl
)

idf_component_register(SRCS "main.cpp")

foreach(embed_file ${embed_files})
    target_add_aligned_binary_data(${COMPONENT_LIB} ${embed_file} BINARY)
endforeach()
