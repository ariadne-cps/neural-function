include_directories(${Python3_INCLUDE_DIRS})
get_target_property(PYTHON_COMMON_SOURCE_DIR pyariadne-python-common SOURCE_DIR)

add_library(pyariadne-neural_function-submodule-obj OBJECT neural_function_submodule.cpp)
target_include_directories(pyariadne-neural_function-submodule-obj PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${PYTHON_COMMON_SOURCE_DIR}/include"
)
target_link_libraries(pyariadne-neural_function-submodule-obj PRIVATE
    pyariadne-python-common
    pybind11::module
    neural_function
)
set_target_properties(pyariadne-neural_function-submodule-obj
    PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(pyariadne-neural_function INTERFACE)
target_sources(pyariadne-neural_function INTERFACE
    $<TARGET_OBJECTS:pyariadne-neural_function-submodule-obj>
)
target_include_directories(pyariadne-neural_function INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
)
target_link_libraries(pyariadne-neural_function INTERFACE
    pyariadne-ann
    pyariadne-function
)

ariadne_add_python_module(NAME neural_function MODULE_IMPORT_NAME pyariadne_neural_function MODULE_SOURCE neural_function_module.cpp)
