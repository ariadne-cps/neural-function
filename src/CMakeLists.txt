add_library(NEURAL_FUNCTION_SRC OBJECT
    neural_function.cpp
    validated.cpp
    taylor.cpp
    function.cpp
)
target_include_directories(NEURAL_FUNCTION_SRC PRIVATE
    "${PROJECT_SOURCE_DIR}/include/neural-function"
)
