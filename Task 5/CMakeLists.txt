cmake_minimum_required(VERSION 3.20)

project(FaceRecognitionPipeline LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

find_package(Qt6 REQUIRED COMPONENTS Widgets)
find_package(OpenCV REQUIRED)

# OpenCV 5 moved the Haar cascade classifier to the xobjdetect module.
find_file(HAAR_CASCADE_PATH
    NAMES haarcascade_frontalface_default.xml
    PATHS
        "${OpenCV_INSTALL_PATH}/share/opencv5/haarcascades"
        "$ENV{MSYSTEM_PREFIX}/share/opencv5/haarcascades"
        "/usr/share/opencv5/haarcascades"
        "/usr/local/share/opencv5/haarcascades"
        "/usr/share/opencv4/haarcascades"
    NO_DEFAULT_PATH)

if(NOT HAAR_CASCADE_PATH)
    message(WARNING "haarcascade_frontalface_default.xml not found. "
                    "Set the cascade path in the detector or the OPENCV_CASCADE_FILE variable.")
endif()

add_executable(FaceRecognition
    main.cpp
    include/DataStructures.h
    include/FaceRecognitionLogic.h
    include/TaskManager.h
    src/TaskManager.cpp
    src/DatasetLoader.cpp
    src/FaceDetection.cpp
    src/EigenfaceRecognition.cpp
    src/PerformanceEvaluation.cpp
)

target_include_directories(FaceRecognition PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(FaceRecognition PRIVATE Qt6::Widgets ${OpenCV_LIBS})

if(HAAR_CASCADE_PATH)
    target_compile_definitions(FaceRecognition PRIVATE
        FR_CASCADE_PATH="${HAAR_CASCADE_PATH}")
    message(STATUS "Haar cascade: ${HAAR_CASCADE_PATH}")
endif()
