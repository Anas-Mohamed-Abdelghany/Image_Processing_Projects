cmake_minimum_required(VERSION 3.20)

project(FaceRecognitionPipeline LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

# Qt is used for the window, widgets and image file decoding only.
# Image operations and PCA are written in this project. OpenCV is used only
# for the Haar cascade face detector.
find_package(Qt6 REQUIRED COMPONENTS Widgets)
# CascadeClassifier is in objdetect (OpenCV 4) or xobjdetect (OpenCV 5).
find_package(OpenCV REQUIRED COMPONENTS core OPTIONAL_COMPONENTS objdetect xobjdetect)

find_file(HAAR_CASCADE_PATH
    NAMES haarcascade_frontalface_default.xml
    PATHS
        "${CMAKE_SOURCE_DIR}/assets"
        "$ENV{MSYSTEM_PREFIX}/share/opencv5/haarcascades"
        "$ENV{MSYSTEM_PREFIX}/share/opencv4/haarcascades"
        "/usr/share/opencv5/haarcascades"
        "/usr/share/opencv4/haarcascades"
        "/usr/local/share/opencv4/haarcascades"
    NO_DEFAULT_PATH)

if(NOT HAAR_CASCADE_PATH)
    message(WARNING "haarcascade_frontalface_default.xml not found. "
                    "Put it in assets/ or set the OPENCV_CASCADE_FILE variable.")
endif()

add_executable(FaceRecognition
    main.cpp
    include/DataStructures.h
    include/ImageOps.h
    include/FaceRecognitionLogic.h
    include/TaskManager.h
    src/ImageOps.cpp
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
