cmake_minimum_required(VERSION 3.10)
project(WebcamFaceRecognizer CXX) # Updated project name

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# --- Find OpenCV Package ---
# Keep same modules as Step 4 (core, imgcodecs, highgui, imgproc, objdetect, dnn, videoio)
find_package(OpenCV REQUIRED core imgcodecs highgui imgproc objdetect dnn videoio)

message(STATUS "Found OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include directories: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")

include_directories(${OpenCV_INCLUDE_DIRS})

# Renamed executable
add_executable(webcam_face_recognizer main.cpp)

# Link the necessary OpenCV libraries
target_link_libraries(webcam_face_recognizer PRIVATE ${OpenCV_LIBS})