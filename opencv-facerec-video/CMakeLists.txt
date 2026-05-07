cmake_minimum_required(VERSION 3.10)
project(VideoFaceRecognizer CXX) # Updated project name

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# --- Find OpenCV Package ---
# Added 'videoio' to the components list
find_package(OpenCV REQUIRED core imgcodecs highgui imgproc objdetect dnn videoio)

message(STATUS "Found OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include directories: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")

include_directories(${OpenCV_INCLUDE_DIRS})

# Renamed executable
add_executable(video_face_recognizer main.cpp)

# Link the necessary OpenCV libraries (including videoio)
target_link_libraries(video_face_recognizer PRIVATE ${OpenCV_LIBS})