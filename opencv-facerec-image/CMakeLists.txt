cmake_minimum_required(VERSION 3.14)
project(FaceRecognizer CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 2a) Tell CMake where your custom OpenCV was installed
#    Adjust the path if you chose a different install prefix
set(OpenCV_DIR "C:/OpenCV/install")

# 2b) Now find it
find_package(OpenCV REQUIRED
    core imgcodecs highgui imgproc objdetect dnn
)

message(STATUS "Using OpenCV ${OpenCV_VERSION} from ${OpenCV_DIR}")

# 2c) Include and executable
include_directories(${OpenCV_INCLUDE_DIRS})
add_executable(face_recognizer main.cpp)

# 2d) Link against OpenCV (and comdlg32 if you kept the dialogs)
target_link_libraries(face_recognizer
    PRIVATE
      ${OpenCV_LIBS}
      comdlg32
)
