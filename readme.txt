We assume you have a consistent project structure like this:
face_recognition_project/
├── main.cpp                   # Will be replaced for each step
├── CMakeLists.txt             # Will be replaced for each step
├── haarcascade_frontalface_alt.xml # Haar cascade file
├── face_recognition_sface_2021dec.onnx # DNN model file
├── reference.jpg              # Your reference face image
├── target_image.jpg           # A target image file
├── target_video.mp4           # A target video file
└── build/                     # Build directory (created during compilation)
    ├── (CMake cache files)
    ├── (Makefiles or project files)
    └── (Executables will appear here)
Use code with caution.
Prerequisites (Do Once):
Install: Ensure you have a C++ compiler, CMake, and the OpenCV library (with core, imgcodecs, highgui, imgproc, objdetect, dnn, videoio modules and development headers) installed.
Download Files: Place the haarcascade_frontalface_alt.xml and face_recognition_sface_2021dec.onnx files into your main project directory (face_recognition_project/).
Prepare Images/Video: Place your reference.jpg, target_image.jpg, and target_video.mp4 files into the main project directory (face_recognition_project/).
Program 1: Static Image Face Recognition (face_recognizer)
Goal: Find the reference face in a static target image file.
Get Code:
Copy the main.cpp code from the Step 3 response (the one using cv::dnn::blobFromImage and handling image files) and save it as face_recognition_project/main.cpp.
Copy the CMakeLists.txt code from the Step 3 response (the one finding core imgcodecs highgui imgproc objdetect dnn modules and naming the project FaceRecognizer) and save it as face_recognition_project/CMakeLists.txt.
Compile:
Open your terminal or command prompt.
Navigate to your project directory: cd path/to/face_recognition_project
Create the build directory if it doesn't exist: mkdir build
Navigate into the build directory: cd build
Optional but recommended: If you compiled previous steps here, clear the cache: rm -rf * (use with caution!) or at least rm CMakeCache.txt.
Run CMake to configure the build:
cmake ..
Use code with caution.
Bash
(If OpenCV isn't found automatically, add -DOpenCV_DIR=/path/to/opencv/build)
Compile the code:
make
Use code with caution.
Bash
(Or cmake --build .)
This should create an executable named face_recognizer (or face_recognizer.exe) inside the build directory.
Run:
Make sure you are still inside the build directory in your terminal.
Execute the program, providing the paths to the reference image, target image, cascade file, and DNN model file:
./face_recognizer ../reference.jpg ../target_image.jpg ../haarcascade_frontalface_alt.xml ../face_recognition_sface_2021dec.onnx
Use code with caution.
Bash
(Adjust ../ if your files are elsewhere relative to the build directory).
Observe: A window should pop up displaying target_image.jpg. Faces matching the reference will have a green box and "Match" label; others will have a red box and "No Match" label. Press any key in the window to close it.
Program 2: Video File Face Recognition (video_face_recognizer)
Goal: Find the reference face in a video file frame-by-frame.
Get Code:
Copy the main.cpp code from the Step 4 response (the one using cv::VideoCapture(video_path) and looping through frames) and save it as face_recognition_project/main.cpp, overwriting the previous version.
Copy the CMakeLists.txt code from the Step 4 response (the one finding videoio module and naming the project VideoFaceRecognizer) and save it as face_recognition_project/CMakeLists.txt, overwriting the previous version.
Compile:
Open your terminal or command prompt.
Navigate to your project directory: cd path/to/face_recognition_project
Navigate into the build directory: cd build
Clean the build directory (important because CMakeLists.txt changed): rm -rf * or at least rm CMakeCache.txt.
Run CMake to configure the build:
cmake ..
Use code with caution.
Bash
(Add -DOpenCV_DIR if needed)
Compile the code:
make
Use code with caution.
Bash
This should create an executable named video_face_recognizer (or video_face_recognizer.exe).
Run:
Make sure you are still inside the build directory.
Execute the program, providing paths to the reference image, target video file, cascade file, and DNN model file:
./video_face_recognizer ../reference.jpg ../target_video.mp4 ../haarcascade_frontalface_alt.xml ../face_recognition_sface_2021dec.onnx
Use code with caution.
Bash
Observe: A window should pop up displaying frames from target_video.mp4. Matching faces get green boxes, non-matching get red. Press 'q' or 'Esc' in the window to stop processing, or wait for the video to end.
Program 3: Live Webcam Face Recognition (webcam_face_recognizer)
Goal: Find the reference face in the live feed from your webcam.
Get Code:
Copy the main.cpp code from the Step 5 response (the one using cv::VideoCapture(camera_index)) and save it as face_recognition_project/main.cpp, overwriting the previous version.
Copy the CMakeLists.txt code from the Step 5 response (the one naming the project WebcamFaceRecognizer) and save it as face_recognition_project/CMakeLists.txt, overwriting the previous version.
Compile:
Open your terminal or command prompt.
Navigate to your project directory: cd path/to/face_recognition_project
Navigate into the build directory: cd build
Clean the build directory again: rm -rf * or at least rm CMakeCache.txt.
Run CMake to configure the build:
cmake ..
Use code with caution.
Bash
(Add -DOpenCV_DIR if needed)
Compile the code:
make
Use code with caution.
Bash
This should create an executable named webcam_face_recognizer (or webcam_face_recognizer.exe).
Run:
Make sure you are still inside the build directory.
Execute the program, providing paths to the reference image, cascade file, and DNN model file:
./webcam_face_recognizer ../reference.jpg ../haarcascade_frontalface_alt.xml ../face_recognition_sface_2021dec.onnx
Use code with caution.
Bash
Optional: If your default camera (index 0) isn't the one you want, specify the index (e.g., 1):
./webcam_face_recognizer ../reference.jpg ../haarcascade_frontalface_alt.xml ../face_recognition_sface_2021dec.onnx 1
Use code with caution.
Bash
Observe: A window should pop up showing your live webcam feed. Matching faces get green boxes, non-matching get red. Press 'q' or 'Esc' in the window to stop the feed and exit.