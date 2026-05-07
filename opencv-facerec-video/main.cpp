#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/videoio.hpp> // Include for VideoCapture
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <numeric> // Needed for std::sort

// --- Helper Functions (Keep these exactly the same as in the corrected Step 3) ---

// Creates a blob suitable for the DNN input
cv::Mat preprocessFaceBlob(const cv::Mat& face_roi, const cv::Size& target_size) {
    return cv::dnn::blobFromImage(face_roi, 1.0, target_size, cv::Scalar(), false, false, CV_32F);
}

// Accepts the pre-calculated blob
cv::Mat getEmbedding(cv::dnn::Net& net, const cv::Mat& input_blob) {
    net.setInput(input_blob);
    return net.forward();
}

// Calculates Cosine Similarity
double calculateCosineSimilarity(const cv::Mat& vecA, const cv::Mat& vecB) {
     if (vecA.rows != 1 || vecB.rows != 1 || vecA.cols != vecB.cols || vecA.type() != vecB.type()) {
        // Don't print error constantly in video loop, return low similarity instead
        return -1.0;
    }
     if (vecA.type() != CV_32F || vecB.type() != CV_32F) {
          return -1.0;
     }
    return vecA.dot(vecB); // Assumes vectors are L2 normalized before calling
}

// L2 Normalizes a vector
void normalizeL2(cv::Mat& vector) {
    if (vector.rows == 1 && vector.cols > 0 && vector.type() == CV_32F) {
        cv::normalize(vector, vector, 1.0, 0.0, cv::NORM_L2);
    }
    // Avoid excessive warnings in video loop
}

// --- Main Function ---
int main(int argc, char** argv) {
    // --- Argument Handling ---
    // Now takes Reference Image, Video File, Cascade, DNN Model
    if (argc != 5) {
        std::cerr << "Error: Incorrect number of arguments." << std::endl;
        std::cerr << "Usage: " << argv[0] << " <RefImagePath> <VideoPath> <CascadePath> <DNNModelPath>" << std::endl;
        return -1;
    }

    std::string ref_image_path = argv[1];
    std::string video_path = argv[2]; // Changed from target_image_path
    std::string cascade_path = argv[3];
    std::string model_path = argv[4];

    const cv::Size recognition_input_size = cv::Size(112, 112);
    const double similarity_threshold = 0.363; // Adjust as needed

    // --- Load Cascade Classifier ---
    cv::CascadeClassifier face_cascade;
    if (!face_cascade.load(cascade_path)) {
        std::cerr << "Error: Could not load face cascade classifier: " << cascade_path << std::endl;
        return -1;
    }

    // --- Load DNN Face Recognition Model ---
    cv::dnn::Net recognition_net;
    try {
        recognition_net = cv::dnn::readNet(model_path);
        if (recognition_net.empty()) {
             std::cerr << "Error: Failed to load DNN model from " << model_path << ". Network is empty." << std::endl;
             return -1;
        }
        recognition_net.setPreferableBackend(cv::dnn::DNN_BACKEND_DEFAULT);
        recognition_net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
         std::cout << "DNN model loaded successfully." << std::endl;
    } catch (const cv::Exception& e) {
        std::cerr << "Error: Exception during DNN model loading: " << e.what() << std::endl;
        return -1;
    }

    // --- Process Reference Image (Done ONCE) ---
    std::cout << "Processing reference image: " << ref_image_path << std::endl;
    cv::Mat ref_image = cv::imread(ref_image_path, cv::IMREAD_COLOR);
    if (ref_image.empty()) {
        std::cerr << "Error: Could not read reference image: " << ref_image_path << std::endl;
        return -1;
    }

    cv::Mat ref_gray;
    cv::cvtColor(ref_image, ref_gray, cv::COLOR_BGR2GRAY);
    cv::equalizeHist(ref_gray, ref_gray);

    std::vector<cv::Rect> ref_faces;
    face_cascade.detectMultiScale(ref_gray, ref_faces, 1.1, 3, 0, cv::Size(60, 60));

    if (ref_faces.empty()) {
        std::cerr << "Error: No face detected in the reference image." << std::endl;
        return -1;
    }
    if (ref_faces.size() > 1) {
        std::cout << "Warning: Multiple faces detected in reference image. Using the largest one." << std::endl;
         std::sort(ref_faces.begin(), ref_faces.end(), [](const cv::Rect& a, const cv::Rect& b){
             return a.area() > b.area();
         });
    }

    cv::Rect ref_face_roi_rect = ref_faces[0];
    cv::Mat ref_face_roi = ref_image(ref_face_roi_rect);

    cv::Mat ref_blob = preprocessFaceBlob(ref_face_roi, recognition_input_size);
    cv::Mat ref_embedding = getEmbedding(recognition_net, ref_blob);
    normalizeL2(ref_embedding);

    if(ref_embedding.empty() || ref_embedding.total() == 0) {
        std::cerr << "Error: Failed to generate embedding for reference face." << std::endl;
        return -1;
    }
     std::cout << "Reference face embedding calculated." << std::endl;

    // --- Open Video File ---
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open video file: " << video_path << std::endl;
        return -1;
    }
    std::cout << "Opened video file: " << video_path << std::endl;

    // --- Process Video Frames (Loop) ---
    cv::Mat frame;
    cv::Mat frame_gray;
    std::vector<cv::Rect> target_faces;
    int frame_count = 0;

    std::cout << "Processing video... Press 'q' in the display window to quit." << std::endl;

    while (true) {
        // Read next frame
        cap >> frame; // Or cap.read(frame);

        // Check if frame is empty (end of video)
        if (frame.empty()) {
            std::cout << "End of video reached." << std::endl;
            break;
        }
        frame_count++;

        // --- Face Detection on Current Frame ---
        cv::cvtColor(frame, frame_gray, cv::COLOR_BGR2GRAY);
        cv::equalizeHist(frame_gray, frame_gray);
        face_cascade.detectMultiScale(frame_gray, target_faces, 1.1, 3, 0, cv::Size(30, 30));

        // --- Compare Detected Faces ---
        for (const cv::Rect& target_face_rect : target_faces) {
            cv::Mat target_face_roi = frame(target_face_rect); // Extract from current color frame

            cv::Mat target_blob = preprocessFaceBlob(target_face_roi, recognition_input_size);
            cv::Mat target_embedding = getEmbedding(recognition_net, target_blob);

            // Check if embedding is valid before normalizing
            if(target_embedding.empty() || target_embedding.total() == 0) {
                 // Silently skip if embedding failed for a frame
                 continue;
            }
            normalizeL2(target_embedding);

            // Calculate similarity
            double similarity = calculateCosineSimilarity(ref_embedding, target_embedding);

            // Draw rectangle and label based on similarity
            cv::Scalar rect_color;
            std::string label;

            if (similarity >= similarity_threshold) {
                rect_color = cv::Scalar(0, 255, 0); // Green for match
                label = "Match (" + std::to_string(similarity).substr(0, 4) + ")";
            } else {
                rect_color = cv::Scalar(0, 0, 255); // Red for no match
                // Optionally hide "No Match" label in video for cleaner look
                // label = "No Match (" + std::to_string(similarity).substr(0, 4) + ")";
                label = ""; // Or just draw the red box without text
            }

            // Draw rectangle
            cv::rectangle(frame, target_face_rect, rect_color, 2);

            // Add label (only if label is not empty)
            if (!label.empty()) {
                 cv::Point label_origin = cv::Point(target_face_rect.x, target_face_rect.y - 10);
                 if (label_origin.y < 5) label_origin.y = target_face_rect.y + 15; // Adjust if too high
                 cv::putText(frame, label, label_origin, cv::FONT_HERSHEY_SIMPLEX, 0.5, rect_color, 1);
            }
        } // End loop through detected faces in frame

        // --- Display Processed Frame ---
        cv::imshow("Video Face Recognition (Press 'q' to quit)", frame);

        // --- Wait for Key Press (1ms delay) & Check for Quit ---
        char key = (char)cv::waitKey(1); // Wait 1 ms
        if (key == 'q' || key == 27) { // Quit on 'q' or ESC key
            std::cout << "Quitting." << std::endl;
            break;
        }
    } // End video processing loop

    // --- Cleanup ---
    cap.release(); // Release the video capture object
    cv::destroyAllWindows(); // Close all OpenCV windows

    std::cout << "Processed " << frame_count << " frames." << std::endl;
    return 0;
}