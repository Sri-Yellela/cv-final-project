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

// --- Helper Functions (Keep these exactly the same as in Step 4) ---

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
        return -1.0; // Error value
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
}

// --- Main Function ---
int main(int argc, char** argv) {
    // --- Argument Handling ---
    // Now takes Reference Image, Cascade, DNN Model (Webcam is implicit)
    if (argc != 4) {
        std::cerr << "Error: Incorrect number of arguments." << std::endl;
        std::cerr << "Usage: " << argv[0] << " <RefImagePath> <CascadePath> <DNNModelPath> [CameraIndex]" << std::endl;
        std::cerr << "  [CameraIndex] is optional, defaults to 0." << std::endl;
        return -1;
    }

    std::string ref_image_path = argv[1];
    std::string cascade_path = argv[2];
    std::string model_path = argv[3];
    int camera_index = 0; // Default camera
    if (argc == 5) {
        try {
             camera_index = std::stoi(argv[4]);
        } catch (const std::invalid_argument& ia) {
             std::cerr << "Error: Invalid CameraIndex provided. Must be an integer." << std::endl;
             return -1;
        } catch (const std::out_of_range& oor) {
             std::cerr << "Error: CameraIndex out of range." << std::endl;
             return -1;
        }
    }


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

    // --- Open Webcam ---
    // Use camera_index provided by user or default 0
    cv::VideoCapture cap(camera_index);
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open camera with index: " << camera_index << std::endl;
        return -1;
    }
    std::cout << "Opened Camera Index: " << camera_index << std::endl;
    std::cout << "Starting webcam feed... Press 'q' in the display window to quit." << std::endl;

    // --- Process Webcam Frames (Loop) ---
    cv::Mat frame;
    cv::Mat frame_gray;
    std::vector<cv::Rect> target_faces;

    while (true) {
        // Read next frame from camera
        cap >> frame; // Or cap.read(frame);

        // Check if frame is empty (camera error)
        if (frame.empty()) {
            std::cerr << "Error: Received empty frame from camera. Exiting." << std::endl;
            break;
        }

        // --- Face Detection on Current Frame ---
        cv::cvtColor(frame, frame_gray, cv::COLOR_BGR2GRAY);
        cv::equalizeHist(frame_gray, frame_gray);
        // Optional: Flip frame horizontally if webcam feed is mirrored
        // cv::flip(frame, frame, 1);
        // cv::flip(frame_gray, frame_gray, 1);

        face_cascade.detectMultiScale(frame_gray, target_faces, 1.1, 4, 0, cv::Size(40, 40)); // Slightly higher minNeighbors and minSize might be good for webcam

        // --- Compare Detected Faces ---
        for (const cv::Rect& target_face_rect : target_faces) {
            // Ensure ROI is within frame boundaries (sometimes detection goes slightly out)
            cv::Rect valid_roi_rect = target_face_rect & cv::Rect(0, 0, frame.cols, frame.rows);
            if (valid_roi_rect.width <= 0 || valid_roi_rect.height <= 0) continue; // Skip invalid ROI

            cv::Mat target_face_roi = frame(valid_roi_rect); // Extract from current color frame

            cv::Mat target_blob = preprocessFaceBlob(target_face_roi, recognition_input_size);
            cv::Mat target_embedding = getEmbedding(recognition_net, target_blob);

            // Check if embedding is valid before normalizing
            if(target_embedding.empty() || target_embedding.total() == 0) {
                 continue; // Silently skip if embedding failed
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
                label = ""; // Don't label non-matches on webcam feed for clarity
            }

            // Draw rectangle on the original frame using the original detection rect
            cv::rectangle(frame, target_face_rect, rect_color, 2);

            // Add label (only if label is not empty)
            if (!label.empty()) {
                 cv::Point label_origin = cv::Point(target_face_rect.x, target_face_rect.y - 10);
                 if (label_origin.y < 5) label_origin.y = target_face_rect.y + 15; // Adjust if too high
                 cv::putText(frame, label, label_origin, cv::FONT_HERSHEY_SIMPLEX, 0.5, rect_color, 1);
            }
        } // End loop through detected faces in frame

        // --- Display Processed Frame ---
        cv::imshow("Webcam Face Recognition (Press 'q' to quit)", frame);

        // --- Wait for Key Press (1ms delay) & Check for Quit ---
        char key = (char)cv::waitKey(1); // Wait 1 ms for key press
        if (key == 'q' || key == 27) { // Quit on 'q' or ESC key
            std::cout << "Quitting." << std::endl;
            break;
        }
    } // End webcam processing loop

    // --- Cleanup ---
    cap.release(); // Release the camera
    cv::destroyAllWindows(); // Close all OpenCV windows

    return 0;
}