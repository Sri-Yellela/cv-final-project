#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <numeric> // Needed for std::sort if you use the 'largest face' logic
#include <windows.h>
#include <commdlg.h>

// Opens a Win32 file‑open dialog and returns the chosen path (ANSI).
std::string openFileDialog(const char* dialogTitle, const char* filter)
{
    OPENFILENAMEA ofn;
    CHAR szFile[MAX_PATH] = { 0 };

    ZeroMemory(&ofn, sizeof(ofn));
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = nullptr;          // no owner window
    ofn.lpstrFilter = filter;
    ofn.lpstrFile = szFile;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrTitle = dialogTitle;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;

    if (GetOpenFileNameA(&ofn))
        return std::string(szFile);
    else {
        std::cerr << "File selection cancelled or failed.\n";
        std::exit(-1);
    }
}

// --- Helper Function: Preprocess face for DNN using blobFromImage ---
// Creates a blob suitable for the DNN input
cv::Mat preprocessFaceBlob(const cv::Mat& face_roi, const cv::Size& target_size) {
    // Convert the BGR face ROI to a blob.
    // Parameters:
    //   image:       Input image (expects BGR).
    //   scalefactor: Multiplier for image values (1.0 = no scaling).
    //   size:        The target size for the network input (e.g., 112x112).
    //   mean:        Scalar values to subtract from channels.
    //   swapRB:      false, because the input is already BGR.
    //   crop:        false, we resize the whole ROI.
    //   ddepth:      CV_32F, networks typically expect float32 input.
    return cv::dnn::blobFromImage(face_roi, 1.0, target_size, cv::Scalar(), false, false, CV_32F);
}

// --- Helper Function: Get Face Embedding using DNN ---
// Accepts the pre-calculated blob
cv::Mat getEmbedding(cv::dnn::Net& net, const cv::Mat& input_blob) {
    // Set the input blob to the network
    net.setInput(input_blob);
    // Perform forward pass to get the embedding
    return net.forward();
}

// --- Helper Function: Calculate Cosine Similarity ---
double calculateCosineSimilarity(const cv::Mat& vecA, const cv::Mat& vecB) {
    if (vecA.rows != 1 || vecB.rows != 1 ||
        vecA.cols != vecB.cols || vecA.type() != vecB.type())
    {
        std::cerr << "Error: Input vectors incompatible for cosine similarity.\n";
        return -1.0;
    }
    if (vecA.type() != CV_32F) {
        std::cerr << "Error: Vectors must be of type CV_32F for dot product.\n";
        return -1.0;
    }
    // Assuming they are already L2 normalized
    return vecA.dot(vecB);
}

// --- Helper Function: L2 Normalize a vector ---
void normalizeL2(cv::Mat& vector) {
    if (vector.rows == 1 && vector.cols > 0 && vector.type() == CV_32F) {
        cv::normalize(vector, vector, 1.0, 0.0, cv::NORM_L2);
    }
    else if (vector.empty() || vector.type() != CV_32F) {
        std::cerr << "Warning: Cannot normalize empty or non-float vector.\n";
    }
    else {
        std::cerr << "Warning: Cannot normalize non-row vector. Size: "
            << vector.rows << "x" << vector.cols << "\n";
    }
}

int main(int argc, char** argv) {
    // --- Argument Handling (now allows interactive selection if missing) ---
    std::string ref_image_path, target_image_path, cascade_path, model_path;
    if (argc == 5) {
        ref_image_path = argv[1];
        target_image_path = argv[2];
        cascade_path = argv[3];
        model_path = argv[4];
    }
    else {
        ref_image_path = openFileDialog(
            "Select reference image",
            "Image Files\0*.jpg;*.png;*.bmp\0All Files\0*.*\0"
        );
        target_image_path = openFileDialog(
            "Select target image",
            "Image Files\0*.jpg;*.png;*.bmp\0All Files\0*.*\0"
        );
        cascade_path = openFileDialog(
            "Select Haarcascade XML file",
            "XML Files\0*.xml\0All Files\0*.*\0"
        );
        model_path = openFileDialog(
            "Select DNN model (ONNX)",
            "ONNX Model\0*.onnx\0All Files\0*.*\0"
        );
    }

    const cv::Size recognition_input_size(112, 112); // SFace model input size
    const double similarity_threshold = 0.4;       // Cosine-similarity threshold
    // You might need to tune this based on experimentation.
    // Common SFace thresholds are often expressed as Cosine Distance (lower is better),
    // e.g., 0.637 for Cosine Distance corresponds to 1 - 0.637 = 0.363 Cosine Similarity.
    // If using raw dot product after normalization, aim for values closer to 1. Let's stick to cosine similarity interpretation for now.
    // A higher threshold (e.g., 0.8 or 0.9) might be too strict initially. Let's try 0.363 from typical benchmarks first.
    // --- Load Cascade Classifier ---
    cv::CascadeClassifier face_cascade;
    if (!face_cascade.load(cascade_path)) {
        std::cerr << "Error: Could not load face cascade classifier: "
            << cascade_path << "\n";
        return -1;
    }

    // --- Load DNN Face Recognition Model ---
    cv::dnn::Net recognition_net;
    try {
        recognition_net = cv::dnn::readNet(model_path);
        if (recognition_net.empty()) {
            std::cerr << "Error: Failed to load DNN model from "
                << model_path << ".\n";
            return -1;
        }
        recognition_net.setPreferableBackend(cv::dnn::DNN_BACKEND_DEFAULT);
        recognition_net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        std::cout << "DNN model loaded successfully.\n";
    }
    catch (const cv::Exception& e) {
        std::cerr << "Error: Exception during DNN model loading: "
            << e.what() << "\n";
        return -1;
    }

    // --- Process Reference Image ---
    std::cout << "Processing reference image: "
        << ref_image_path << std::endl;
    cv::Mat ref_image = cv::imread(ref_image_path, cv::IMREAD_COLOR);
    if (ref_image.empty()) {
        std::cerr << "Error: Could not read reference image: "
            << ref_image_path << "\n";
        return -1;
    }

    cv::Mat ref_gray;
    cv::cvtColor(ref_image, ref_gray, cv::COLOR_BGR2GRAY);
    cv::equalizeHist(ref_gray, ref_gray);

    std::vector<cv::Rect> ref_faces;
    face_cascade.detectMultiScale(
        ref_gray, ref_faces, 1.1, 3, 0, cv::Size(60, 60)
    );

    if (ref_faces.empty()) {
        std::cerr << "Error: No face detected in the reference image.\n";
        return -1;
    }
    if (ref_faces.size() > 1) {
        std::cout << "Warning: Multiple faces detected in "
            "reference image. Using the largest one.\n";
        std::sort(ref_faces.begin(), ref_faces.end(),
            [](const cv::Rect& a, const cv::Rect& b) {
                return a.area() > b.area();
            }
        );
    }

    cv::Rect ref_face_roi_rect = ref_faces[0];
    cv::Mat ref_face_roi = ref_image(ref_face_roi_rect);

    // Use blobFromImage
    cv::Mat ref_blob = preprocessFaceBlob(
        ref_face_roi, recognition_input_size
    );
    cv::Mat ref_embedding = getEmbedding(
        recognition_net, ref_blob
    );
    // — Flatten to 1×N and L2‑normalize so dot(ref,ref)=1
    ref_embedding = ref_embedding.reshape(1, 1);
    normalizeL2(ref_embedding);

    // — Clone to own memory so later forward() calls don’t overwrite it
    ref_embedding = ref_embedding.clone();

    // — Debug: print first 5 elements of the reference embedding
    std::cout << "REF emb[0..4]: ";
    for (int i = 0; i < 5; ++i) {
        std::cout << ref_embedding.at<float>(0, i) << " ";
    }
    std::cout << std::endl; 

    if (ref_embedding.empty() || ref_embedding.total() == 0) {
        std::cerr << "Error: Failed to generate embedding for "
            "reference face.\n";
        return -1;
    }
    std::cout << "Reference face embedding calculated. Size: "
        << ref_embedding.rows << "x" << ref_embedding.cols
        << std::endl;

    // --- Process Target Image ---
    std::cout << "Processing target image: "
        << target_image_path << std::endl;
    cv::Mat target_image = cv::imread(
        target_image_path, cv::IMREAD_COLOR
    );
    if (target_image.empty()) {
        std::cerr << "Error: Could not read target image: "
            << target_image_path << "\n";
        return -1;
    }

    cv::Mat target_gray;
    cv::cvtColor(target_image, target_gray, cv::COLOR_BGR2GRAY);
    cv::equalizeHist(target_gray, target_gray);

    std::vector<cv::Rect> target_faces;
    face_cascade.detectMultiScale(
        target_gray, target_faces, 1.1, 3, 0, cv::Size(30, 30)
    );
    std::cout << "Detected " << target_faces.size()
        << " faces in the target image." << std::endl;

    // --- Compare Detected Faces ---
    int matches_found = 0;
    for (const cv::Rect& target_face_rect : target_faces) {
        cv::Mat target_face_roi =
            target_image(target_face_rect);

        // Use blobFromImage
        cv::Mat target_blob = preprocessFaceBlob(
            target_face_roi, recognition_input_size
        );
        cv::Mat target_embedding = getEmbedding(
            recognition_net, target_blob
        );

        if (target_embedding.empty() ||
            target_embedding.total() == 0)
        {
            std::cerr << "Warning: Failed to generate embedding "
                "for a target face. Skipping.\n";
            continue;
        }
        // — Flatten to 1×N and L2‑normalize so dot(trg,trg)=1
        target_embedding = target_embedding.reshape(1, 1);
        normalizeL2(target_embedding);

        // — Debug: print first 5 elements of the target embedding
        std::cout << "TRG emb[0..4]: ";
        for (int i = 0; i < 5; ++i) {
            std::cout << target_embedding.at<float>(0, i) << " ";
        }
        std::cout << std::endl;

        // — Debug: print L2 distance between ref & target
        double l2dist = cv::norm(ref_embedding - target_embedding);
        std::cout << "L2 dist: " << l2dist << std::endl;

		// --- Calculate Cosine Similarity ---
        double similarity = calculateCosineSimilarity(
            ref_embedding, target_embedding
        );

        cv::Scalar rect_color;
        std::string label;
        std::cout << "Comparing face at ("
            << target_face_rect.x << ","
            << target_face_rect.y
            << ") - Similarity: "
            << similarity << std::endl;

        if (similarity >= similarity_threshold) {
            rect_color = cv::Scalar(0, 255, 0);
            label = "Match ("
                + std::to_string(similarity)
                .substr(0, 4) + ")";
            matches_found++;
        }
        else {
            rect_color = cv::Scalar(0, 0, 255);
            label = "No Match ("
                + std::to_string(similarity)
                .substr(0, 4) + ")";
        }

        cv::rectangle(
            target_image, target_face_rect, rect_color, 2
        );
        cv::Point label_origin(
            target_face_rect.x, target_face_rect.y - 10
        );
        if (label_origin.y < 5)
            label_origin.y = target_face_rect.y + 15;
        cv::putText(
            target_image, label, label_origin,
            cv::FONT_HERSHEY_SIMPLEX, 0.5, rect_color, 1
        );
    }

    std::cout << "Finished processing target image. Matches found: "
        << matches_found << std::endl;

    // --- Display Result ---
    cv::namedWindow("Face Recognition Result",
        cv::WINDOW_AUTOSIZE);
    cv::imshow("Face Recognition Result", target_image);

    // --- Wait for User Interaction ---
    std::cout << "Press any key in the image window to exit."
        << std::endl;
    cv::waitKey(0);

    return 0;
}
