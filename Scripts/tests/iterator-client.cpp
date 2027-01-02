// Instantiate the same public templates as OpenCV's TFLite and ONNX importers
// using the application's FlatBuffers and Protobuf headers.
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <flatbuffers/flatbuffers.h>
#include <google/protobuf/repeated_ptr_field.h>

int main() {
    using Number = flatbuffers::Vector<int>::const_iterator;
    const int dimensions[] = {1, 3, 32, 32};
    const auto *data = reinterpret_cast<const unsigned char *>(dimensions);
    cv::MatShape shape(Number(data, 0), Number(data, 4));
    if (shape.size() != 4 || shape[1] != 3) return 1;

    using Name = google::protobuf::RepeatedPtrField<std::string>::const_iterator;
    std::string first = "sky", second = "ocean";
    void *names[] = {&first, &second};
    auto strings = cv::dnn::DictValue::arrayString(Name(names), 2);
    return strings.size() == 2 && strings.getStringValue(1) == second ? 0 : 2;
}
