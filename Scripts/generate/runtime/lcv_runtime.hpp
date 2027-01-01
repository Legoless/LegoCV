// Converts between OpenCV's C++ types and the types of the C layer.
#pragma once
#include "../Internal.hpp"
#include "../include/Generated/lcv_runtime.h"
#include <opencv2/core.hpp>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace lcv {

// MARK: Matrices

/// Gives a matrix that leaves OpenCV its own pixels. Swift relies on this: a Mat that looks
/// unique there must not share its memory with an input or with the inside of an object.
inline void detach(cv::Mat &m, int headers = 1) {
    if (!m.empty() && (!m.u || m.u->refcount > headers)) m = m.clone();
}

inline const cv::Mat &mat(const lcv_mat *handle) {
    if (!handle) CV_Error(cv::Error::StsNullPtr, "the matrix is NULL");
    return handle->m;
}
inline const cv::Mat &matOrEmpty(const lcv_mat *handle) {
    static const cv::Mat empty;
    return handle ? handle->m : empty;
}

/// A matrix that OpenCV writes to. The handle keeps its own header until commit(), so a call
/// that fails does not lose the matrix.
class Output {
public:
    explicit Output(lcv_mat *handle) : handle(handle) {
        if (!handle) return;
        m = handle->m;
        detach(m, 2);
    }
    void commit() {
        if (!handle) return;
        handle->m = std::move(m);
        detach(handle->m);
    }
    /// For an argument that may be left out.
    cv::_InputOutputArray array() { return handle ? cv::_InputOutputArray(m) : cv::_InputOutputArray(); }
    cv::Mat m;

private:
    lcv_mat *handle;
};

// MARK: Objects

/// Counts the objects behind handles.
struct Counted {
    Counted() noexcept;
    Counted(const Counted &) = delete;
    Counted &operator=(const Counted &) = delete;
    ~Counted();
};

/// The handle struct of a class is the one of its topmost base class.
template <class T> struct handle;
template <class T> using handle_t = typename handle<T>::type;

/// The object behind a handle as a T. Fails instead of guessing when it is something else.
template <class T> cv::Ptr<T> ptr(const handle_t<T> *h) {
    if (!h || !h->p) return {};
    using Root = typename decltype(h->p)::element_type;
    if constexpr (std::is_same_v<Root, T>) return h->p;
    else if constexpr (std::is_polymorphic_v<Root>) {
        auto p = std::dynamic_pointer_cast<T>(h->p);
        if (!p) CV_Error(cv::Error::StsBadArg, "the object has a different class");
        return p;
    } else return std::static_pointer_cast<T>(h->p);
}
template <class T> T &ref(const handle_t<T> *h) {
    auto p = ptr<T>(h);
    if (!p) CV_Error(cv::Error::StsNullPtr, "the object is NULL");
    return *p;     // the handle keeps it alive
}
template <class T> handle_t<T> *wrap(cv::Ptr<T> p) {
    return p ? new handle_t<T>(std::move(p)) : nullptr;
}

// MARK: Values

/// bridge<T>::c is the C type of T. in() reads a borrowed C value and out() makes an owned one
/// from a local copy.
template <class T, class = void> struct bridge;
template <class T> using c_t = typename bridge<T>::c;
template <class T> T in(const c_t<T> &value) { return bridge<T>::in(value); }
template <class T> c_t<T> out(const T &value) { return bridge<T>::out(value); }

template <class T> struct bridge<T, std::enable_if_t<std::is_arithmetic_v<T>>> {
    using c = std::conditional_t<std::is_same_v<T, char>, uint8_t, T>;
    static T in(c v) { return static_cast<T>(v); }
    static c out(T v) { return static_cast<c>(v); }
};
template <class T> struct bridge<T, std::enable_if_t<std::is_enum_v<T>>> {
    using c = int32_t;
    static T in(c v) { return static_cast<T>(v); }
    static c out(T v) { return static_cast<c>(v); }
};

template <class C> C *allocate(size_t count) {
    auto p = static_cast<C *>(std::malloc(sizeof(C) * (count ? count : 1)));
    if (!p) throw std::bad_alloc();
    return p;
}
template <> struct bridge<std::string> {
    using c = lcv_array;
    static std::string in(const c &v) { return v.count ? std::string(static_cast<const char *>(v.data), v.count) : std::string(); }
    static c out(const std::string &v) {
        auto p = allocate<char>(v.size());
        std::memcpy(p, v.data(), v.size());
        return {p, v.size()};
    }
};
template <class T> struct bridge<std::vector<T>> {
    using c = lcv_array;
    static std::vector<T> in(const c &v) {
        std::vector<T> result;
        result.reserve(v.count);
        auto p = static_cast<const c_t<T> *>(v.data);
        for (size_t i = 0; i < v.count; ++i) result.push_back(bridge<T>::in(p[i]));
        return result;
    }
    static c out(const std::vector<T> &v) {
        auto p = allocate<c_t<T>>(v.size());
        for (size_t i = 0; i < v.size(); ++i) p[i] = bridge<T>::out(v[i]);
        return {p, v.size()};
    }
};
template <> struct bridge<cv::Mat> {
    using c = lcv_mat *;
    static cv::Mat in(const c &v) { return mat(v); }
    static c out(const cv::Mat &v) {
        auto p = std::make_unique<lcv_mat>(v);
        detach(p->m, 2);     // v is a local copy, so it and the handle are the two headers
        return p.release();
    }
};
template <class T> struct bridge<cv::Ptr<T>> {
    using c = handle_t<T> *;
    static cv::Ptr<T> in(const c &v) { return ptr<T>(v); }
    static c out(const cv::Ptr<T> &v) { return wrap(v); }
};
template <> struct bridge<cv::MatShape> {
    using c = lcv_core_MatShape;
    static cv::MatShape in(const c &v) {
        if (v.dims < 0) return {};
        if (v.dims == 0) return cv::MatShape::scalar();
        return cv::MatShape(static_cast<size_t>(v.dims), v.size, static_cast<cv::DataLayout>(v.layout), v.C);
    }
    static c out(const cv::MatShape &v) {
        c result{v.dims, v.layout, v.C, {}};
        for (int i = 0; i < v.dims; ++i) result.size[i] = v.p[i];
        return result;
    }
};
static_assert(cv::MatShape::MAX_DIMS == 10, "lcv_core_MatShape has to hold every dimension");

/// Matrices that a call changes in place need their own pixels first.
inline std::vector<cv::Mat> copies(const lcv_array &v) {
    auto result = in<std::vector<cv::Mat>>(v);
    for (auto &m : result) m = m.clone();
    return result;
}

/// Checks at compile time that a method returns its own object, and not a copy of it.
template <class T, class R> void returnsItself(R &&) {
    static_assert(std::is_lvalue_reference_v<R> && std::is_base_of_v<std::decay_t<R>, T>,
                  "the method does not return its own object");
}

} // namespace lcv
