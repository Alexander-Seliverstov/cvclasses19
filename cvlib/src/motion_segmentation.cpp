/* Split and merge segmentation algorithm implementation.
 * @file
 * @date 2018-09-18
 * @author Anonymous
 */

#include "cvlib.hpp"

#include <iostream>

namespace cvlib
{
motion_segmentation::motion_segmentation() = default;

void motion_segmentation::apply(cv::InputArray _image,
                                cv::OutputArray _fgmask,
                                double learningRate)
{
    cv::Mat image = _image.getMat();

    cv::Mat gray;
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image;

    cv::Mat gray_float;
    gray.convertTo(gray_float, CV_32F);

    // Initialize background model
    if (bg_model_.empty() || bg_model_.size() != gray.size())
    {
        bg_model_ = gray_float.clone();

        variance_ = cv::Mat(gray.size(), CV_32F,
                            cv::Scalar(400.0));

        cv::Mat mask = cv::Mat::zeros(gray.size(), CV_8UC1);
        mask.copyTo(_fgmask);

        return;
    }

    // Learning rate
    double alpha = learningRate < 0 ? 0.01 : learningRate;

    // Calculate absolute difference
    cv::Mat diff;
    cv::absdiff(gray_float, bg_model_, diff);

    if (method_ == Method::Mean)
    {
        // Mean Filter
        cv::compare(diff, cv::Scalar(threshold_),
                    _fgmask, cv::CMP_GT);

        cv::accumulateWeighted(gray_float, bg_model_, alpha);
    }
    else if (method_ == Method::OneGaussian)
    {
        // Calculate standard deviation
        cv::Mat sigma;
        cv::sqrt(variance_, sigma);

        // Calculate adaptive threshold
        double k = threshold_ / 20.0;
        cv::Mat limit = k * sigma;

        // Segment foreground
        cv::Mat mask;
        cv::compare(diff, limit, mask, cv::CMP_GT);
        mask.copyTo(_fgmask);

        // Create background mask
        cv::Mat bg_mask;
        cv::bitwise_not(mask, bg_mask);

        // Update mean
        cv::accumulateWeighted(gray_float, bg_model_,
                            alpha, bg_mask);

        // Calculate squared difference using updated mean
        cv::Mat new_diff;
        cv::absdiff(gray_float, bg_model_, new_diff);

        cv::Mat diff_squared;
        cv::multiply(new_diff, new_diff, diff_squared);

        // Update variance
        cv::accumulateWeighted(diff_squared, variance_,
                            alpha, bg_mask);

        // Limit minimum variance
        cv::max(variance_, 25.0, variance_);
    }
}
} // namespace cvlib
