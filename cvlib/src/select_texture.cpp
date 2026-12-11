/* Split and merge segmentation algorithm implementation.
 * @file
 * @date 2018-09-18
 * @author Anonymous
 */

#include "cvlib.hpp"
#include <cmath>

namespace
{
struct descriptor : public std::vector<double>
{
    using std::vector<double>::vector;
    descriptor operator-(const descriptor& right) const
    {
        descriptor temp = *this;
        for (size_t i = 0; i < temp.size(); ++i)
        {
            temp[i] -= right[i];
        }
        return temp;
    }

    double norm_l1() const
    {
        double res = 0.0;
        for (auto v : *this)
        {
            res += std::abs(v);
        }
        return res;
    }

    double norm_l2() const
    {
        double res = 0.0;
        for (auto v : *this)
        {
            res += v * v;
        }
        return std::sqrt(res);
    }
};

void calculateDescriptorMaps(const cv::Mat& image,
                             int kernel_size,
                             const cv::Size& windowSize,
                             std::vector<cv::Mat>& maps)
{
    maps.clear();

    for (double lm : {6.0, 12.0})
    {
        const double sig = lm / 2.0;

        for (int angle = 0; angle < 180; angle += 45)
        {
            const double th = angle * CV_PI / 180.0;

            for (double gm : {0.5, 1.0})
            {
                for (double ps : {0.0, CV_PI / 2})
                {
                    cv::Mat kernel = cv::getGaborKernel(
                        cv::Size(kernel_size, kernel_size),
                        sig, th, lm, gm, ps);

                    cv::Mat response;
                    cv::filter2D(image, response, CV_32F, kernel);

                    cv::Mat mean;
                    cv::Mat meanSquare;

                    cv::boxFilter(response, mean,
                                  CV_64F, windowSize);

                    cv::sqrBoxFilter(response, meanSquare,
                                     CV_64F, windowSize);

                    cv::Mat variance = meanSquare - mean.mul(mean);

                    cv::max(variance, 0.0, variance);

                    cv::Mat dev;
                    cv::sqrt(variance, dev);

                    maps.emplace_back(mean);
                    maps.emplace_back(dev);
                }
            }
        }
    }
}

void calculateDescriptor(const std::vector<cv::Mat>& maps,
                         const cv::Point& center,
                         descriptor& descr)
{
    descr.clear();

    for (const auto& map : maps)
    {
        descr.emplace_back(map.at<double>(center.y, center.x));
    }
}

} // namespace

namespace cvlib
{
cv::Mat select_texture(const cv::Mat& image,
                       const cv::Rect& roi,
                       double eps)
{
    int kernel_size = std::min(roi.height, roi.width) / 2;

    if (kernel_size % 2 == 0)
    {
        ++kernel_size;
    }

    std::vector<cv::Mat> maps;
    calculateDescriptorMaps(image, kernel_size, roi.size(), maps);

    descriptor reference;

    const cv::Point referenceCenter(
        roi.x + roi.width / 2,
        roi.y + roi.height / 2);

    calculateDescriptor(maps, referenceCenter, reference);

    cv::Mat res = cv::Mat::zeros(image.size(), CV_8UC1);

    descriptor test(reference.size());

    for (int y = 0; y <= image.rows - roi.height; ++y)
    {
        for (int x = 0; x <= image.cols - roi.width; ++x)
        {
            const cv::Point center(
                x + roi.width / 2,
                y + roi.height / 2);

            calculateDescriptor(maps, center, test);

            res.at<uchar>(center.y, center.x) =
                255 * ((test - reference).norm_l2() <= eps);
        }
    }

    return res;
}
} // namespace cvlib
