/* FAST corner detector algorithm implementation.
 * @file
 * @date 2018-10-16
 * @author Anonymous
 */

#include "cvlib.hpp"

#include <ctime>

namespace cvlib
{
// static
cv::Ptr<corner_detector_fast> corner_detector_fast::create()
{
    return cv::makePtr<corner_detector_fast>();
}

void corner_detector_fast::detect(cv::InputArray image, CV_OUT std::vector<cv::KeyPoint>& keypoints, cv::InputArray /*mask = cv::noArray()*/)
{
    keypoints.clear();
    cv::Mat img = image.getMat();

    if (img.empty())
        return;

    if (img.channels() == 3)
        cv::cvtColor(img, img, cv::COLOR_BGR2GRAY);

    const int radius = 3;
    const int threshold = 20;
    const int N = 12;
    const cv::Point offsets[16] = {
        { 0, -3}, { 1, -3}, { 2, -2}, { 3, -1},
        { 3,  0}, { 3,  1}, { 2,  2}, { 1,  3},
        { 0,  3}, {-1,  3}, {-2,  2}, {-3,  1},
        {-3,  0}, {-3, -1}, {-2, -2}, {-1, -3}
    };
    const int quickIndices[4] = {0, 4, 8, 12};

    for (int y = radius; y < img.rows - radius; ++y)
    {
        for (int x = radius; x < img.cols - radius; ++x)
        {
            int intensity = img.at<uchar>(y, x);

            int quickBright = 0;
            int quickDark = 0;

            for (int i : quickIndices)
            {
                int neighbor = img.at<uchar>(
                    y + offsets[i].y,
                    x + offsets[i].x
                );

                if (neighbor > intensity + threshold)
                    ++quickBright;
                else if (neighbor < intensity - threshold)
                    ++quickDark;
            }

            if (quickBright < 3 && quickDark < 3)
                continue;

            int states[16] = {};
            for (int i = 0; i < 16; ++i)
            {
                int neighbor = img.at<uchar>(
                    y + offsets[i].y,
                    x + offsets[i].x
                );

                if (neighbor > intensity + threshold)
                    states[i] = 1;
                else if (neighbor < intensity - threshold)
                    states[i] = -1;
                else
                    states[i] = 0;
            }

            int brightCount = 0;
            int darkCount = 0;
            bool isCorner = false;

            for (int i = 0; i < 16 + N - 1; ++i)
            {
                int state = states[i % 16];
                if (state == 1)
                    ++brightCount;
                else
                    brightCount = 0;

                if (state == -1)
                    ++darkCount;
                else
                    darkCount = 0;

                if (brightCount >= N || darkCount >= N)
                {
                    isCorner = true;
                    break;
                }
            }

            if (isCorner)
                keypoints.emplace_back(x, y, 7.0f);
        }
    }
}

void corner_detector_fast::compute(cv::InputArray, std::vector<cv::KeyPoint>& keypoints, cv::OutputArray descriptors)
{
    std::srand(unsigned(std::time(0))); // \todo remove me
    // \todo implement any binary descriptor
    const int desc_length = 2;
    descriptors.create(static_cast<int>(keypoints.size()), desc_length, CV_32S);
    auto desc_mat = descriptors.getMat();
    desc_mat.setTo(0);

    int* ptr = reinterpret_cast<int*>(desc_mat.ptr());
    for (const auto& pt : keypoints)
    {
        for (int i = 0; i < desc_length; ++i)
        {
            *ptr = std::rand();
            ++ptr;
        }
    }
}

void corner_detector_fast::detectAndCompute(cv::InputArray, cv::InputArray, std::vector<cv::KeyPoint>&, cv::OutputArray descriptors, bool /*= false*/)
{
    // \todo implement me
}
} // namespace cvlib
