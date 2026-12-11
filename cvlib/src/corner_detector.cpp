/* FAST corner detector algorithm implementation.
 * @file
 * @date 2018-10-16
 * @author Anonymous
 */

#include "cvlib.hpp"

#include <algorithm>
#include <array>
#include <random>

namespace cvlib
{
namespace
{
    constexpr int BRIEF_RADIUS = 15;
    constexpr int BRIEF_BITS = 256;
    constexpr int BRIEF_BYTES = BRIEF_BITS / 8;

    struct BriefPair
    {
        cv::Point p;
        cv::Point q;
    };

    std::array<BriefPair, BRIEF_BITS> generateBriefPattern()
    {
        std::array<BriefPair, BRIEF_BITS> pattern;

        std::mt19937 generator(42);

        std::uniform_int_distribution<int> distribution(
            -BRIEF_RADIUS, BRIEF_RADIUS
        );

        for (auto& pair : pattern)
        {
            pair.p.x = distribution(generator);
            pair.p.y = distribution(generator);

            do
            {
                pair.q.x = distribution(generator);
                pair.q.y = distribution(generator);
            }
            while (pair.p == pair.q);
        }

        return pattern;
    }

    const auto BRIEF_PATTERN = generateBriefPattern();
}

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

void corner_detector_fast::compute(
    cv::InputArray image,
    std::vector<cv::KeyPoint>& keypoints,
    cv::OutputArray descriptors)
{
    cv::Mat img = image.getMat();

    if (img.empty())
    {
        keypoints.clear();
        descriptors.release();
        return;
    }

    if (img.channels() == 3)
        cv::cvtColor(img, img, cv::COLOR_BGR2GRAY);

    cv::Mat blurred;
    cv::GaussianBlur(img, blurred, cv::Size(5, 5), 0);
    img = blurred;

    keypoints.erase(
        std::remove_if(
            keypoints.begin(),
            keypoints.end(),
            [&](const cv::KeyPoint& kp)
            {
                int x = cvRound(kp.pt.x);
                int y = cvRound(kp.pt.y);

                return x < BRIEF_RADIUS ||
                    y < BRIEF_RADIUS ||
                    x >= img.cols - BRIEF_RADIUS ||
                    y >= img.rows - BRIEF_RADIUS;
            }
        ),
        keypoints.end()
    );

    if (keypoints.empty())
    {
        descriptors.release();
        return;
    }

    descriptors.create(
        static_cast<int>(keypoints.size()),
        BRIEF_BYTES,
        CV_8U
    );

    cv::Mat desc_mat = descriptors.getMat();
    desc_mat.setTo(0);

    for (int i = 0; i < desc_mat.rows; ++i)
    {
        int x = cvRound(keypoints[i].pt.x);
        int y = cvRound(keypoints[i].pt.y);

        uchar* descriptor = desc_mat.ptr<uchar>(i);

        for (int j = 0; j < BRIEF_BITS; ++j)
        {
            const BriefPair& pair = BRIEF_PATTERN[j];

            uchar p = img.at<uchar>(
                y + pair.p.y,
                x + pair.p.x
            );

            uchar q = img.at<uchar>(
                y + pair.q.y,
                x + pair.q.x
            );

            if (p < q)
            {
                descriptor[j / 8] |= (1 << (j % 8));
            }
        }
    }
}

void corner_detector_fast::detectAndCompute(
    cv::InputArray image,
    cv::InputArray mask,
    std::vector<cv::KeyPoint>& keypoints,
    cv::OutputArray descriptors,
    bool useProvidedKeypoints)
{
    if (!useProvidedKeypoints)
    {
        detect(image, keypoints, mask);
    }

    compute(image, keypoints, descriptors);
}
} // namespace cvlib
