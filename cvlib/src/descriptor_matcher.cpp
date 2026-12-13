/* Descriptor matcher algorithm implementation.
 * @file
 * @date 2018-11-25
 * @author Anonymous
 */

#include "cvlib.hpp"

namespace cvlib
{
namespace
{
    int hammingDistance(const cv::Mat& a, const cv::Mat& b)
    {
        int distance = 0;

        for (int i = 0; i < a.cols; ++i)
        {
            uchar diff = a.at<uchar>(0, i) ^ b.at<uchar>(0, i);

            for (int bit = 0; bit < 8; ++bit)
            {
                distance += (diff >> bit) & 1;
            }
        }

        return distance;
    }
}

void descriptor_matcher::knnMatchImpl(cv::InputArray queryDescriptors, std::vector<std::vector<cv::DMatch>>& matches, int k /*unhandled*/,
                                      cv::InputArrayOfArrays masks /*unhandled*/, bool compactResult /*unhandled*/)
{
    if (trainDescCollection.empty())
        return;

    auto q_desc = queryDescriptors.getMat();
    auto& t_desc = trainDescCollection[0];

    matches.clear();
    matches.resize(q_desc.rows);

    for (int i = 0; i < q_desc.rows; ++i)
    {
        float bestDistance = FLT_MAX;
        float secondDistance = FLT_MAX;
        int bestIdx = -1;

        for (int j = 0; j < t_desc.rows; ++j)
        {
            float distance = hammingDistance(
                q_desc.row(i), t_desc.row(j)
            );

            if (distance < bestDistance)
            {
                secondDistance = bestDistance;
                bestDistance = distance;
                bestIdx = j;
            }
            else if (distance < secondDistance)
            {
                secondDistance = distance;
            }
        }

        // \todo implement Ratio of SSD check.
        if (bestIdx != -1 &&
            secondDistance != FLT_MAX &&
            bestDistance * ratio_ < secondDistance)
        {
            matches[i].emplace_back(i, bestIdx, bestDistance);
        }
    }
}

void descriptor_matcher::radiusMatchImpl(
    cv::InputArray queryDescriptors,
    std::vector<std::vector<cv::DMatch>>& matches,
    float maxDistance,
    cv::InputArrayOfArrays masks /*unhandled*/,
    bool compactResult /*unhandled*/)
{
    knnMatchImpl(queryDescriptors, matches, 1, masks, compactResult);

    for (auto& match : matches)
    {
        if (!match.empty() && match[0].distance >= maxDistance)
        {
            match.clear();
        }
    }
}
} // namespace cvlib
