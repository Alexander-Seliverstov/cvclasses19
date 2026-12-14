#include "cvlib.hpp"
#include <iostream>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace cvlib
{
Stitcher::Stitcher()
    : detector_(corner_detector_fast::create()),
      matcher_(1.2f)
{
}

cv::Mat Stitcher::stitch(const cv::Mat& img1, const cv::Mat& img2)
{
    if (img1.empty() || img2.empty())
    {
        return cv::Mat();
    }

    std::vector<cv::KeyPoint> corners1, corners2;
    cv::Mat descriptors1, descriptors2;

    detector_->detectAndCompute(
        img1, cv::noArray(), corners1, descriptors1);

    detector_->detectAndCompute(
        img2, cv::noArray(), corners2, descriptors2);

    if (descriptors1.empty() || descriptors2.empty())
    {
        return cv::Mat();
    }

    std::cout << "Image 1: " << corners1.size()
              << " keypoints" << std::endl;

    std::cout << "Image 2: " << corners2.size()
              << " keypoints" << std::endl;

    std::vector<std::vector<cv::DMatch>> pairs;

    matcher_.radiusMatch(
        descriptors2, descriptors1, pairs, 100.0f);

    std::vector<cv::Point2f> points1, points2;

    for (const auto& pair : pairs)
    {
        if (pair.empty())
            continue;

        const auto& match = pair[0];

        points1.push_back(corners1[match.trainIdx].pt);
        points2.push_back(corners2[match.queryIdx].pt);
    }

    std::cout << "Matched points: "
            << points1.size() << std::endl;

    if (points1.size() < 4)
    {
        return cv::Mat();
    }

    cv::Mat inlierMask;

    cv::Mat H = cv::findHomography(
        points2, points1, cv::RANSAC, 3.0, inlierMask);

    if (H.empty())
    {
        std::cout << "Homography estimation failed"
                << std::endl;

        return cv::Mat();
    }

    std::cout << "Inliers: "
            << cv::countNonZero(inlierMask)
            << " / " << points1.size()
            << std::endl;

    std::cout << "Homography:\n"
            << H << std::endl;

    std::vector<cv::Point2f> vertices2 = {
        cv::Point2f(0, 0),
        cv::Point2f(img2.cols, 0),
        cv::Point2f(img2.cols, img2.rows),
        cv::Point2f(0, img2.rows)
    };

    std::vector<cv::Point2f> transformedVertices;

    cv::perspectiveTransform(
        vertices2, transformedVertices, H);

    float minX = 0.0f;
    float minY = 0.0f;
    float maxX = static_cast<float>(img1.cols);
    float maxY = static_cast<float>(img1.rows);

    for (const auto& point : transformedVertices)
    {
        if (!std::isfinite(point.x) ||
            !std::isfinite(point.y))
        {
            return cv::Mat();
        }

        minX = std::min(minX, point.x);
        minY = std::min(minY, point.y);

        maxX = std::max(maxX, point.x);
        maxY = std::max(maxY, point.y);
    }

    minX = std::floor(minX);
    minY = std::floor(minY);

    maxX = std::ceil(maxX);
    maxY = std::ceil(maxY);

    if (maxX - minX > 4.0 * (img1.cols + img2.cols) ||
        maxY - minY > 4.0 * (img1.rows + img2.rows))
    {
        return cv::Mat();
    }

    int width = static_cast<int>(maxX - minX);
    int height = static_cast<int>(maxY - minY);

    // Доп матрица переноса
    cv::Mat T = (cv::Mat_<double>(3, 3) <<
        1, 0, -minX,
        0, 1, -minY,
        0, 0, 1);

    cv::Mat warped;

    cv::warpPerspective(
        img2, warped, T * H, cv::Size(width, height));

    // Маска, чтобы отличать области, где присутствуют пиксели второго изображения
    // от пустых черных областей холста
    cv::Mat mask2(
        img2.size(), CV_8UC1, cv::Scalar(255));

    cv::Mat warpedMask;

    cv::warpPerspective(
        mask2, warpedMask, T * H,
        cv::Size(width, height),
        cv::INTER_NEAREST);

    std::cout << "Panorama size: "
            << width << " x " << height
            << std::endl;
    
    int offsetX = static_cast<int>(-minX);
    int offsetY = static_cast<int>(-minY);

    cv::Rect roi(
        offsetX,
        offsetY,
        img1.cols,
        img1.rows);

    cv::Mat blended;

    cv::addWeighted(
        img1, 0.5,
        warped(roi), 0.5,
        0.0, blended);

    img1.copyTo(warped(roi));

    // копирует смешанные пиксели только туда, где существует второе изображение, благодаря маске
    blended.copyTo(warped(roi), warpedMask(roi));

    return warped;
}
} // namespace cvlib