/* Demo application for Computer Vision Library.
 * @file
 * @date 2018-11-25
 * @author Anonymous
 */

#include <cvlib.hpp>
#include <opencv2/opencv.hpp>

#include "utils.hpp"

int demo_feature_matching(int argc, char* argv[])
{
    cv::VideoCapture cap(0);
    if (!cap.isOpened())
        return -1;

    const auto main_wnd = "orig";
    const auto demo_wnd = "demo";

    cv::namedWindow(main_wnd);
    cv::namedWindow(demo_wnd);
    auto detector = cvlib::corner_detector_fast::create();
    auto matcher = cvlib::descriptor_matcher(1.2f); //\todo add trackbar to demo_wnd to tune ratio value

    cv::createTrackbar("Ratio x100", demo_wnd, nullptr, 300);
    cv::setTrackbarMin("Ratio x100", demo_wnd, 100);
    cv::setTrackbarPos("Ratio x100", demo_wnd, 120);

    cv::createTrackbar("Max Distance", demo_wnd, nullptr, 256);
    cv::setTrackbarMin("Max Distance", demo_wnd, 1);
    cv::setTrackbarPos("Max Distance", demo_wnd, 100);

    /// \brief helper struct for tidy code
    struct img_features
    {
        cv::Mat img;
        std::vector<cv::KeyPoint> corners;
        cv::Mat descriptors;
    };

    img_features ref;
    img_features test;
    std::vector<std::vector<cv::DMatch>> pairs;

    cv::Mat main_frame;
    cv::Mat demo_frame;
    utils::fps_counter fps;
    int pressed_key = 0;
    while (pressed_key != 27) // ESC
    {
        cap >> test.img;

        detector->detect(test.img, test.corners);
        cv::drawKeypoints(test.img, test.corners, main_frame);
        cv::imshow(main_wnd, main_frame);

        pressed_key = cv::waitKey(30);
        if (pressed_key == ' ') // space
        {
            ref.img = test.img.clone();
            detector->detectAndCompute(ref.img, cv::Mat(), ref.corners, ref.descriptors);
        }

        if (ref.corners.empty())
        {
            continue;
        }

        detector->compute(test.img, test.corners, test.descriptors);
        if (test.descriptors.empty() || ref.descriptors.empty())
        {
            continue;
        }

        float ratio = cv::getTrackbarPos("Ratio x100", demo_wnd) / 100.0f;
        matcher.set_ratio(ratio);
        //\todo add trackbar to demo_wnd to tune threshold value
        float maxDistance = cv::getTrackbarPos("Max Distance", demo_wnd);
        matcher.radiusMatch(test.descriptors, ref.descriptors, pairs, maxDistance);
        cv::drawMatches(test.img, test.corners, ref.img, ref.corners, pairs, demo_frame);

        utils::put_fps_text(demo_frame, fps);
        cv::imshow(demo_wnd, demo_frame);
    }

    cv::destroyWindow(main_wnd);
    cv::destroyWindow(demo_wnd);

    return 0;
}
