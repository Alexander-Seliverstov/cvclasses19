/* Demo application for Computer Vision Library.
 * @file
 * @date 2018-09-05
 * @author Anonymous
 */

#include <cvlib.hpp>
#include <opencv2/opencv.hpp>

#include "utils.hpp"

#include <algorithm>
#include <vector>


static void draw_histogram(
    const cv::Mat& descriptors,
    int norm_type,
    int max_distance,
    const std::string& window_name,
    const cv::Scalar& color)
{
    if (descriptors.rows < 2)
        return;

    const int bins = 50;
    std::vector<int> histogram(bins, 0);

    for (int i = 0; i < descriptors.rows; ++i)
    {
        for (int j = i + 1; j < descriptors.rows; ++j)
        {
            double distance = cv::norm(
                descriptors.row(i),
                descriptors.row(j),
                norm_type
            );

            int index = static_cast<int>(
                distance / max_distance * bins
            );

            index = std::min(index, bins - 1);

            ++histogram[index];
        }
    }

    int max_count = *std::max_element(
        histogram.begin(),
        histogram.end()
    );

    cv::Mat hist_image(
        360, 600, CV_8UC3,
        cv::Scalar(255, 255, 255)
    );

    const int left = 60;
    const int bottom = 300;
    const int bar_width = 10;
    const int hist_height = 240;

    for (int i = 0; i < bins; ++i)
    {
        int height = cvRound(
            static_cast<double>(histogram[i]) /
            max_count * hist_height
        );

        if (height == 0)
            continue;

        cv::rectangle(
            hist_image,
            cv::Point(left + i * bar_width, bottom - height),
            cv::Point(left + (i + 1) * bar_width - 1, bottom - 1),
            color,
            cv::FILLED
        );
    }

    cv::line(
        hist_image,
        cv::Point(left, bottom),
        cv::Point(left + bins * bar_width, bottom),
        cv::Scalar(0, 0, 0)
    );

    cv::line(
        hist_image,
        cv::Point(left, bottom),
        cv::Point(left, bottom - hist_height),
        cv::Scalar(0, 0, 0)
    );

    cv::putText(
        hist_image, "0",
        cv::Point(left, bottom + 20),
        cv::FONT_HERSHEY_SIMPLEX, 0.5,
        cv::Scalar(0, 0, 0), 1
    );

    cv::putText(
        hist_image, std::to_string(max_distance),
        cv::Point(530, bottom + 20),
        cv::FONT_HERSHEY_SIMPLEX, 0.5,
        cv::Scalar(0, 0, 0), 1
    );

    cv::putText(
        hist_image, std::to_string(max_count),
        cv::Point(5, bottom - hist_height),
        cv::FONT_HERSHEY_SIMPLEX, 0.5,
        cv::Scalar(0, 0, 0), 1
    );

    cv::putText(
        hist_image, "SSD distribution",
        cv::Point(210, 30),
        cv::FONT_HERSHEY_SIMPLEX, 0.7,
        cv::Scalar(0, 0, 0), 1
    );

    cv::imshow(window_name, hist_image);
}

int demo_feature_descriptor(int argc, char* argv[])
{
    cv::VideoCapture cap(0);
    if (!cap.isOpened())
        return -1;

    const auto main_wnd = "orig";
    const auto demo_wnd = "demo";

    cv::namedWindow(main_wnd);
    cv::namedWindow(demo_wnd);

    cv::Mat frame;
    cv::Mat demo_frame;
    auto detector_a = cvlib::corner_detector_fast::create();
    auto detector_b = cv::KAZE::create();
    std::vector<cv::KeyPoint> corners;

    utils::fps_counter fps;
    int pressed_key = 0;
    while (pressed_key != 27) // ESC
    {
        cap >> frame;
        cv::imshow(main_wnd, frame);

        detector_a->detect(frame, corners);
        cv::drawKeypoints(frame, corners, demo_frame, cv::Scalar(0, 0, 255));

        utils::put_fps_text(demo_frame, fps);
        cv::putText(
            demo_frame,
            "Corners: " + std::to_string(corners.size()),
            cv::Point(10, 25),
            cv::FONT_HERSHEY_SIMPLEX,
            0.7,
            cv::Scalar(0, 255, 0),
            1
        );
        cv::imshow(demo_wnd, demo_frame);

        pressed_key = cv::waitKey(30);

        if (pressed_key == ' ') // space
        {
            std::vector<cv::KeyPoint> corners_a = corners;
            std::vector<cv::KeyPoint> corners_b;

            cv::Mat descriptors_a;
            cv::Mat descriptors_b;

            detector_a->compute(
                frame,
                corners_a,
                descriptors_a
            );

            detector_b->detectAndCompute(
                frame,
                cv::noArray(),
                corners_b,
                descriptors_b
            );

            draw_histogram(
                descriptors_a,
                cv::NORM_HAMMING,
                256,
                "BRIEF histogram",
                cv::Scalar(0, 180, 0)
            );

            draw_histogram(
                descriptors_b,
                cv::NORM_L2SQR,
                4,
                "KAZE histogram",
                cv::Scalar(255, 0, 0)
            );

            std::cout << "Histograms complete!\n";
        }

        std::cout << "Feature points: " << corners.size() << "\r";
    }

    cv::destroyWindow(main_wnd);
    cv::destroyWindow(demo_wnd);

    return 0;
}
