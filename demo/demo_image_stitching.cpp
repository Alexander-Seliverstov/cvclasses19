/* Demo application for Computer Vision Library.
 * @file
 * @date 2018-11-25
 * @author Anonymous
 */

#include <cvlib.hpp>
#include <opencv2/opencv.hpp>

#include "utils.hpp"

int demo_image_stitching(int argc, char* argv[])
{
    cv::VideoCapture cap(0);
    if (!cap.isOpened())
        return -1;

    const auto main_wnd = "orig";
    const auto ref_wnd = "reference";
    const auto result_wnd = "stitching";

    cv::namedWindow(main_wnd);
    cv::namedWindow(ref_wnd);
    cv::namedWindow(result_wnd);

    cv::Mat frame;
    cv::Mat reference;
    cvlib::Stitcher stitcher;

    int pressed_key = 0;
    while (pressed_key != 27) // ESC
    {
        cap >> frame;

        if (frame.empty())
            break;

        cv::imshow(main_wnd, frame);

        pressed_key = cv::waitKey(30);

        if (pressed_key == ' ') // space
        {
            reference = frame.clone();
            cv::imshow(ref_wnd, reference);
        }

        if (pressed_key == 's' && !reference.empty())
        {
            cv::Mat result = stitcher.stitch(reference, frame);

            if (!result.empty())
            {
                cv::imshow(result_wnd, result);
            }
        }
    }

    cv::destroyWindow(main_wnd);
    cv::destroyWindow(ref_wnd);
    cv::destroyWindow(result_wnd);

    return 0;
}
