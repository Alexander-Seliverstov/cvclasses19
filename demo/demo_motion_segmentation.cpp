/* Demo application for Computer Vision Library.
 * @file
 * @date 2018-09-05
 * @author Anonymous
 */

#include <cvlib.hpp>
#include <opencv2/opencv.hpp>

namespace
{
void on_threshold_change(int pos, void* param)
{
    auto* mseg = static_cast<cvlib::motion_segmentation*>(param);
    mseg->set_threshold(pos);
}

void on_method_change(int pos, void* param)
{
    auto* mseg =
        static_cast<cvlib::motion_segmentation*>(param);

    using Method = cvlib::motion_segmentation::Method;

    if (pos == 0)
        mseg->set_method(Method::Mean);
    else
        mseg->set_method(Method::OneGaussian);
}
} // namespace

int demo_motion_segmentation(int argc, char* argv[])
{
    cv::VideoCapture cap(0);
    if (!cap.isOpened())
        return -1;

    auto mseg = cv::makePtr<cvlib::motion_segmentation>();
    const auto main_wnd = "orig";
    const auto demo_wnd = "demo";
    const auto bg_wnd = "background";

    int threshold = 50;
    cv::namedWindow(main_wnd);
    cv::namedWindow(demo_wnd);
    cv::namedWindow(bg_wnd);
    cv::createTrackbar("th", demo_wnd, nullptr, 255,
                    on_threshold_change, mseg.get());

    cv::setTrackbarPos("th", demo_wnd, threshold);
    cv::createTrackbar("0 Mean / 1 1G", demo_wnd,
                   nullptr, 1,
                   on_method_change, mseg.get());

    cv::setTrackbarPos("0 Mean / 1 1G", demo_wnd, 0);

    cv::Mat frame;
    cv::Mat frame_mseg;
    cv::Mat frame_bg;
    while (cv::waitKey(30) != 27) // ESC
    {
        cap >> frame;
        if (frame.empty())
            break;
        cv::imshow(main_wnd, frame);

        mseg->apply(frame, frame_mseg);
        if (!frame_mseg.empty())
            cv::imshow(demo_wnd, frame_mseg);

        mseg->getBackgroundImage(frame_bg);
        if (!frame_bg.empty())
            cv::imshow(bg_wnd, frame_bg);
    }

    cv::destroyWindow(main_wnd);
    cv::destroyWindow(demo_wnd);
    cv::destroyWindow(bg_wnd);

    return 0;
}
