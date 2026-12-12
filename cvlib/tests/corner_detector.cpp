/* FAST corner detector algorithm testing.
 * @file
 * @date 2018-09-05
 * @author Anonymous
 */

#include <catch2/catch.hpp>

#include "cvlib.hpp"

using namespace cvlib;

TEST_CASE("simple check", "[corner_detector_fast]")
{
    auto fast = corner_detector_fast::create();
    cv::Mat image;
    SECTION("empty image")
    {
        std::vector<cv::KeyPoint> out;
        fast->detect(image, out);
        REQUIRE(out.empty());
    }

    SECTION("uniform image")
    {
        cv::Mat image(10, 10, CV_8UC1, cv::Scalar(100));

        std::vector<cv::KeyPoint> out;
        fast->detect(image, out);

        REQUIRE(out.empty());
    }

    SECTION("small image")
    {
        cv::Mat image(5, 5, CV_8UC1, cv::Scalar(100));

        std::vector<cv::KeyPoint> out;
        fast->detect(image, out);

        REQUIRE(out.empty());
    }

    SECTION("dark point on bright background")
    {
        cv::Mat image(7, 7, CV_8UC1, cv::Scalar(255));
        image.at<uchar>(3, 3) = 0;

        std::vector<cv::KeyPoint> out;
        fast->detect(image, out);

        REQUIRE(out.size() == 1);
        REQUIRE(out[0].pt.x == 3);
        REQUIRE(out[0].pt.y == 3);
    }

    SECTION("bright point on dark background")
    {
        cv::Mat image(7, 7, CV_8UC1, cv::Scalar(0));
        image.at<uchar>(3, 3) = 255;

        std::vector<cv::KeyPoint> out;
        fast->detect(image, out);

        REQUIRE(out.size() == 1);
        REQUIRE(out[0].pt.x == 3);
        REQUIRE(out[0].pt.y == 3);
    }

    SECTION("threshold boundary")
    {
        cv::Mat image(7, 7, CV_8UC1, cv::Scalar(120));
        image.at<uchar>(3, 3) = 100;

        std::vector<cv::KeyPoint> out;
        fast->detect(image, out);

        REQUIRE(out.empty());

        image.at<uchar>(3, 3) = 99;
        fast->detect(image, out);

        REQUIRE(out.size() == 1);
    }
}
