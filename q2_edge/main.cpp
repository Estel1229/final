// ============================================================================
//  Q2: 自实现 Canny + 多算子对比 + 含噪参数敏感性实验
//  在仓库根目录运行：bin\q2.exe
//  输入： data/q2/building.png, pan_town.png, building_noise_s15.png, building_noise_s30.png
//  输出： results/q2/
// ============================================================================
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const double PI = 3.14159265358979323846;

static double sampleRep(const cv::Mat &f, int r, int c)
{
    r = std::clamp(r, 0, f.rows - 1);
    c = std::clamp(c, 0, f.cols - 1);
    return f.at<double>(r, c);
}

static cv::Mat make3(const double v[9])
{
    cv::Mat k(3, 3, CV_64F);
    for (int i = 0; i < 9; ++i)
        k.at<double>(i / 3, i % 3) = v[i];
    return k;
}

static std::vector<double> gaussian1D(int K, double sigma)
{
    std::vector<double> k(K);
    double c = (K - 1) / 2.0;
    double sum = 0.0;
    for (int i = 0; i < K; ++i)
    {
        double d = i - c;
        k[i] = std::exp(-(d * d) / (2.0 * sigma * sigma));
        sum += k[i];
    }
    for (double &v : k)
        v /= sum;
    return k;
}

static cv::Mat sepGaussian(const cv::Mat &f, double sigma)
{
    int K = 2 * (int)std::ceil(3.0 * sigma) + 1;
    if (K < 3)
        K = 3;
    auto k = gaussian1D(K, sigma);
    int H = f.rows, W = f.cols, c = K / 2;

    cv::Mat tmp(H, W, CV_64F, cv::Scalar(0));
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            double s = 0;
            for (int j = 0; j < K; ++j)
                s += k[j] * sampleRep(f, y, x + j - c);
            tmp.at<double>(y, x) = s;
        }

    cv::Mat out(H, W, CV_64F, cv::Scalar(0));
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            double s = 0;
            for (int i = 0; i < K; ++i)
                s += k[i] * sampleRep(tmp, y + i - c, x);
            out.at<double>(y, x) = s;
        }
    return out;
}

static cv::Mat conv2D(const cv::Mat &f, const cv::Mat &k)
{
    int H = f.rows, W = f.cols, kh = k.rows, kw = k.cols;
    int cy = kh / 2, cx = kw / 2;
    cv::Mat out(H, W, CV_64F, cv::Scalar(0));
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            double s = 0;
            for (int i = 0; i < kh; ++i)
                for (int j = 0; j < kw; ++j)
                    s += k.at<double>(i, j) * sampleRep(f, y + i - cy, x + j - cx);
            out.at<double>(y, x) = s;
        }
    return out;
}

static cv::Mat toU8Clip(const cv::Mat &f)
{
    cv::Mat out;
    f.convertTo(out, CV_8U);
    return out;
}

static cv::Mat toU8Stretch(const cv::Mat &f)
{
    double lo, hi;
    cv::minMaxLoc(f, &lo, &hi);
    if (hi - lo < 1e-12)
        return cv::Mat::zeros(f.size(), CV_8U);
    cv::Mat out;
    f.convertTo(out, CV_8U, 255.0 / (hi - lo), -lo * 255.0 / (hi - lo));
    return out;
}

static double edgeRatio(const cv::Mat &edge)
{
    int n = 0;
    for (int y = 0; y < edge.rows; ++y)
        for (int x = 0; x < edge.cols; ++x)
            if (edge.at<uchar>(y, x) > 0)
                ++n;
    return (double)n / (edge.rows * edge.cols);
}

static void iouPrecisionRecall(const cv::Mat &a, const cv::Mat &b,
                               double &iou, double &precision, double &recall)
{
    long tp = 0, fp = 0, fn = 0;
    for (int y = 0; y < a.rows; ++y)
        for (int x = 0; x < a.cols; ++x)
        {
            bool A = a.at<uchar>(y, x) > 0;
            bool B = b.at<uchar>(y, x) > 0;
            if (A && B) ++tp;
            else if (A && !B) ++fp;
            else if (!A && B) ++fn;
        }
    iou = (tp + fp + fn) ? (double)tp / (tp + fp + fn) : 1.0;
    precision = (tp + fp) ? (double)tp / (tp + fp) : 1.0;
    recall = (tp + fn) ? (double)tp / (tp + fn) : 1.0;
}

struct CannyOut
{
    cv::Mat blur;     // 平滑后的浮点图
    cv::Mat gx, gy;   // 索贝尔梯度
    cv::Mat mag;      // 梯度幅值
    cv::Mat angle;    // 梯度方向（弧度）
    cv::Mat nms;      // 非极大值抑制后的幅值
    cv::Mat classes;  // 三分类彩色图
    cv::Mat edge;     // 最终二值边缘
};

static void sobelGrad(const cv::Mat &blur, cv::Mat &gx, cv::Mat &gy,
                      cv::Mat &mag, cv::Mat &angle)
{
    const double kx[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
    const double ky[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
    gx = conv2D(blur, make3(kx));
    gy = conv2D(blur, make3(ky));
    mag = cv::Mat::zeros(blur.size(), CV_64F);
    angle = cv::Mat::zeros(blur.size(), CV_64F);
    for (int y = 0; y < blur.rows; ++y)
        for (int x = 0; x < blur.cols; ++x)
        {
            double a = gx.at<double>(y, x);
            double b = gy.at<double>(y, x);
            mag.at<double>(y, x) = std::sqrt(a * a + b * b);
            angle.at<double>(y, x) = std::atan2(b, a);
        }
}

static cv::Mat nms(const cv::Mat &mag, const cv::Mat &angle)
{
    int H = mag.rows, W = mag.cols;
    cv::Mat out = cv::Mat::zeros(H, W, CV_64F);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            double m = mag.at<double>(y, x);
            if (m <= 0)
                continue;
            double ang = angle.at<double>(y, x) * 180.0 / PI;
            if (ang < 0)
                ang += 180.0;
            if (ang >= 180.0)
                ang -= 180.0;

            int y1 = y, x1 = x, y2 = y, x2 = x;
            if (ang < 22.5 || ang >= 157.5)
            { // 0 度：左右比较
                x1 = x - 1; x2 = x + 1;
            }
            else if (ang < 67.5)
            { // 45 度：左下-右上
                y1 = y - 1; x1 = x - 1; y2 = y + 1; x2 = x + 1;
            }
            else if (ang < 112.5)
            { // 90 度：上下比较
                y1 = y - 1; y2 = y + 1;
            }
            else
            { // 135 度：左上-右下
                y1 = y - 1; x1 = x + 1; y2 = y + 1; x2 = x - 1;
            }
            double m1 = sampleRep(mag, y1, x1);
            double m2 = sampleRep(mag, y2, x2);
            if (m >= m1 && m >= m2)
                out.at<double>(y, x) = m;
        }
    return out;
}

static cv::Mat hysteresis(const cv::Mat &magNMS, double low, double high,
                          cv::Mat &classes)
{
    int H = magNMS.rows, W = magNMS.cols;
    cv::Mat state(H, W, CV_8U, cv::Scalar(0)); // 0 非边缘, 1 弱, 2 强
    classes = cv::Mat::zeros(H, W, CV_8UC3);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            double m = magNMS.at<double>(y, x);
            if (m >= high)
            {
                state.at<uchar>(y, x) = 2;
                classes.at<cv::Vec3b>(y, x) = cv::Vec3b(255, 255, 255);
            }
            else if (m >= low)
            {
                state.at<uchar>(y, x) = 1;
                classes.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, 255);
            }
        }

    cv::Mat edge = cv::Mat::zeros(H, W, CV_8U);
    std::queue<cv::Point> q;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if (state.at<uchar>(y, x) == 2)
            {
                edge.at<uchar>(y, x) = 255;
                q.push(cv::Point(x, y));
            }

    const int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const int dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    while (!q.empty())
    {
        cv::Point p = q.front();
        q.pop();
        for (int k = 0; k < 8; ++k)
        {
            int nx = p.x + dx[k], ny = p.y + dy[k];
            if (nx < 0 || nx >= W || ny < 0 || ny >= H)
                continue;
            if (state.at<uchar>(ny, nx) == 1 && edge.at<uchar>(ny, nx) == 0)
            {
                edge.at<uchar>(ny, nx) = 255;
                state.at<uchar>(ny, nx) = 2;
                q.push(cv::Point(nx, ny));
            }
        }
    }
    return edge;
}

static CannyOut runCanny(const cv::Mat &gray, double sigma, double low, double high)
{
    CannyOut o;
    cv::Mat f;
    gray.convertTo(f, CV_64F);
    o.blur = sepGaussian(f, sigma);
    sobelGrad(o.blur, o.gx, o.gy, o.mag, o.angle);
    o.nms = nms(o.mag, o.angle);
    o.edge = hysteresis(o.nms, low, high, o.classes);
    return o;
}

static cv::Mat sobelSingleThreshold(const cv::Mat &gray, double sigma, double th)
{
    cv::Mat f;
    gray.convertTo(f, CV_64F);
    cv::Mat blur = sepGaussian(f, sigma);
    cv::Mat gx, gy, mag, angle;
    sobelGrad(blur, gx, gy, mag, angle);
    cv::Mat edge = cv::Mat::zeros(gray.size(), CV_8U);
    for (int y = 0; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
            if (mag.at<double>(y, x) >= th)
                edge.at<uchar>(y, x) = 255;
    return edge;
}

static cv::Mat logZeroCrossing(const cv::Mat &gray, double sigma, double zeroTh,
                               double gradTh)
{
    cv::Mat f;
    gray.convertTo(f, CV_64F);
    cv::Mat blur = sepGaussian(f, sigma);
    const double lapv[9] = {0, 1, 0, 1, -4, 1, 0, 1, 0};
    cv::Mat L = conv2D(blur, make3(lapv));
    cv::Mat gx, gy, mag, angle;
    sobelGrad(blur, gx, gy, mag, angle);

    int H = gray.rows, W = gray.cols;
    cv::Mat edge = cv::Mat::zeros(H, W, CV_8U);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            if (mag.at<double>(y, x) < gradTh)
                continue;
            double c = L.at<double>(y, x);
            bool zc = false;
            if (x + 1 < W)
            {
                double r = L.at<double>(y, x + 1);
                if ((c > 0 && r < 0) || (c < 0 && r > 0))
                    if (std::abs(c - r) > zeroTh)
                        zc = true;
            }
            if (y + 1 < H && !zc)
            {
                double d = L.at<double>(y + 1, x);
                if ((c > 0 && d < 0) || (c < 0 && d > 0))
                    if (std::abs(c - d) > zeroTh)
                        zc = true;
            }
            if (zc)
                edge.at<uchar>(y, x) = 255;
        }
    return edge;
}

static cv::Mat toColor(const cv::Mat &img)
{
    if (img.channels() == 3)
        return img.clone();
    cv::Mat c;
    cv::cvtColor(img, c, cv::COLOR_GRAY2BGR);
    return c;
}

static cv::Mat labelTile(const cv::Mat &img, const std::string &label, int tileW = 300)
{
    cv::Mat bgr = toColor(img);
    double scale = (double)tileW / bgr.cols;
    int h = std::max(1, (int)std::round(bgr.rows * scale));
    cv::Mat res;
    cv::resize(bgr, res, cv::Size(tileW, h), 0, 0, cv::INTER_AREA);
    cv::Mat out(res.rows + 24, res.cols, CV_8UC3, cv::Scalar(255, 255, 255));
    res.copyTo(out(cv::Rect(0, 24, res.cols, res.rows)));
    cv::putText(out, label, cv::Point(4, 17), cv::FONT_HERSHEY_SIMPLEX, 0.45,
                cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    return out;
}

static cv::Mat gridRows(const std::vector<std::vector<cv::Mat>> &rows)
{
    std::vector<cv::Mat> rowImgs;
    for (const auto &r : rows)
    {
        cv::Mat row;
        cv::hconcat(r, row);
        rowImgs.push_back(row);
    }
    cv::Mat out;
    cv::vconcat(rowImgs, out);
    return out;
}

static cv::Mat zoomCompare(const cv::Mat &a, const cv::Mat &b,
                           const cv::Mat &c, const cv::Mat &d, cv::Rect roi)
{
    cv::Mat tiles[4];
    const cv::Mat *srcs[4] = {&a, &b, &c, &d};
    const char *names[4] = {"Sobel", "LoG", "MyCanny", "OpenCV Canny"};
    for (int i = 0; i < 4; ++i)
    {
        cv::Mat crop = (*srcs[i])(roi).clone();
        cv::resize(crop, crop, cv::Size(crop.cols * 3, crop.rows * 3), 0, 0,
                   cv::INTER_NEAREST);
        tiles[i] = labelTile(crop, names[i], 300);
    }
    return gridRows({{tiles[0], tiles[1]}, {tiles[2], tiles[3]}});
}

int main()
{
    fs::create_directories("results/q2");
    const std::string q2 = "data/q2/";

    // ---------------- Q2.1 building.png ----------------
    {
        cv::Mat gray = cv::imread(q2 + "building.png", cv::IMREAD_GRAYSCALE);
        if (gray.empty())
        {
            std::cout << "cannot read building.png\n";
            return 1;
        }
        double sigma = 1.5, low = 60.0, high = 100.0;
        CannyOut r = runCanny(gray, sigma, low, high);

        cv::imwrite("results/q2/q2_1_blur.png", toU8Clip(r.blur));
        cv::imwrite("results/q2/q2_1_grad_mag.png", toU8Stretch(r.mag));
        // 梯度方向伪彩色
        {
            cv::Mat a8;
            r.angle.convertTo(a8, CV_8U, 255.0 / (2.0 * PI), 127.5);
            cv::Mat color;
            cv::applyColorMap(a8, color, cv::COLORMAP_JET);
            cv::imwrite("results/q2/q2_1_grad_dir_color.png", color);
        }
        cv::imwrite("results/q2/q2_1_nms.png", toU8Stretch(r.nms));
        cv::imwrite("results/q2/q2_1_classes.png", r.classes);
        cv::imwrite("results/q2/q2_1_final_edges.png", r.edge);

        std::cout << "Q2.1 sigma=" << sigma << " thresholds=" << low << "," << high
                  << " edgeRatio=" << edgeRatio(r.edge) << "\n";
    }

    // ---------------- Q2.2 operator comparison ----------------
    {
        std::ofstream csv("results/q2/q2_2_metrics.csv");
        csv << "image,method,edge_ratio,iou_vs_opencv,precision,recall\n";

        const char *names[2] = {"building", "pan_town"};
        for (int ii = 0; ii < 2; ++ii)
        {
            cv::Mat gray = cv::imread(q2 + names[ii] + ".png", cv::IMREAD_GRAYSCALE);
            if (gray.empty())
            {
                std::cout << "cannot read " << names[ii] << "\n";
                return 1;
            }
            double sigma = 1.5, low = 60.0, high = 100.0;
            CannyOut mc = runCanny(gray, sigma, low, high);

            cv::Mat sobel = sobelSingleThreshold(gray, sigma, high); // 单阈值取 high
            cv::Mat logE = logZeroCrossing(gray, sigma, 2.0, 3.0);

            // OpenCV 官方 Canny：先按同一 sigma/核做高斯，再做 Canny
            int K = 2 * (int)std::ceil(3.0 * sigma) + 1;
            cv::Mat blurRef, ref;
            cv::GaussianBlur(gray, blurRef, cv::Size(K, K), sigma, sigma,
                             cv::BORDER_REPLICATE);
            cv::Canny(blurRef, ref, low, high, 3, true);

            cv::imwrite("results/q2/q2_2_" + std::string(names[ii]) + "_sobel.png", sobel);
            cv::imwrite("results/q2/q2_2_" + std::string(names[ii]) + "_log.png", logE);
            cv::imwrite("results/q2/q2_2_" + std::string(names[ii]) + "_mycanny.png", mc.edge);
            cv::imwrite("results/q2/q2_2_" + std::string(names[ii]) + "_opencv.png", ref);
            cv::imwrite("results/q2/q2_2_" + std::string(names[ii]) + "_mycanny_steps.png",
                        [&] {
                            cv::Mat row1, row2, all;
                            cv::hconcat(std::vector<cv::Mat>{toColor(toU8Clip(mc.blur)),
                                                             toColor(toU8Stretch(mc.mag)),
                                                             mc.classes},
                                        row1);
                            cv::hconcat(std::vector<cv::Mat>{toColor(toU8Stretch(mc.nms)),
                                                             toColor(mc.edge),
                                                             toColor(ref)},
                                        row2);
                            cv::vconcat(row1, row2, all);
                            return all;
                        }());

            // 局部放大（固定 ROI；如果超出尺寸则调整）
            cv::Rect roi(200, 120, 200, 150);
            if (roi.x + roi.width > gray.cols || roi.y + roi.height > gray.rows)
                roi = cv::Rect(0, 0, std::min(200, gray.cols), std::min(150, gray.rows));
            cv::Mat zoom = zoomCompare(sobel, logE, mc.edge, ref, roi);
            cv::imwrite("results/q2/q2_2_" + std::string(names[ii]) + "_zoom.png", zoom);

            double iou, pre, rec;
            iouPrecisionRecall(mc.edge, ref, iou, pre, rec);
            double iouS, preS, recS;
            iouPrecisionRecall(sobel, ref, iouS, preS, recS);
            double iouL, preL, recL;
            iouPrecisionRecall(logE, ref, iouL, preL, recL);
            csv << names[ii] << ",sobel," << edgeRatio(sobel) << "," << iouS << ","
                << preS << "," << recS << "\n";
            csv << names[ii] << ",log," << edgeRatio(logE) << "," << iouL << ","
                << preL << "," << recL << "\n";
            csv << names[ii] << ",mycanny," << edgeRatio(mc.edge) << ","
                << iou << "," << pre << "," << rec << "\n";
            csv << names[ii] << ",opencv," << edgeRatio(ref) << ",1,1,1\n";

            std::cout << "Q2.2 " << names[ii] << ": myCanny edge=" << edgeRatio(mc.edge)
                      << " opencv edge=" << edgeRatio(ref) << " IoU=" << iou
                      << " precision=" << pre << " recall=" << rec << "\n";
        }
        csv.close();
    }

    // ---------------- Q2.3 noise experiments ----------------
    {
        std::ofstream csvs("results/q2/q2_3_sigma_metrics.csv");
        csvs << "image,sigma,edge_ratio\n";

        const double sigmas[3] = {0.8, 1.5, 3.0};
        const char *noises[2] = {"building_noise_s15", "building_noise_s30"};
        std::vector<std::vector<cv::Mat>> gridSigmaRows;
        for (int ni = 0; ni < 2; ++ni)
        {
            std::vector<cv::Mat> row;
            cv::Mat gray = cv::imread(q2 + std::string(noises[ni]) + ".png",
                                      cv::IMREAD_GRAYSCALE);
            if (gray.empty())
            {
                std::cout << "cannot read " << noises[ni] << "\n";
                return 1;
            }
            for (int si = 0; si < 3; ++si)
            {
                double sigma = sigmas[si];
                CannyOut r = runCanny(gray, sigma, 60.0, 120.0);
                std::string tag = std::string(noises[ni]) + "_sigma" +
                                  std::to_string(sigma).substr(0, 3);
                cv::imwrite("results/q2/q2_3_" + tag + ".png", r.edge);
                csvs << noises[ni] << "," << sigma << "," << edgeRatio(r.edge) << "\n";
                std::string lab = std::string(noises[ni]).substr(std::string(noises[ni]).find("s15") != std::string::npos ? 0 : 0);
                row.push_back(labelTile(r.edge, std::string("sigma=") + std::to_string(sigma),
                                        300));
            }
            gridSigmaRows.push_back(row);
        }
        csvs.close();
        cv::imwrite("results/q2/q2_3_sigma_grid.png", gridRows(gridSigmaRows));

        // 固定 sigma=1.5，比较 3 组阈值
        std::ofstream csvt("results/q2/q2_3_threshold_metrics.csv");
        csvt << "image,low,high,edge_ratio,iou_vs_clean\n";
        const double lowv[3] = {40.0, 60.0, 80.0};
        const double highv[3] = {80.0, 120.0, 160.0};
        std::vector<std::vector<cv::Mat>> gridT;
        for (int ni = 0; ni < 2; ++ni)
        {
            cv::Mat gray = cv::imread(q2 + std::string(noises[ni]) + ".png",
                                      cv::IMREAD_GRAYSCALE);
            std::vector<cv::Mat> row;
            for (int ti = 0; ti < 3; ++ti)
            {
                CannyOut r = runCanny(gray, 1.5, lowv[ti], highv[ti]);
                cv::Mat cleanGray = cv::imread(q2 + "building.png", cv::IMREAD_GRAYSCALE);
                CannyOut c = runCanny(cleanGray, 1.5, lowv[ti], highv[ti]);
                double iou, pre, rec;
                iouPrecisionRecall(r.edge, c.edge, iou, pre, rec);
                std::string tag = std::string(noises[ni]) + "_T" +
                                  std::to_string((int)lowv[ti]) + "_" +
                                  std::to_string((int)highv[ti]);
                cv::imwrite("results/q2/q2_3_" + tag + ".png", r.edge);
                csvt << noises[ni] << "," << lowv[ti] << "," << highv[ti] << ","
                     << edgeRatio(r.edge) << "," << iou << "\n";
                row.push_back(labelTile(r.edge,
                                        "T=" + std::to_string((int)lowv[ti]) + "/" +
                                            std::to_string((int)highv[ti]),
                                        300));
            }
            gridT.push_back(row);
        }
        csvt.close();
        cv::imwrite("results/q2/q2_3_threshold_grid.png", gridRows(gridT));

        std::cout << "Q2.3 done\n";
    }

    std::cout << "Q2 done. Results in results/q2\n";
    return 0;
}
