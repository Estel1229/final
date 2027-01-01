// ============================================================================
//  Q1: 空域卷积 + 频域幅相分析
//  用法（在仓库根目录执行）： q1.exe
//  输入： data/q1/lena_512.png, lena_256.png, cameraman_256.png
//  输出： results/q1/
// ============================================================================
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

// ------------------------- 小工具 -------------------------
static double sample(const cv::Mat &f, int r, int c, int borderMode)
{
    if (borderMode == 0)  // 补零
    {
        if (r < 0 || r >= f.rows || c < 0 || c >= f.cols)
            return 0.0;
    }
    else  // 边缘复制
    {
        r = std::clamp(r, 0, f.rows - 1);
        c = std::clamp(c, 0, f.cols - 1);
    }
    return f.at<double>(r, c);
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
        v /= sum;  // 归一化，保证系数和 = 1
    return k;
}

static cv::Mat gaussian2D(const std::vector<double> &k1d)
{
    int K = (int)k1d.size();
    cv::Mat k(K, K, CV_64F);
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
            k.at<double>(i, j) = k1d[i] * k1d[j];
    return k;
}

// ------------------------- Q1.1 卷积 -------------------------
static cv::Mat conv2D_direct(const cv::Mat &f, const cv::Mat &kernel, int borderMode)
{
    int H = f.rows, W = f.cols;
    int kh = kernel.rows, kw = kernel.cols;
    int cy = kh / 2, cx = kw / 2;
    cv::Mat out(H, W, CV_64F, cv::Scalar(0));
    for (int y = 0; y < H; ++y)
    {
        for (int x = 0; x < W; ++x)
        {
            double sum = 0.0;
            for (int i = 0; i < kh; ++i)
            {
                int yy = y + i - cy;
                for (int j = 0; j < kw; ++j)
                {
                    int xx = x + j - cx;
                    sum += kernel.at<double>(i, j) * sample(f, yy, xx, borderMode);
                }
            }
            out.at<double>(y, x) = sum;
        }
    }
    return out;
}

static cv::Mat conv2D_separable(const cv::Mat &f, const std::vector<double> &k1d, int borderMode)
{
    int H = f.rows, W = f.cols;
    int K = (int)k1d.size();
    int c = K / 2;

    // 第一遍：沿水平方向（按行）卷积
    cv::Mat tmp(H, W, CV_64F, cv::Scalar(0));
    for (int y = 0; y < H; ++y)
    {
        for (int x = 0; x < W; ++x)
        {
            double sum = 0.0;
            for (int j = 0; j < K; ++j)
                sum += k1d[j] * sample(f, y, x + j - c, borderMode);
            tmp.at<double>(y, x) = sum;
        }
    }

    // 第二遍：沿竖直方向（按列）卷积
    cv::Mat out(H, W, CV_64F, cv::Scalar(0));
    for (int y = 0; y < H; ++y)
    {
        for (int x = 0; x < W; ++x)
        {
            double sum = 0.0;
            for (int i = 0; i < K; ++i)
                sum += k1d[i] * sample(tmp, y + i - c, x, borderMode);
            out.at<double>(y, x) = sum;
        }
    }
    return out;
}

static double maxAbsDiff(const cv::Mat &a, const cv::Mat &b)
{
    double m = 0.0;
    for (int i = 0; i < a.rows; ++i)
        for (int j = 0; j < a.cols; ++j)
            m = std::max(m, std::abs(a.at<double>(i, j) - b.at<double>(i, j)));
    return m;
}

static double rmse(const cv::Mat &a, const cv::Mat &b)
{
    double s = 0.0;
    for (int i = 0; i < a.rows; ++i)
        for (int j = 0; j < a.cols; ++j)
        {
            double d = a.at<double>(i, j) - b.at<double>(i, j);
            s += d * d;
        }
    return std::sqrt(s / (a.rows * a.cols));
}

static cv::Mat toU8Clip(const cv::Mat &f)
{
    cv::Mat out;
    f.convertTo(out, CV_8U);  // 自动截断到 0~255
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

static double nowMs()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// ------------------------- Q1.2 频域 -------------------------
static void centerModulate(cv::Mat &m)
{
    for (int y = 0; y < m.rows; ++y)
        for (int x = 0; x < m.cols; ++x)
            if ((x + y) & 1)
                m.at<double>(y, x) = -m.at<double>(y, x);
}

static void centeredDFT(const cv::Mat &gray8, cv::Mat &re, cv::Mat &im)
{
    cv::Mat f;
    gray8.convertTo(f, CV_64F);
    centerModulate(f);  // 乘 (-1)^(x+y)
    cv::Mat planes[2] = {f, cv::Mat::zeros(f.size(), CV_64F)};
    cv::Mat c;
    cv::merge(planes, 2, c);
    cv::dft(c, c);
    cv::split(c, planes);
    re = planes[0].clone();
    im = planes[1].clone();
}

static cv::Mat inverseCenteredDFT(const cv::Mat &re, const cv::Mat &im)
{
    cv::Mat planes[2] = {re.clone(), im.clone()};
    cv::Mat c;
    cv::merge(planes, 2, c);
    cv::dft(c, c, cv::DFT_INVERSE | cv::DFT_SCALE);
    cv::split(c, planes);
    cv::Mat out = planes[0].clone();
    centerModulate(out);  // 再乘一次，抵消
    return out;
}

static cv::Mat logMagnitude(const cv::Mat &re, const cv::Mat &im)
{
    cv::Mat mag, logm;
    cv::magnitude(re, im, mag);
    cv::log(mag + 1.0, logm);
    cv::Mat out;
    cv::normalize(logm, out, 0, 255, cv::NORM_MINMAX);
    out.convertTo(out, CV_8U);
    return out;
}

static cv::Mat phaseImage(const cv::Mat &re, const cv::Mat &im)
{
    cv::Mat ph;
    cv::phase(re, im, ph, true);  // 角度制，范围 [0, 360)
    cv::Mat out;
    ph.convertTo(out, CV_8U, 255.0 / 360.0);
    return out;
}

// 由幅度和相位构造复数频谱
static void makeComplex(const cv::Mat &mag, const cv::Mat &ph, cv::Mat &re, cv::Mat &im)
{
    re.create(mag.size(), CV_64F);
    im.create(mag.size(), CV_64F);
    for (int y = 0; y < mag.rows; ++y)
        for (int x = 0; x < mag.cols; ++x)
        {
            double m = mag.at<double>(y, x);
            double a = ph.at<double>(y, x);
            re.at<double>(y, x) = m * std::cos(a);
            im.at<double>(y, x) = m * std::sin(a);
        }
}

int main()
{
    fs::create_directories("results/q1");
    const std::string q1 = "data/q1/";

    // ================= Q1.1 =================
    {
        cv::Mat gray = cv::imread(q1 + "lena_512.png", cv::IMREAD_GRAYSCALE);
        if (gray.empty()) { std::cout << "cannot read lena_512.png\n"; return 1; }
        cv::Mat f;
        gray.convertTo(f, CV_64F);

        std::ofstream csv("results/q1/q1_1_metrics.csv");
        csv << "K,sigma,border,max_abs_error,rmse,direct_ms,sep_ms,speedup\n";

        const int Ks[3] = {5, 15, 31};
        const char *borderName[2] = {"zero", "replicate"};

        for (int ki = 0; ki < 3; ++ki)
        {
            int K = Ks[ki];
            double sigma = (K - 1) / 6.0;
            auto k1d = gaussian1D(K, sigma);
            cv::Mat k2d = gaussian2D(k1d);

            for (int bm = 0; bm < 2; ++bm)
            {
                // 预热一次（不参与计时），避免第一次冷启动
                cv::Mat d0 = conv2D_direct(f, k2d, bm);
                cv::Mat s0 = conv2D_separable(f, k1d, bm);

                double tDirect = 0.0, tSep = 0.0;
                const int runs = 5;
                cv::Mat direct, sep;
                for (int r = 0; r < runs; ++r)
                {
                    double t0 = nowMs();
                    direct = conv2D_direct(f, k2d, bm);
                    tDirect += nowMs() - t0;

                    t0 = nowMs();
                    sep = conv2D_separable(f, k1d, bm);
                    tSep += nowMs() - t0;
                }
                tDirect /= runs;
                tSep /= runs;

                double errMax = maxAbsDiff(direct, sep);
                double errRmse = rmse(direct, sep);
                double speedup = tSep > 0 ? tDirect / tSep : 0.0;

                csv << K << "," << sigma << "," << borderName[bm] << ","
                    << std::setprecision(10) << errMax << "," << errRmse << ","
                    << tDirect << "," << tSep << "," << speedup << "\n";

                std::cout << "K=" << K << " border=" << borderName[bm]
                          << " maxErr=" << errMax << " rmse=" << errRmse
                          << " direct=" << tDirect << "ms sep=" << tSep
                          << "ms speedup=" << speedup << "\n";

                cv::imwrite("results/q1/direct_k" + std::to_string(K) + "_" + borderName[bm] + ".png", toU8Clip(direct));
                cv::imwrite("results/q1/separable_k" + std::to_string(K) + "_" + borderName[bm] + ".png", toU8Clip(sep));

                if (K == 15)
                {
                    cv::Mat zero8 = toU8Clip(direct);
                    cv::Mat rep8 = toU8Clip(sep);
                    // 用 K=15、同一边界下的结果做边界对比（两张都是同一幅图）
                    cv::Mat dZero = conv2D_direct(f, k2d, 0);
                    cv::Mat dRep = conv2D_direct(f, k2d, 1);
                    cv::Mat panel;
                    cv::hconcat(toU8Clip(dZero), toU8Clip(dRep), panel);
                    cv::imwrite("results/q1/border_zero_vs_replicate_k15.png", panel);
                    cv::Mat diff = cv::abs(dZero - dRep);
                    cv::imwrite("results/q1/border_diff_k15.png", toU8Stretch(diff));
                }
            }
        }
        csv.close();

        // Sobel：由一维平滑核 [1,2,1] 与一维差分核 [-1,0,1] 的外积构造
        const double sm[3] = {1, 2, 1};
        const double df[3] = {-1, 0, 1};
        cv::Mat gx(3, 3, CV_64F), gy(3, 3, CV_64F);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
            {
                gx.at<double>(i, j) = sm[i] * df[j];  // 水平梯度：行平滑 × 列差分
                gy.at<double>(i, j) = df[i] * sm[j];  // 竖直梯度：行差分 × 列平滑
            }
        cv::Mat SobX = conv2D_direct(f, gx, 1);
        cv::Mat SobY = conv2D_direct(f, gy, 1);
        cv::Mat mag;
        cv::magnitude(SobX, SobY, mag);
        cv::imwrite("results/q1/sobel_gx_abs.png", toU8Stretch(cv::abs(SobX)));
        cv::imwrite("results/q1/sobel_gy_abs.png", toU8Stretch(cv::abs(SobY)));
        cv::imwrite("results/q1/sobel_magnitude.png", toU8Stretch(mag));

        // 带符号的梯度响应：0 映射到 128，正/负各占一半
        double maxS = std::max(cv::norm(SobX, cv::NORM_INF), cv::norm(SobY, cv::NORM_INF));
        if (maxS < 1e-12) maxS = 1.0;
        cv::Mat gxSigned, gySigned;
        SobX.convertTo(gxSigned, CV_8U, 127.0 / maxS, 128.0);
        SobY.convertTo(gySigned, CV_8U, 127.0 / maxS, 128.0);
        cv::imwrite("results/q1/sobel_gx_signed.png", gxSigned);
        cv::imwrite("results/q1/sobel_gy_signed.png", gySigned);
    }

    // ================= Q1.2 =================
    {
        cv::Mat lena = cv::imread(q1 + "lena_256.png", cv::IMREAD_GRAYSCALE);
        cv::Mat cam = cv::imread(q1 + "cameraman_256.png", cv::IMREAD_GRAYSCALE);
        if (lena.empty() || cam.empty()) { std::cout << "cannot read 256 images\n"; return 1; }

        cv::Mat reL, imL, reC, imC;
        centeredDFT(lena, reL, imL);
        centeredDFT(cam, reC, imC);

        cv::imwrite("results/q1/lena_logmag.png", logMagnitude(reL, imL));
        cv::imwrite("results/q1/lena_phase.png", phaseImage(reL, imL));
        cv::imwrite("results/q1/camera_logmag.png", logMagnitude(reC, imC));
        cv::imwrite("results/q1/camera_phase.png", phaseImage(reC, imC));

        cv::Mat magL, phL, magC, phC;
        cv::magnitude(reL, imL, magL);
        cv::phase(reL, imL, phL, false);
        cv::magnitude(reC, imC, magC);
        cv::phase(reC, imC, phC, false);

        // (a) full reconstruction
        cv::Mat full = inverseCenteredDFT(reL, imL);
        double fullErr = 0.0;
        for (int y = 0; y < lena.rows; ++y)
            for (int x = 0; x < lena.cols; ++x)
                fullErr = std::max(fullErr, std::abs(full.at<double>(y, x) - (double)lena.at<uchar>(y, x)));
        cv::imwrite("results/q1/recon_full_lena.png", toU8Clip(full));

        cv::Mat fullCam = inverseCenteredDFT(reC, imC);
        double fullCamErr = 0.0;
        for (int y = 0; y < cam.rows; ++y)
            for (int x = 0; x < cam.cols; ++x)
                fullCamErr = std::max(fullCamErr, std::abs(fullCam.at<double>(y, x) - (double)cam.at<uchar>(y, x)));
        cv::imwrite("results/q1/recon_full_camera.png", toU8Clip(fullCam));

        // (b) magnitude only (phase = 0)
        cv::Mat zero = cv::Mat::zeros(magL.size(), CV_64F);
        cv::Mat magOnly = inverseCenteredDFT(magL, zero);
        cv::imwrite("results/q1/recon_mag_only_lena.png", toU8Stretch(magOnly));

        // (c) phase only (magnitude = 1)
        cv::Mat ones = cv::Mat::ones(magL.size(), CV_64F);
        cv::Mat reP, imP;
        makeComplex(ones, phL, reP, imP);
        cv::Mat phaseOnly = inverseCenteredDFT(reP, imP);
        cv::imwrite("results/q1/recon_phase_only_lena.png", toU8Stretch(phaseOnly));

        // (d) swap
        cv::Mat reLC, imLC, reCL, imCL;
        makeComplex(magL, phC, reLC, imLC);
        makeComplex(magC, phL, reCL, imCL);
        cv::Mat swapLC = inverseCenteredDFT(reLC, imLC);
        cv::Mat swapCL = inverseCenteredDFT(reCL, imCL);
        cv::imwrite("results/q1/swap_lenaMag_camPhase.png", toU8Stretch(swapLC));
        cv::imwrite("results/q1/swap_camMag_lenaPhase.png", toU8Stretch(swapCL));

        std::ofstream rep("results/q1/q1_2_metrics.csv");
        rep << "image,full_recon_max_abs_error\n";
        rep << "lena," << std::setprecision(12) << fullErr << "\n";
        rep << "cameraman," << fullCamErr << "\n";
        rep.close();
        std::cout << "Q1.2 full reconstruction max abs error: lena=" << fullErr
                  << " camera=" << fullCamErr << "\n";
    }

    std::cout << "Q1 done. Results in results/q1\n";
    return 0;
}
