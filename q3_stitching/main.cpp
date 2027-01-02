// ============================================================================
//  Q3: 特征点检测、匹配、RANSAC 单应与多图像透视拼接
//  在仓库根目录运行：bin\q3.exe
//  输入： data/q3/*.jpg（按文件名排序）
//  输出： results/q3/
// ============================================================================
#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/geometry/2d.hpp>
#include <opencv2/geometry/3d.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const double PI = 3.14159265358979323846;

static cv::Mat resizeLong(const cv::Mat &src, int longEdge)
{
    int w = src.cols, h = src.rows;
    double s = (double)longEdge / std::max(w, h);
    cv::Mat out;
    cv::resize(src, out, cv::Size(), s, s, cv::INTER_AREA);
    return out;
}

static cv::Mat makeLabelTile(const cv::Mat &img, const std::string &label, int tileW = 400)
{
    double scale = (double)tileW / img.cols;
    int h = std::max(1, (int)std::round(img.rows * scale));
    cv::Mat res;
    cv::resize(img, res, cv::Size(tileW, h), 0, 0, cv::INTER_AREA);
    cv::Mat out(res.rows + 26, res.cols, CV_8UC3, cv::Scalar(255, 255, 255));
    res.copyTo(out(cv::Rect(0, 26, res.cols, res.rows)));
    cv::putText(out, label, cv::Point(4, 19), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    return out;
}

static cv::Mat gridRows(const std::vector<std::vector<cv::Mat>> &rows)
{
    std::vector<cv::Mat> rs;
    for (const auto &r : rows)
    {
        cv::Mat row;
        cv::hconcat(r, row);
        rs.push_back(row);
    }
    cv::Mat out;
    cv::vconcat(rs, out);
    return out;
}

static cv::Point2f applyH(const cv::Mat &H, const cv::Point2f &p)
{
    double x = H.at<double>(0, 0) * p.x + H.at<double>(0, 1) * p.y + H.at<double>(0, 2);
    double y = H.at<double>(1, 0) * p.x + H.at<double>(1, 1) * p.y + H.at<double>(1, 2);
    double w = H.at<double>(2, 0) * p.x + H.at<double>(2, 1) * p.y + H.at<double>(2, 2);
    if (std::abs(w) < 1e-12)
        w = 1e-12;
    return cv::Point2f((float)(x / w), (float)(y / w));
}

static void drawMatchLines(const cv::Mat &imgA, const std::vector<cv::KeyPoint> &kpA,
                           const cv::Mat &imgB, const std::vector<cv::KeyPoint> &kpB,
                           const std::vector<cv::DMatch> &matches,
                           const std::vector<uchar> *mask,
                           cv::Mat &out)
{
    cv::Mat canvas;
    cv::hconcat(imgA, imgB, canvas);
    for (size_t i = 0; i < matches.size(); ++i)
    {
        const cv::DMatch &m = matches[i];
        cv::Point2f a = kpA[m.queryIdx].pt;
        cv::Point2f b = kpB[m.trainIdx].pt;
        b.x += (float)imgA.cols;
        bool inlier = !mask || (*mask)[i] != 0;
        cv::Scalar col = inlier ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
        cv::line(canvas, a, b, col, 1, cv::LINE_AA);
        cv::circle(canvas, a, 2, col, 1);
        cv::circle(canvas, b, 2, col, 1);
    }
    out = canvas;
}

static std::vector<cv::DMatch> ratioFilter(
    const cv::Mat &descA, const cv::Mat &descB, double ratio,
    std::vector<std::vector<cv::DMatch>> *knnOut = nullptr)
{
    cv::BFMatcher matcher(cv::NORM_L2);
    std::vector<std::vector<cv::DMatch>> knn;
    matcher.knnMatch(descA, descB, knn, 2);
    if (knnOut)
        *knnOut = knn;
    std::vector<cv::DMatch> good;
    for (const auto &v : knn)
    {
        if (v.size() >= 2 && v[0].distance < ratio * v[1].distance)
            good.push_back(v[0]);
    }
    return good;
}

static double reprojError(const cv::Mat &H, const cv::Point2f &p1, const cv::Point2f &p2)
{
    cv::Point2f q = applyH(H, p1);
    double dx = q.x - p2.x, dy = q.y - p2.y;
    return std::sqrt(dx * dx + dy * dy);
}

static void drawBoxProjection(cv::Mat &img, const cv::Mat &H, int w, int h,
                              const cv::Scalar &color, const std::string &label)
{
    std::vector<cv::Point2f> c = {{0, 0}, {(float)w, 0}, {(float)w, (float)h}, {0, (float)h}};
    std::vector<cv::Point2f> t;
    for (auto &p : c)
        t.push_back(applyH(H, p));
    for (int i = 0; i < 4; ++i)
        cv::line(img, t[i], t[(i + 1) % 4], color, 2, cv::LINE_AA);
    cv::putText(img, label, t[0], cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv::LINE_AA);
}

int main()
{
    fs::create_directories("results/q3");

    std::vector<std::string> files;
    for (const auto &p : fs::directory_iterator("data/q3"))
    {
        if (!p.is_regular_file())
            continue;
        std::string ext = p.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png")
            files.push_back(p.path().string());
    }
    std::sort(files.begin(), files.end());
    if (files.size() < 3)
    {
        std::cout << "need at least 3 images in data/q3\n";
        return 1;
    }

    const int N = (int)files.size();
    std::vector<cv::Mat> imgs(N), grays(N);
    std::vector<std::vector<cv::KeyPoint>> kps(N);
    std::vector<cv::Mat> descs(N);

    std::ofstream meta("results/q3/q3_input_meta.csv");
    meta << "index,file,orig_width,orig_height,proc_width,proc_height,keypoints\n";

    cv::Ptr<cv::SIFT> sift = cv::SIFT::create();

    std::vector<cv::Mat> kpTiles;
    std::vector<cv::Mat> inputTiles;
    for (int i = 0; i < N; ++i)
    {
        cv::Mat raw = cv::imread(files[i], cv::IMREAD_COLOR);
        if (raw.empty())
        {
            std::cout << "cannot read " << files[i] << "\n";
            return 1;
        }
        int ow = raw.cols, oh = raw.rows;
        imgs[i] = resizeLong(raw, 1200);
        cv::cvtColor(imgs[i], grays[i], cv::COLOR_BGR2GRAY);
        sift->detectAndCompute(grays[i], cv::noArray(), kps[i], descs[i]);

        cv::imwrite("results/q3/q3_input_" + std::to_string(i + 1) + ".jpg", imgs[i]);
        cv::Mat kpvis;
        cv::drawKeypoints(imgs[i], kps[i], kpvis, cv::Scalar(0, 255, 0),
                          cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
        cv::imwrite("results/q3/q3_keypoints_" + std::to_string(i + 1) + ".png", kpvis);
        kpTiles.push_back(makeLabelTile(kpvis, "image " + std::to_string(i + 1), 400));
        inputTiles.push_back(makeLabelTile(imgs[i], "image " + std::to_string(i + 1), 400));

        meta << i + 1 << "," << fs::path(files[i]).filename().string() << "," << ow << ","
             << oh << "," << imgs[i].cols << "," << imgs[i].rows << "," << kps[i].size() << "\n";
        std::cout << "image " << i + 1 << ": orig " << ow << "x" << oh << ", proc "
                  << imgs[i].cols << "x" << imgs[i].rows << ", keypoints " << kps[i].size()
                  << "\n";
    }
    meta.close();

    // 输入缩略图网格和关键点网格（如果数量超过 4 裁成前 4 展示在网格中）
    int gridN = std::min(N, 4);
    cv::imwrite("results/q3/q3_inputs_grid.png",
                gridRows({{inputTiles[0], inputTiles[1]},
                          {(gridN > 2 ? inputTiles[2] : inputTiles[0]),
                           (gridN > 3 ? inputTiles[3] : inputTiles[1])}}));
    cv::imwrite("results/q3/q3_keypoints_grid.png",
                gridRows({{kpTiles[0], kpTiles[1]},
                          {(gridN > 2 ? kpTiles[2] : kpTiles[0]),
                           (gridN > 3 ? kpTiles[3] : kpTiles[1])}}));

    struct PairData
    {
        int a, b;
        std::vector<cv::DMatch> basic, r060, r075, r090;
        cv::Mat H; // a -> b
        cv::Mat inlierMask;
        int inliers = 0;
        double inlierRatio = 0.0;
        double meanErr = 0.0;
        double overlapEst = 0.0;
    };
    std::vector<PairData> pairs;

    std::ofstream matchCsv("results/q3/q3_matches.csv");
    matchCsv << "pair,basic,ratio_060,ratio_075,ratio_090\n";
    std::ofstream homoCsv("results/q3/q3_homography.csv");
    homoCsv << "pair,matches,inliers,inlier_ratio,mean_reproj_err,overlap_est,"
               "H00,H01,H02,H10,H11,H12,H20,H21,H22\n";

    cv::BFMatcher bf(cv::NORM_L2);

    for (int i = 0; i + 1 < N; ++i)
    {
        PairData pd;
        pd.a = i;
        pd.b = i + 1;

        // 2.2 A：基础粗匹配（暴力最近邻）
        bf.match(descs[i], descs[i + 1], pd.basic);
        cv::Mat basicShow;
        std::vector<char> emptyMask;
        cv::drawMatches(imgs[i], kps[i], imgs[i + 1], kps[i + 1], pd.basic, basicShow,
                        cv::Scalar::all(-1), cv::Scalar::all(-1), emptyMask,
                        cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
        // 将描述子距离最大的 15 个匹配圈成红色（只是“可能错误”的可视化提示）
        std::vector<int> idx(pd.basic.size());
        for (int k = 0; k < (int)idx.size(); ++k)
            idx[k] = k;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            return pd.basic[a].distance > pd.basic[b].distance;
        });
        int topN = std::min(15, (int)idx.size());
        for (int k = 0; k < topN; ++k)
        {
            const cv::DMatch &m = pd.basic[idx[k]];
            cv::Point2f a = kps[i][m.queryIdx].pt;
            cv::Point2f b = kps[i + 1][m.trainIdx].pt;
            b.x += imgs[i].cols;
            cv::circle(basicShow, a, 18, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
            cv::circle(basicShow, b, 18, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
        }
        cv::putText(basicShow, "red circles: top-15 descriptor-distance matches (likely outliers)",
                    cv::Point(10, 25), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 255), 2);
        std::string pname = "q3_" + std::to_string(i + 1) + "_" + std::to_string(i + 2);
        cv::imwrite("results/q3/" + pname + "_basic.png", basicShow);

        // 2.2 B：Lowe ratio test，三种阈值
        pd.r060 = ratioFilter(descs[i], descs[i + 1], 0.60);
        pd.r075 = ratioFilter(descs[i], descs[i + 1], 0.75);
        pd.r090 = ratioFilter(descs[i], descs[i + 1], 0.90);
        const double rs[3] = {0.60, 0.75, 0.90};
        const char *rnames[3] = {"060", "075", "090"};
        const std::vector<cv::DMatch> *rm[3] = {&pd.r060, &pd.r075, &pd.r090};
        for (int k = 0; k < 3; ++k)
        {
            cv::Mat show;
            cv::drawMatches(imgs[i], kps[i], imgs[i + 1], kps[i + 1], *rm[k], show,
                            cv::Scalar::all(-1), cv::Scalar::all(-1), emptyMask,
                            cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
            cv::imwrite("results/q3/" + pname + "_ratio_" + rnames[k] + ".png", show);
        }
        matchCsv << i + 1 << "-" << i + 2 << "," << pd.basic.size() << ","
                 << pd.r060.size() << "," << pd.r075.size() << "," << pd.r090.size() << "\n";
        std::cout << "pair " << i + 1 << "-" << i + 2 << ": basic=" << pd.basic.size()
                  << " ratio060=" << pd.r060.size() << " ratio075=" << pd.r075.size()
                  << " ratio090=" << pd.r090.size() << "\n";

        // 3.3：用 ratio=0.75 匹配做 RANSAC 单应估计
        std::vector<cv::Point2f> pts1, pts2;
        for (const auto &m : pd.r075)
        {
            pts1.push_back(kps[i][m.queryIdx].pt);
            pts2.push_back(kps[i + 1][m.trainIdx].pt);
        }
        if (pts1.size() >= 4)
        {
            cv::Mat mask;
            pd.H = cv::findHomography(pts1, pts2, cv::RANSAC, 3.0, mask);
            pd.inlierMask = mask;
            if (!pd.H.empty())
            {
                int inl = 0;
                double sumErr = 0.0;
                for (size_t j = 0; j < pts1.size(); ++j)
                {
                    if (mask.at<uchar>(j))
                    {
                        ++inl;
                        sumErr += reprojError(pd.H, pts1[j], pts2[j]);
                    }
                }
                pd.inliers = inl;
                pd.inlierRatio = (double)inl / (double)pts1.size();
                pd.meanErr = inl ? sumErr / inl : 0.0;
            }
        }
        // 估计相邻重叠比例：把图像 a 的整幅 mask 用 H 投到图像 b 的坐标中
        if (!pd.H.empty())
        {
            cv::Mat srcMask(imgs[i].size(), CV_8U, cv::Scalar(255));
            cv::Mat wmask;
            cv::warpPerspective(srcMask, wmask, pd.H, imgs[i + 1].size(),
                                cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));
            int ov = cv::countNonZero(wmask);
            pd.overlapEst = (double)ov / (double)(imgs[i].rows * imgs[i].cols);
        }

        if (!pd.H.empty())
        {
            cv::Mat vis;
            std::vector<uchar> maskVec;
            for (size_t j = 0; j < pts1.size(); ++j)
                maskVec.push_back(pd.inlierMask.at<uchar>(j));
            drawMatchLines(imgs[i], kps[i], imgs[i + 1], kps[i + 1], pd.r075,
                           &maskVec, vis);
            cv::putText(vis, "green=inliers red=outliers", cv::Point(10, 25),
                        cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
            cv::imwrite("results/q3/" + pname + "_ransac.png", vis);

            homoCsv << i + 1 << "-" << i + 2 << "," << pts1.size() << "," << pd.inliers
                    << "," << pd.inlierRatio << "," << pd.meanErr << "," << pd.overlapEst;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    homoCsv << "," << std::setprecision(8) << pd.H.at<double>(r, c);
            homoCsv << "\n";
            std::cout << "pair " << i + 1 << "-" << i + 2 << ": inliers=" << pd.inliers
                      << "/" << pts1.size() << " inlierRatio=" << pd.inlierRatio
                      << " meanErr=" << pd.meanErr << " overlapEst=" << pd.overlapEst << "\n";
        }
        pairs.push_back(pd);
    }
    matchCsv.close();
    homoCsv.close();

    // ---------- 3.3 抗粗差对比：LS vs RANSAC ----------
    {
        // 选择第一对，使用 ratio=0.9 的较宽松匹配（含较多可能错配）
        int bp = 0;
        if (bp >= (int)pairs.size())
            return 1;
        const PairData &pd = pairs[bp];
        std::vector<cv::Point2f> pts1, pts2;
        for (const auto &m : pd.r090)
        {
            pts1.push_back(kps[pd.a][m.queryIdx].pt);
            pts2.push_back(kps[pd.b][m.trainIdx].pt);
        }
        std::ofstream csv("results/q3/q3_outlier_compare.csv");
        csv << "pair,method,matches,inliers,inlier_ratio,mean_reproj_err_all,mean_reproj_err_inliers\n";
        if (pts1.size() >= 4)
        {
            cv::Mat Hls = cv::findHomography(pts1, pts2, 0);
            cv::Mat maskR;
            cv::Mat Hr = cv::findHomography(pts1, pts2, cv::RANSAC, 3.0, maskR);

            auto meanAll = [&](const cv::Mat &H) {
                if (H.empty())
                    return 0.0;
                double s = 0;
                for (size_t j = 0; j < pts1.size(); ++j)
                    s += reprojError(H, pts1[j], pts2[j]);
                return pts1.size() ? s / pts1.size() : 0.0;
            };
            auto meanIn = [&](const cv::Mat &H, const cv::Mat &mask) {
                if (H.empty() || mask.empty())
                    return 0.0;
                double s = 0;
                int n = 0;
                for (size_t j = 0; j < pts1.size(); ++j)
                    if (mask.at<uchar>(j))
                    {
                        s += reprojError(H, pts1[j], pts2[j]);
                        ++n;
                    }
                return n ? s / n : 0.0;
            };
            int inl = 0;
            for (size_t j = 0; j < pts1.size(); ++j)
                if (!maskR.empty() && maskR.at<uchar>(j))
                    ++inl;
            csv << pd.a + 1 << "-" << pd.b + 1 << ",LS," << pts1.size()
                << ",NA,NA," << meanAll(Hls) << ",NA\n";
            csv << pd.a + 1 << "-" << pd.b + 1 << ",RANSAC," << pts1.size() << ","
                << inl << "," << (double)inl / pts1.size() << "," << meanAll(Hr) << ","
                << meanIn(Hr, maskR) << "\n";

            // 将图像 a 的四角投影到图像 b，画 LS 与 RANSAC 两个框
            cv::Mat vis = imgs[pd.b].clone();
            if (!Hls.empty())
                drawBoxProjection(vis, Hls, imgs[pd.a].cols, imgs[pd.a].rows,
                                  cv::Scalar(255, 0, 0), "LS");
            if (!Hr.empty())
                drawBoxProjection(vis, Hr, imgs[pd.a].cols, imgs[pd.a].rows,
                                  cv::Scalar(0, 255, 0), "RANSAC");
            cv::putText(vis, "image " + std::to_string(pd.a + 1) + " corners projected to image " +
                                 std::to_string(pd.b + 1) + ": blue=LS, green=RANSAC",
                        cv::Point(10, 25), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                        cv::Scalar(255, 255, 255), 2);
            cv::imwrite("results/q3/q3_ls_vs_ransac.png", vis);
        }
        csv.close();
    }

    // ---------- 3.4 链式全局变换 + 全景拼接 ----------
    int ref = (N - 1) / 2; // 4张图取第2张（索引1）；3张取第2张，5张取第3张
    std::vector<cv::Mat> Hglobal(N);
    Hglobal[ref] = cv::Mat::eye(3, 3, CV_64F);
    for (int i = ref - 1; i >= 0; --i)
        Hglobal[i] = pairs[i].H * Hglobal[i + 1];
    for (int i = ref + 1; i < N; ++i)
    {
        cv::Mat Hforward = cv::Mat::eye(3, 3, CV_64F);
        for (int j = ref; j < i; ++j)
            Hforward = pairs[j].H * Hforward;
        cv::Mat Hinv;
        cv::invert(Hforward, Hinv);
        Hglobal[i] = Hinv;
    }

    std::ofstream gh("results/q3/q3_global_homography.csv");
    gh << "image,index,H00,H01,H02,H10,H11,H12,H20,H21,H22\n";
    for (int i = 0; i < N; ++i)
    {
        gh << i + 1 << "," << i;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                gh << "," << std::setprecision(8) << Hglobal[i].at<double>(r, c);
        gh << "\n";
    }
    gh.close();

    // 计算全局包围盒
    int w = imgs[0].cols, h = imgs[0].rows;
    double minX = 1e18, minY = 1e18, maxX = -1e18, maxY = -1e18;
    for (int i = 0; i < N; ++i)
    {
        std::vector<cv::Point2f> c = {{0, 0}, {(float)w, 0}, {(float)w, (float)h}, {0, (float)h}};
        for (auto &p : c)
        {
            cv::Point2f q = applyH(Hglobal[i], p);
            minX = std::min(minX, (double)q.x);
            maxX = std::max(maxX, (double)q.x);
            minY = std::min(minY, (double)q.y);
            maxY = std::max(maxY, (double)q.y);
        }
    }
    const double margin = 10.0;
    minX -= margin; minY -= margin; maxX += margin; maxY += margin;
    int cw = (int)std::ceil(maxX - minX);
    int ch = (int)std::ceil(maxY - minY);
    if (cw <= 0 || ch <= 0)
    {
        std::cout << "bad canvas size\n";
        return 1;
    }
    cv::Mat T = cv::Mat::eye(3, 3, CV_64F);
    T.at<double>(0, 2) = -minX;
    T.at<double>(1, 2) = -minY;

    cv::Mat panorama = cv::Mat::zeros(ch, cw, CV_8UC3);
    std::vector<cv::Mat> warpedMasks(N);
    for (int i = 0; i < N; ++i)
    {
        cv::Mat M = T * Hglobal[i];
        cv::Mat warped;
        cv::warpPerspective(imgs[i], warped, M, cv::Size(cw, ch), cv::INTER_LINEAR,
                            cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
        cv::Mat mask = cv::Mat::ones(imgs[i].size(), CV_8U) * 255;
        cv::Mat wmask;
        cv::warpPerspective(mask, wmask, M, cv::Size(cw, ch), cv::INTER_NEAREST,
                            cv::BORDER_CONSTANT, cv::Scalar(0));
        warpedMasks[i] = wmask;
        cv::imwrite("results/q3/q3_warped_" + std::to_string(i + 1) + ".png", warped);
        for (int y = 0; y < ch; ++y)
            for (int x = 0; x < cw; ++x)
                if (wmask.at<uchar>(y, x))
                    panorama.at<cv::Vec3b>(y, x) = warped.at<cv::Vec3b>(y, x);
    }
    cv::imwrite("results/q3/q3_panorama.png", panorama);

    // 接缝局部放大：取基准图与左右邻图的投影 overlap 区域中心
    int seamIdx = 0;
    for (int side = 0; side < 2; ++side)
    {
        int a = (side == 0 && ref - 1 >= 0) ? ref - 1 : (side == 1 && ref + 1 < N ? ref + 1 : -1);
        if (a < 0)
            continue;
        cv::Mat ov = warpedMasks[ref] & warpedMasks[a];
        std::vector<cv::Point> nz;
        cv::findNonZero(ov, nz);
        if (nz.empty())
            continue;
        cv::Rect br = cv::boundingRect(nz);
        int cW = 300, cH = 220;
        int cx = br.x + br.width / 2, cy = br.y + br.height / 2;
        cv::Rect crop(cx - cW / 2, cy - cH / 2, cW, cH);
        crop &= cv::Rect(0, 0, cw, ch);
        if (crop.width < 10 || crop.height < 10)
            continue;
        cv::Mat z = panorama(crop).clone();
        cv::resize(z, z, cv::Size(), 2.0, 2.0, cv::INTER_NEAREST);
        cv::imwrite("results/q3/q3_seam_zoom_" + std::to_string(++seamIdx) + ".png", z);
    }

    std::cout << "reference frame: " << ref + 1 << " (index " << ref << ")\n";
    std::cout << "canvas: " << cw << "x" << ch << "\n";
    std::cout << "Q3 done. Results in results/q3\n";
    return 0;
}
