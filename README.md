# 数字图像处理 期末大作业

- **姓名**：李印东
- **学号**：`2551528`
- **Git 公开仓库链接**：https://github.com/Estel1229/final
- **报告**：[report/report.md](report/report.md)（已完成三题）

## 目录结构

```
final/
├── README.md
├── .gitignore
├── q1_conv_freq/      第一题：空域卷积与频域幅相分析
├── q2_edge/           第二题：边缘检测与抗噪分析
├── q3_stitching/      第三题：特征点匹配与多图像拼接
├── data/q1/           第一题测试图
├── data/q2/           第二题测试图
├── data/q3/           第三题自拍图（待拍）
├── results/q1/        第一题结果
├── results/q2/
├── results/q3/
└── report/            实验报告
```

## 运行环境

- 操作系统：Windows
- 编译器：Visual Studio 18 Community，MSVC 14.51.36231（cl.exe，x64）
- OpenCV：5.0.0（`D:\openCV`）

## 第一题运行方法

在仓库根目录双击：

1. `build_q1.bat` —— 编译 `q1_conv_freq/main.cpp`，生成 `bin/q1.exe`
2. `run_q1.bat` —— 运行，结果写到 `results/q1/`

命令行方式：

```
build_q1.bat
run_q1.bat
```

> 说明：`q1_conv_freq/plot_q1_metrics.py` 只用于把 `results/q1/q1_1_metrics.csv` 画成耗时对比图（`results/q1/q1_1_timing_chart.png`），不参与卷积与 DFT 的核心计算；核心算法全部在 `q1_conv_freq/main.cpp` 中。

## 第一题结果速览

### 1.1 空域卷积（lena_512.png）

| K | σ | 边界 | 最大绝对误差 | RMSE | 直接卷积(ms) | 可分离(ms) | 加速比 |
|---|---|---|---|---|---|---|---|
| 5 | 0.667 | 补零 | 1.42e-13 | 2.89e-14 | 25.83 | 7.07 | 3.65 |
| 5 | 0.667 | 复制 | 1.42e-13 | 2.90e-14 | 18.89 | 8.30 | 2.28 |
| 15 | 2.333 | 补零 | 3.98e-13 | 7.03e-14 | 183.36 | 18.59 | 9.86 |
| 15 | 2.333 | 复制 | 3.98e-13 | 7.12e-14 | 224.85 | 26.27 | 8.56 |
| 31 | 5.000 | 补零 | 8.24e-13 | 1.36e-13 | 667.71 | 37.34 | 17.88 |
| 31 | 5.000 | 复制 | 8.24e-13 | 1.39e-13 | 862.16 | 54.24 | 15.90 |

（每项为 5 次运行的平均值；耗时随机器负载会波动。图表见 `results/q1/q1_1_timing_chart.png`。）

### 1.2 频域幅相分析（lena_256 / cameraman_256）

- 完整重建最大绝对误差：lena = 1.14e-13，cameraman = 1.14e-13
- 结果图：`results/q1/`
  - `lena_logmag.png`、`lena_phase.png`、`camera_logmag.png`、`camera_phase.png`
  - `recon_full_lena.png`、`recon_full_camera.png`
  - `recon_mag_only_lena.png`、`recon_phase_only_lena.png`
  - `swap_lenaMag_camPhase.png`、`swap_camMag_lenaPhase.png`
  - `sobel_gx_abs.png`、`sobel_gy_abs.png`、`sobel_magnitude.png`
  - `border_zero_vs_replicate_k15.png`、`border_diff_k15.png`

## 第二题运行方法

在仓库根目录双击：

1. `build_q2.bat` —— 编译 `q2_edge/main.cpp`，生成 `bin/q2.exe`
2. `run_q2.bat` —— 运行，结果写到 `results/q2/`

## 第二题结果速览

- 自实现 Canny（σ=1.5，双阈值 60/100）与 OpenCV 官方 Canny 对比：
  - `building.png`：自实现边缘占比 0.0573，官方 0.0575，IoU 0.9368，精确率 0.9693，召回率 0.9655
  - `pan_town.png`：自实现边缘占比 0.0114，官方 0.0115，IoU 0.8976，精确率 0.9500，召回率 0.9421
- 结果文件在 `results/q2/`：
  - `q2_1_blur.png`、`q2_1_grad_mag.png`、`q2_1_grad_dir_color.png`、`q2_1_nms.png`、`q2_1_classes.png`、`q2_1_final_edges.png`
  - `q2_2_metrics.csv`、`q2_2_<图像>_sobel.png`、`q2_2_<图像>_log.png`、`q2_2_<图像>_mycanny.png`、`q2_2_<图像>_opencv.png`、`q2_2_<图像>_zoom.png`
  - `q2_3_sigma_grid.png`、`q2_3_sigma_metrics.csv`
  - `q2_3_threshold_grid.png`、`q2_3_threshold_metrics.csv`

## 第三题运行方法

在仓库根目录双击：

1. `build_q3.bat` —— 编译 `q3_stitching/main.cpp`，生成 `bin/q3.exe`
2. `run_q3.bat` —— 运行，结果写到 `results/q3/`

## 第三题结果速览

- 数据：图书馆公告栏海报 4 张（`data/q3/q3-1.jpg`～`q3-4.jpg`），原图 5712×4284，程序按长边 1200 缩放到 1200×900
- SIFT 关键点数：4963、6030、4988、2536
- 相邻图像 RANSAC 单应估计（r=0.75）：
  - 1-2：1990 对匹配，1695 个内点，内点率 0.8518，平均重投影误差 0.884 px
  - 2-3：1969 对匹配，1802 个内点，内点率 0.9152，平均重投影误差 0.882 px
  - 3-4：1264 对匹配，1110 个内点，内点率 0.8782，平均重投影误差 1.115 px
- 以第 2 张为基准，全局画布 4671×2319，输出 `results/q3/q3_panorama.png`
- 结果文件在 `results/q3/`：
  - `q3_inputs_grid.png`、`q3_keypoints_grid.png`
  - `q3_1_2_basic.png`、`q3_1_2_ratio_060.png`、`q3_1_2_ratio_075.png`、`q3_1_2_ratio_090.png`
  - `q3_1_2_ransac.png`、`q3_2_3_ransac.png`、`q3_3_4_ransac.png`、`q3_ls_vs_ransac.png`
  - `q3_panorama.png`、`q3_seam_zoom_1.png`、`q3_seam_zoom_2.png`
  - `q3_input_meta.csv`、`q3_matches.csv`、`q3_homography.csv`、`q3_outlier_compare.csv`、`q3_global_homography.csv`

## 参考资料与工具使用说明

- 张绍明：《数字图像处理》课程课件及课程公开仓库 `zhangshaoming-tongji/DIP`。
- Rafael C. Gonzalez, Richard E. Woods. *Digital Image Processing*, 4th edition.
- John Canny. A Computational Approach to Edge Detection, 1986.
- David G. Lowe. Distinctive Image Features from Scale-Invariant Keypoints, 2004.
- Martin A. Fischler, Robert C. Bolles. Random Sample Consensus, 1981.
- OpenCV 官方文档：`cv::SIFT`、`cv::BFMatcher`、`cv::findHomography`、`cv::warpPerspective` 等。
- 代码调试、报错解释和报告文字整理使用了人工智能助手辅助；实验数据由本机运行生成。
