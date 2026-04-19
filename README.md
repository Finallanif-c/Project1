# Dynamic Anti-Glare System

这是一个面向“透明屏防远光”装置的 Python 工程。系统使用双向两组双目相机，共 4 路摄像头：

- `face_left` / `face_right`：观察驾驶员眼部位置
- `light_left` / `light_right`：观察来向强光位置
- 透明屏通过电脑的 HDMI 扩展屏直接显示遮挡斑点

程序覆盖了从设备绑定、标定、统一坐标系、屏幕映射，到实时运行和离线回放的完整链路。

## 1. 系统目标与总体逻辑

实时运行时，程序执行的是下面这条链路：

1. 4 路摄像头同步采集图像
2. `face_*` 双目估计驾驶员眼部 3D 位置
3. `light_*` 双目检测一个或多个强光点，并重建其 3D 位置
4. 将 face 侧和 light 侧的 3D 点统一到同一个世界坐标系
5. 用“眼睛 -> 光源”的连线与透明屏平面求交
6. 如果交点落在屏幕范围内，就在 HDMI 屏幕上显示对应的遮挡斑点

当前代码已经补充了两个很关键的几何约束：

- 交点必须在屏幕范围内
- 交点必须位于“眼睛和光源之间”，不能落在光源延长线后方

## 2. 目录说明

- `main.py`：项目主入口
- `demo_from_recording.py`：离线回放入口
- `src/anti_glare/`：核心代码
- `configs/`：示例配置
- `data/simple/`：简化工作流输出目录
- `data/recordings/`：示例录制视频

主要模块如下：

- `capture/`：摄像头打开、绑定、录制、视频源读取
- `calibration/`：单目/双目标定
- `detection/`：亮点检测、眼部检测、三角化
- `unification/`：双侧坐标统一
- `mapping/`：3D 点到透明屏像素坐标的映射
- `display/`：透明遮挡层显示
- `pipelines/`：快速工作流、实时运行、离线回放

## 3. 依赖安装

推荐 Python 3.10 及以上。

```powershell
pip install -r requirements.txt
```

如果直接运行 `main.py`，入口会在缺失依赖时给出提示。

## 4. 坐标系定义

### 4.1 双目局部坐标系

- `face` 侧局部坐标系：`face_left` 相机坐标系
- `light` 侧局部坐标系：`light_left` 相机坐标系

双目三角化得到的 3D 点，默认都在该侧左相机坐标系下表达。

### 4.2 统一世界坐标系

统一标定完成后，会输出：

- `T_face_to_world`
- `T_light_to_world`

当前版本默认使用“light 侧录制的多条物理直线”来定义世界坐标系，而不是简单把 `light_left` 相机坐标系直接当作世界坐标系。

默认规则来自 `configs/simple_workflow.yaml` 中的 `unified` 配置：

- 世界坐标 `+Y`：light 侧第一条参考直线的录制方向
- 世界坐标 `XY` 平面：由第一条和第二条参考直线共同定义
- 原点：第一条参考直线起点在该直线上的投影

这意味着：

- `T_light_to_world` 一般不再是单位阵
- 屏幕四角 `C0/C1/C2/C3` 必须填写在统一世界坐标系下

## 5. 屏幕角点定义

屏幕配置文件见：

- `configs/screen.example.yaml`

四个角点顺序必须固定为：

- `C0`：左上
- `C1`：右上
- `C2`：右下
- `C3`：左下

代码现在会校验：

- 四个点是否基本共面
- 四点是否仍然能构成同一个矩形/平行四边形

如果角点顺序写错、`C2` 填错、或四点不在同一平面，程序会直接报错，而不是静默产生错误映射。

### 5.1 `invert_y` 的含义

默认情况下，`invert_y` 现在是 `false`，这与上面的角点顺序一致：

- `C0` 映射到屏幕左上角
- `C3` 映射到屏幕左下角

只有在你明确采用了相反的垂直方向定义，或者发现遮挡点上下颠倒时，才需要使用 `--invert-y`。

## 6. 推荐快速工作流

简化工作流配置文件：

- `configs/simple_workflow.yaml`

默认输出目录：

- `data/simple/recordings/`
- `data/simple/prepared/`
- `data/simple/calib/`
- `data/simple/unified/`

### 6.1 绑定 4 个摄像头

```powershell
python main.py quick-bind
```

### 6.2 预览 4 路摄像头

```powershell
python main.py quick-preview
```

OpenCV 窗口和透明屏窗口现在都支持 `q` 或 `Esc` 退出。

### 6.3 拍摄棋盘格标定图片

打开 face 侧实时预览后，调整棋盘格姿态，在画面合适时按 `c` 保存一组同步图片：

```powershell
python main.py quick-record-board --side face
```

light 侧同理：

```powershell
python main.py quick-record-board --side light
```

可选参数示例：

```powershell
python main.py quick-record-board --side light --exposure -6
python main.py quick-record-board --side face --gain 4
```

说明：

- `quick-record-board` 不再录制视频，而是在 OpenCV 预览窗口中按 `c` 保存当前同步图像
- 每按一次 `c`，会同时保存该侧左右相机各一张图片
- 建议从多个距离、角度、位置各拍若干张，直到每侧至少有 `20~40` 张有效图像
- `q` 或 `Esc` 可结束当前拍摄会话

棋盘格参数来自：

- `configs/chessboard.example.yaml`

### 6.4 完成一侧的单目 + 双目标定

```powershell
python main.py quick-calibrate-side --side face
python main.py quick-calibrate-side --side light
```

如果要拆分执行：

```powershell
python main.py quick-mono --side face
python main.py quick-stereo --side face
```

### 6.5 拍摄统一坐标系标定用的“对应黑线”

这一部分是本工程最容易误解、也最重要的地方。

统一标定当前采用的是“多条对应物理直线”方案，前提是：

- 两侧不一定有共同可见点
- 但存在若干条固定物理直线，分别穿过两组相机的视野
- 你可以在这条物理直线上放置一根黑色绳子/黑线，让四个相机各自拍到对应的黑线图像

每次 `quick-record-unified` 只拍摄一条固定物理直线：

```powershell
python main.py quick-record-unified --label line1
python main.py quick-record-unified --label line2
python main.py quick-record-unified --label line3
```

可分别设置两侧曝光/增益：

```powershell
python main.py quick-record-unified --label line1 --face-exposure -5 --light-exposure -8
```

拍摄要求：

- 一次拍摄只对应一条固定物理直线
- 在四路预览都能看清黑线时，按一次 `c` 保存同步图片
- 每条线只需要一组图片；如果效果不好，重新执行命令再拍一次即可
- 至少准备两条不平行直线，推荐三条
- 建议让背景尽量亮、黑线尽量直，方便人工在图上准确点出这条线

### 6.6 执行统一标定

```powershell
python main.py quick-unify
```

它会自动：

1. 读取所有已拍摄的 unified 黑线图片
2. 依次打开四个相机对应的统一标定图片
3. 由人工在每张图像上用鼠标点两个点，直接标出黑线位置
4. 分别从 face 侧和 light 侧的左右图像重建 3D 直线
5. 求解 `T_face_to_world` 和 `T_light_to_world`

人工标线操作：

- 左键依次点该黑线上的两个点
- 按 `Enter` 确认当前这条线
- 右键或按 `r` 清空重画
- `q` 或 `Esc` 取消当前标线

如果只有一条线，或者多条线几乎平行，会显式输出不可观测原因，例如：

```yaml
observability_ok: false
reason: need_at_least_two_line_pairs
```

或：

```yaml
observability_ok: false
reason: line_pairs_are_parallel_or_nearly_parallel
```

### 6.7 配置透明屏

```powershell
python main.py quick-set-screen `
  --width-px 1920 `
  --height-px 1080 `
  --c0 0.000 0.000 0.000 `
  --c1 0.530 0.000 0.000 `
  --c2 0.530 -0.300 0.000 `
  --c3 0.000 -0.300 0.000 `
  --monitor-index 1
```

如果画面上下颠倒，再加 `--invert-y`。

### 6.8 实时运行

```powershell
python main.py quick-run-live
```

## 7. 全参数命令

如果需要单独控制每一步，也可以使用原始命令。

### 7.1 绑定与预览

```powershell
python main.py bind-cameras --config configs/cameras.yaml --max-devices 12 --backend dshow
python main.py preview-cameras --config configs/cameras.yaml
```

### 7.2 多路录制

```powershell
python main.py record-multicam --config configs/cameras.yaml --output-dir data/recordings/session1 --duration 30
```

### 7.3 单目标定

```powershell
python main.py calibrate-mono --camera-name face_left --images-dir data/calib_images/face_left --pattern-config configs/chessboard.example.yaml --output data/simple/calib/face/face_left_intrinsic.yaml --report data/simple/calib/face/reports/face_left_report.yaml --failures-dir data/simple/calib/face/failures/face_left
```

### 7.4 双目标定

```powershell
python main.py calibrate-stereo --pair-name face_pair --left-dir data/stereo/face_left --right-dir data/stereo/face_right --left-intrinsic data/simple/calib/face/face_left_intrinsic.yaml --right-intrinsic data/simple/calib/face/face_right_intrinsic.yaml --pattern-config configs/chessboard.example.yaml --output data/simple/calib/face/face_pair_extrinsic.yaml --maps data/simple/calib/face/face_pair_rectify_maps.npz --report data/simple/calib/face/reports/face_pair_report.yaml --preview-image data/simple/calib/face/reports/face_pair_rectified_preview.png
```

### 7.5 重建亮点轨迹

```powershell
python main.py reconstruct-sequence --left-video data/recordings/session1/face_left.avi --right-video data/recordings/session1/face_right.avi --stereo data/simple/calib/face/face_pair_extrinsic.yaml --detector-config configs/detector.example.yaml --output data/simple/unified/recon/face_line1.npz --preview
```

### 7.6 统一标定

```powershell
python main.py solve-unified --config configs/unified.example.yaml --output data/simple/unified/unified_transform.yaml
```

### 7.7 实时运行

```powershell
python main.py run-live --camera-config configs/cameras.yaml --face-stereo data/simple/calib/face/face_pair_extrinsic.yaml --light-stereo data/simple/calib/light/light_pair_extrinsic.yaml --unified data/simple/unified/unified_transform.yaml --screen-config configs/screen.example.yaml --runtime-config configs/runtime.example.yaml
```

### 7.8 离线回放

```powershell
python main.py quick-demo-recording --video-dir data/recordings/session1
python main.py demo-recording --config configs/offline_demo.example.yaml
```

说明：

- `quick-demo-recording` 会在视频目录下自动查找 `timestamps.npz`
- `demo-recording` 支持通过 `timestamps_npz` 显式指定录制时保存的时间戳
- 这样离线回放会优先使用真实录制时间，而不是简单按帧号估时间

## 8. 主要配置文件说明

- `configs/cameras.yaml`：摄像头索引、分辨率、曝光、增益
- `configs/chessboard.example.yaml`：棋盘格尺寸与角点数
- `configs/detector.example.yaml`：亮点检测参数
- `configs/eye_detector.example.yaml`：眼部检测参数
- `configs/runtime.example.yaml`：实时运行参数
- `configs/screen.example.yaml`：透明屏四角与显示参数
- `configs/offline_demo.example.yaml`：离线回放配置
- `configs/simple_workflow.yaml`：快速工作流路径与默认参数

`configs/runtime.example.yaml` 中新增了：

```yaml
tracking:
  max_missing_face_frames: 3
```

这表示：

- face 检测短暂丢失时，允许保留少量历史眼部位置，减少闪烁
- 超过阈值后会清空旧位置，避免“人脸已丢失但遮挡仍继续”的错误行为

## 9. 输出文件说明

### 9.1 标定输出

- `*_intrinsic.yaml`：单目标定结果
- `*_pair_extrinsic.yaml`：双目标定外参
- `*_rectify_maps.npz`：极线校正映射
- `reports/*.yaml`：质量报告
- `failures/`：棋盘格检测失败样本

### 9.2 统一标定输出

- `data/simple/unified/recon/<label>/`：每条线重建结果
- `data/simple/unified/generated_unified_config.yaml`：自动生成的统一标定配置
- `data/simple/unified/unified_transform.yaml`：最终统一坐标变换
- `data/simple/unified/recon/<label>/face_line.yaml`：face 侧黑线重建结果
- `data/simple/unified/recon/<label>/light_line.yaml`：light 侧黑线重建结果
- `data/simple/unified/recon/<label>/*_selection.yaml`：人工标线结果

### 9.3 采集输出

- `<role>/shot_XXXX.png`：按键保存的同步图片
- `<role>/timestamps.npy`：该路每张图片的采集时间戳
- `timestamps.npz`：整次会话的汇总时间戳
- `session.yaml`：该次拍摄会话的元信息

## 10. 质量判据建议

- 单目 RMS：尽量 `< 0.5 px`
- 双目标定 RMS：尽量 `< 0.8 px`
- 校正后极线误差：尽量 `< 1 px`
- 每个相机单目标定有效图像：建议 `20~40` 张
- 每组双目标定有效样本：建议 `15~30` 组
- 统一标定：至少 `2` 条不平行直线，推荐 `3` 条

如果 `unified_transform.yaml` 中这些指标明显偏大：

- `residual_rmse_m`
- `residual_max_m`
- `direction_error_mean_deg`

通常说明：

- 对应直线并非同一条物理直线
- 亮点没有严格沿固定直线运动
- 双侧某一边的双目标定质量不足
- 第一条、第二条线过于接近平行

## 11. 常见问题

### 11.1 屏幕遮挡上下颠倒

先检查角点顺序是不是：

- `C0` 左上
- `C1` 右上
- `C2` 右下
- `C3` 左下

如果顺序没问题但仍然颠倒，再尝试 `--invert-y`。

### 11.2 `quick-unify` 成功了，但实时遮挡位置不对

优先检查：

1. 屏幕四角是否填写在统一世界坐标系下
2. 第一条 unified 直线的录制方向是否符合你希望的世界 `+Y`
3. `unified_transform.yaml` 中残差是否过大

### 11.3 离线回放与现场效果不一致

请确认：

- 视频目录里是否存在 `timestamps.npz`
- `demo-recording` 是否提供了 `timestamps_npz`

没有真实时间戳时，回放只能退化为按帧号估时。

### 11.4 标定报告里的建议文字乱码

这个问题已经在当前版本修复。重新执行标定后生成的新 `reports/*.yaml` 会使用正常中文建议。

## 12. 当前限制

- 眼部检测仍主要依赖 Haar cascade + 暗区域估计，适合原型验证，但对极端姿态和复杂遮挡不够鲁棒
- 亮点检测当前偏向高亮单点/少量点目标，若远光形态非常复杂，仍需要继续调 `detector` 参数
- 统一标定目前采用“多条对应直线”方案，不支持旧版公共点/公共面方案

## 13. 建议的第一次验证顺序

如果你是第一次在新设备上部署，推荐按下面顺序走：

1. `quick-bind`
2. `quick-preview`
3. `quick-record-board --side face`
4. `quick-record-board --side light`
5. `quick-calibrate-side --side face`
6. `quick-calibrate-side --side light`
7. 拍摄至少两条 unified 黑线
8. `quick-unify`
9. `quick-set-screen`
10. `quick-run-live`

这样最容易定位问题是在“采集 / 标定 / 统一坐标 / 屏幕映射”哪一层。

## 14. 测试方式汇总

如果你现在不是要直接跑完整防远光流程，而是想分别验证某个局部功能，这一节可以直接照着用。

### 14.1 测试 4 路摄像头是否绑定正确

用途：

- 检查 `face_left / face_right / light_left / light_right` 是否绑对
- 检查每路画面是否正常、方向是否正确、有没有掉帧或黑屏

命令：

```powershell
python main.py quick-preview
```

如果只想看某几路，也可以用原始命令：

```powershell
python main.py preview-cameras --config configs/cameras.yaml --roles face_left face_right
python main.py preview-cameras --config configs/cameras.yaml --roles light_left light_right
```

### 14.2 测试 face 侧双目是否正确识别人眼 3D 位置

这是你提到的“测试每侧摄像头双目视觉识别对应目标位置”的第一种情况。

用途：

- 只验证 `face_left + face_right` 这一组双目
- 检查程序是否能识别人眼中心
- 检查三角化后的人眼 3D 坐标是否稳定
- 不依赖 unified/world/screen 配置

前提：

- face 侧双目标定已经完成
- `data/simple/calib/face/face_pair_extrinsic.yaml` 存在

推荐命令：

```powershell
python main.py quick-test-side --side face
```

如果想把测试结果保存下来：

```powershell
python main.py quick-test-side --side face --output data/test_outputs/face_side_test.npz
```

运行现象：

- 窗口会显示 `face_left` 和 `face_right` 两幅图
- 会在画面上标出检测到的人眼位置
- 底部状态栏会显示类似：

```text
face local xyz = (x, y, z) m, conf=0.82
```

含义：

- `xyz` 是 face 左相机坐标系下的人眼 3D 位置
- `conf` 是当前帧匹配/三角化置信度

你可以这样判断结果是否正常：

- 头部轻微移动时，`xyz` 应连续变化，不应乱跳
- 左右相机上的标记点应大致落在眼部中心附近
- 如果频繁显示 `face local: no detection`，说明眼部检测参数或拍摄条件需要调整

### 14.3 测试 light 侧双目是否正确识别亮灯 3D 位置

这是第二种情况：验证 `light_left + light_right` 是否能检测亮点/车灯，并恢复其 3D 位置。

用途：

- 只验证 light 侧双目
- 检查亮点检测是否稳定
- 检查多候选亮点时匹配逻辑是否正常

前提：

- light 侧双目标定已经完成
- `data/simple/calib/light/light_pair_extrinsic.yaml` 存在

推荐命令：

```powershell
python main.py quick-test-side --side light
```

保存测试结果：

```powershell
python main.py quick-test-side --side light --output data/test_outputs/light_side_test.npz
```

运行现象：

- 窗口会显示 `light_left` 和 `light_right` 两幅图
- 每个候选亮点会被标框或标点
- 底部状态栏会显示类似：

```text
light local xyz = (x, y, z) m, conf=0.76, matches=2
```

含义：

- `xyz` 是 light 左相机坐标系下的亮点 3D 位置
- `matches=2` 表示当前帧左右相机中找到并成功匹配了 2 对候选亮点，程序会优先显示置信度更高的一组

你可以这样判断结果是否正常：

- 真正的亮灯目标应该持续被标中
- `matches` 长期为 0 说明左右视图没正确匹配上
- 如果检测框总落在反光、环境光斑而不是目标灯上，需要继续调 `configs/runtime.example.yaml` 里的 `detectors.light`

### 14.4 用通用命令测试某一侧双目

如果你不想依赖 `simple_workflow.yaml`，而是想显式指定配置文件，可以使用：

测试 face 侧：

```powershell
python main.py test-side-stereo --side face --camera-config configs/cameras.yaml --stereo data/simple/calib/face/face_pair_extrinsic.yaml --detector-config configs/eye_detector.example.yaml
```

测试 light 侧：

```powershell
python main.py test-side-stereo --side light --camera-config configs/cameras.yaml --stereo data/simple/calib/light/light_pair_extrinsic.yaml --detector-config configs/detector.example.yaml
```

保存结果：

```powershell
python main.py test-side-stereo --side light --camera-config configs/cameras.yaml --stereo data/simple/calib/light/light_pair_extrinsic.yaml --detector-config configs/detector.example.yaml --output data/test_outputs/light_manual_test.npz
```

适合场景：

- 你想切换另一套标定文件
- 你想临时试不同的检测器配置
- 你想在不同机器上手动指定路径

### 14.5 测试单侧标定质量

如果你怀疑不是检测出了问题，而是双目标定本身不够好，可以这样查：

1. 重新预览摄像头，确认左右相机没绑反
2. 查看对应 report 文件

face 侧：

- `data/simple/calib/face/reports/face_left_report.yaml`
- `data/simple/calib/face/reports/face_right_report.yaml`
- `data/simple/calib/face/reports/face_pair_report.yaml`

light 侧：

- `data/simple/calib/light/reports/light_left_report.yaml`
- `data/simple/calib/light/reports/light_right_report.yaml`
- `data/simple/calib/light/reports/light_pair_report.yaml`

重点关注：

- `mono_rms_px`
- `stereo_rms_px`
- `epipolar_error_mean_px`
- `valid_pairs`

如果这些数值明显偏大，那么即使检测点看起来位置差不多，最后的 3D 坐标也可能不稳定。

### 14.6 测试“从眼睛到灯”的完整实时链路

当你已经确认：

- face 侧能稳定给出人眼 3D
- light 侧能稳定给出亮点 3D
- unified 和 screen 都配置好了

就可以跑完整链路：

```powershell
python main.py quick-run-live
```

这一步主要验证：

- 两侧 3D 点是否统一到同一个世界坐标系
- 视线与透明屏的交点是否合理
- HDMI 屏上的遮挡斑点是否跟随目标变化

### 14.7 测试离线录像而不是实时摄像头

如果你想反复调算法，而不想每次都连接真实相机，可以对已录制数据做离线测试：

```powershell
python main.py quick-demo-recording --video-dir data/recordings/session1
```

或者：

```powershell
python main.py demo-recording --config configs/offline_demo.example.yaml
```

适合场景：

- 复现某次测试中的问题
- 调亮点检测参数
- 调整 face/light 识别逻辑而不反复采集

### 14.8 测试结果文件里都有什么

使用 `quick-test-side --output ...` 或 `test-side-stereo --output ...` 后，会生成一个 `.npz` 文件，里面通常包含：

- `timestamps`：每帧时间戳
- `points_3d`：三角化后的 3D 点
- `left_points`：左相机上的 2D 检测点
- `right_points`：右相机上的 2D 检测点
- `confidence`：每帧置信度
- `success`：该帧是否成功得到有效 3D 点
- `frame`：当前使用的局部坐标系名称

这类文件适合后续做：

- 稳定性分析
- 抖动统计
- 误差可视化
- 离线画轨迹

### 14.9 推荐的调试顺序

如果你要排查“某一侧为什么识别不到目标位置”，建议按下面顺序来：

1. `quick-preview`
2. `quick-test-side --side face` 或 `quick-test-side --side light`
3. 检查对应侧的 `reports/*.yaml`
4. 如果单侧没问题，再去跑 `quick-run-live`

这样能避免把“摄像头绑定错误、检测参数问题、双目标定问题、统一坐标问题、屏幕映射问题”混在一起排查。
