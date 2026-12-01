# 土家摆手舞 单曲推理（自包含）

输入一首歌，输出**编舞表** + **起舞位置** + **带原声的火柴人视频**。本文件夹不依赖项目里任何其它路径，可以整个拷走。

---

## 目录结构

```
摆手舞单曲推理/
├── predict.py                    主脚本（入口）
├── stick_render.py               火柴人渲染器（由 predict.py 以子进程调用）
├── models.py                     两个模型的网络结构
├── choreo_analyzer.py            节拍网格 / 强拍相位 / 规则起舞点
├── build_dataset.py              59 维特征提取 / 动作重定时 / 投影
├── ckpt/
│   ├── deploy_start.pt           起舞起点检测（5.5 MB）
│   └── deploy_bar.pt             逐八拍编舞（21 MB）
├── 数据集_摆手舞/motion/lib/     9 段归一化动作库（poses + keypoints3d）
├── music/                        ★ 把要分析的歌放进这里
└── output/                       运行后自动生成，存放结果
```

总共约 28 MB。

---

## 环境要求

1. Python 3.8+，以及这些包：

```bash
pip install numpy scipy librosa soundfile torch matplotlib
```

2. 系统里要有 `ffmpeg`（合成音轨用）：

```bash
ffmpeg -version     # 能打印版本就行
# Ubuntu/Debian 装法： sudo apt install ffmpeg
```

3. 有 NVIDIA 显卡可以加 `--device cuda` 提速，没有也能跑（默认 CPU）。

4. PyTorch 版本：**>= 1.9 均可**。已在 1.12（conda easymocap 环境）和 2.13 上实测通过；
   checkpoint 的加载做了版本兼容（`weights_only` 参数在 torch 2.0 才引入）。

---

## 怎么运行

### 最常用：三步

```bash
cd 摆手舞单曲推理
cp /path/to/你的歌.mp3 music/      # 1. 把音乐放进 music/
python3 predict.py                # 2. 运行（不需要任何参数）
```

等几十秒，`output/` 里会出现三个文件：

```
output/
├── 你的歌_编舞表.csv        逐段编舞表
├── 你的歌_预测信息.json     起舞点 / BPM / 逐八拍标签 / 置信度
└── 你的歌_火柴人.mp4        与歌曲等长的火柴人视频（含原声）
```

### 其它用法

```bash
# 指定文件
python3 predict.py music/某个歌.mp3

# music/ 里放了多首歌，想分析其中一首
python3 predict.py --dir music

# 只要编舞表，不渲染视频（快很多，3 秒左右）
python3 predict.py --no-video

# 起舞点改用能量规则算，不用神经网络
python3 predict.py --use-rule-onset

# 输出到别的地方
python3 predict.py --outdir /tmp/结果

# 用 GPU
python3 predict.py --device cuda

# 关掉火柴人的段间朝向修正（用来对比）
python3 predict.py --no-orient-fix
```

---

## 输出长什么样

### 编舞表 CSV

```
序号,动作名称,八拍数,八拍范围,开始时间(s),结束时间(s),时长(s),置信度
1,变换动作,1,1-1,5.43,11.59,6.15,0.870
2,双摆,4,2-5,11.59,36.20,24.61,0.930
3,变换动作,1,6-6,36.20,42.38,6.18,0.878
4,播种,2,7-8,42.38,54.66,12.28,0.971
```

（这是实测样例。`八拍范围` 从起舞点算起，第 1 个八拍 = 起舞的第 0–1 个八拍。）

### 视频

- 480×480，30 fps，h264 + aac
- **长度严格等于歌曲长度**，屏幕上的秒数就是歌曲秒数
- 三段结构：前奏（空场，显示「前奏(未起舞)」）→ 舞蹈（显示动作名和当前第几个八拍）→ 结尾（空场）

---

## 内部流程（一句话版）

```
mp3 → 22050Hz 单声道
    → 节拍网格（BPM / 拍点 / 强拍相位 / 规则起舞点）
    → 59 维特征 @43.07fps
    → StartConv 判定起舞位置
    → 按起舞点切八拍 → BarTransformer 逐八拍分类
    → 合并成段表
    → 查动作库 + 四元数重定时 + 朝向对齐 + 平移重锚定
    → 铺到歌曲时间轴 → 渲染火柴人 → 合原声
```

详细到每一步的实现见项目根目录的 `流程说明_单曲推理.md`。

---

## 常见问题

**Q：报「目录里没有找到音频文件」**
A：`music/` 里没放歌，或扩展名不在支持列表里。

**Q：报「目录里有 N 个音频文件」**
A：`music/` 里放了多首。用 `python3 predict.py music/某首.mp3` 指定。

**Q：报「缺少模型文件」**
A：`ckpt/` 不完整，整个文件夹没拷全，重新拷一次。

**Q：报 ffmpeg 相关错误**
A：`ffmpeg` 没装或不在 PATH 里。视频渲染和合音轨都依赖它。

**Q：视频能播但没声音**
A：99% 是 ffmpeg 调用失败。`output/` 里如果同时有 `_火柴人.mp4` 说明合音轨那步过了；若报错没生成，先单独测 `ffmpeg -version`。

**Q：起舞位置和规则算的差很多**
A：加 `--use-rule-onset` 对比一下哪个更准。两者的值每次运行都会打印出来。

**Q：编舞表为什么总是「规范循环顺序」**
A：这是数据本身的问题，不是 bug。模型训练用的编舞标签，在统计上主要由「第几个八拍」决定，音乐信息占比很小（论文里位置基线的 macro-F1 甚至略高于音频模型，打乱音频也不掉分）。所以管线是通的，但逐八拍动作本质上在复现规范顺序。详见项目根目录论文的 Task B 章节。

**Q：能不能换成「真的听音乐」的模型**
A：可以。项目里 `DSH_LABELS=v2 python3 exp/train_deploy.py` 会用 v2 标签重训，然后把新的 `models/*.pt` 拷到 `ckpt/` 覆盖。v2 上音频模型显著优于位置基线，但绝对准确率会降到 0.62 左右。

**Q：换一个采样率或改 hop 行不行**
A：不行。22050 Hz 和 hop=512 是模型训练时的硬约定，改了特征就全错。
