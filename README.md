# Code Golf & Heuristic Learning Lab

探索**「不用神经网络、用极简代码与启发式方法解决 AI / 控制 / 感知任务」**的实验合集：每个子目录都是一个独立可复现的案例，既包含追求极致字节数的 **Code Golf 压缩版**，也保留完整的**高可解释性脚手架、评测脚本与实现思路文档**。

---

## 实验目录

| 子目录 | 任务 | 核心玩法与亮点 | 详细文档 |
| :--- | :--- | :--- | :--- |
| [`quickdraw-doodles/`](quickdraw-doodles/) | Google Quick, Draw! 10 类简笔画分类 | 154B~248B `int64` 溢出 Code Golf（67.7% ~ 78.1%）vs 683B 无溢出直存量化（83.6%）vs 115 具名特征高可解释线性/核模型（90.4% / 92.1%） | [README](quickdraw-doodles/README.md) |

*(后续将陆续添加更多案例：如 Dellacherie 俄罗斯方块极简启发式 AI、10 行 `gzip` 零参数分类器、倒立摆/月球着陆器纯公式控制、ARC-AGI 极简解题、口语数字频域识别等。)*

---

## 灵感来源、前人工作与相关赛事脉络

「用极简代码解决智能任务」并非凭空出现的新鲜事，它横跨了近四十年的硬核极客传统与近年 AI 顶会的正式赛事：

### 1. 近年 AI Coding Agent 与启发式学习出圈案例
* **154 字节 MNIST 分类器与社区接力（2026）**：剑桥大学助理教授 **Miles Cranmer** 借助符号回归（PySR）与 GPT-6.3 Astra，将 MNIST 手写数字分类器（代码 + 权重）压缩到仅 **154 字节**（3 行 NumPy，利用二阶梯度 + `irfftn` + 64 位整数溢出打包权重，准确率约 **95%**）。此后社区自发形成「字节数 vs 准确率」前沿接力，例如 Joe Philleo 做到 **993 字节 99% 准确率**，多 Agent 协同探索出 **1,957 字节 99.41%** 版本。
* **365 字节代码实现灵巧手转笔（2026）**：OpenAI 研究工程师**翁家翌（Jiayi Weng）**在 *Beating Neural Nets with Code* 系列中提出**启发式学习（Heuristic Learning）**范式——抛弃神经网络与反向传播，让 Coding Agent 在仿真环境里自主试错写代码，最终用 **365 字节**纯 Python 代码（核心为 176 个字符编码的 8 组手势循环）完成灵巧手空中接笔与连续转笔，并在 ImageNet-1K 上用纯传统视觉代码达到 66% Top-1 准确率（超越 AlexNet）。

### 2. AI 与推理领域的正式赛事
* **NeurIPS 2025 – Google Code Golf Championship**（Google DeepMind 主办，Kaggle，总奖金 $100,000）：2025 年 7–10 月举办，吸引 1,100+ 支队伍参赛。任务基于 François Chollet 的 **ARC-AGI** 抽象视觉推理题库，要求为几百道网格变换题写出**字节数最短的 Python 解题程序**，以逼近这些推理问题真实的程序复杂度（柯尔莫哥洛夫复杂度），推动了「人类手工 golf + LLM 自动程序压缩」的结合。
* **OpenAI Parameter Golf**（2026）：将 Code Golf 思路引入语言模型训练——要求**训练代码 + 压缩后模型权重总计不超过 16 MB**，在 8×H100 上 10 分钟内训完，按验证集每字节比特数（bits-per-byte）排位。
* **Hutter Prize（胡特压缩奖，2006 年至今）**：AI 理论家 Marcus Hutter 设立的长期现金悬赏，要求将 1GB 英文维基百科（`enwik9`）无损压缩至最小（**必须把解压程序本身的大小计入总字节数**）。其核心哲学是**「压缩即智能」**——程序想把数据压到极限，必须隐式建模语言规律与世界知识。

### 3. 机器学习与游戏 AI 的极简前人传奇
* **ACL 2023「十几行 `gzip` 零参数分类器」**：论文 *"Low-Resource Text Classification: A Parameter-Free Classification Method with Compressors"*（Jiang 等人，Findings of ACL 2023）仅用标准库 `gzip` 计算**归一化压缩距离（NCD）**配合 kNN，零参数、零训练便在多个低资源文本分类基准上打平甚至超过微调的 BERT；社区随后也将不到 10 行的 `gzip` 分类器搬到 MNIST 上（~78%）。
* **俄罗斯方块：Pierre Dellacherie（2003） & El-Tetris / Thiery & Scherrer（2009）**：法国工程师 Pierre Dellacherie 仅凭 **6 个完全可解释的棋盘特征**（落点高度、消除格数、行跳变、列跳变、空洞数、井深和）做线性加权，便造出近乎「打不死」的俄罗斯方块 AI；后续研究者用交叉熵方法（CEM）微调权重，创下单局消除**数千万行**的纪录，成为「极简启发式吊打深度强化学习」的教科书级案例。
* **极简国际象棋引擎（Toledo Nanochess / BootChess）**：Oscar Toledo G. 的 **Toledo Nanochess** 用约 1KB 的 C/JS 代码实现了完整象棋引擎（多次斩获 IOCCC 奖项）；**BootChess** 更是用 x86 汇编将能下棋的象棋引擎塞进了 **487 字节**。

### 4. 硬核极客传统与「字节艺术」源头
* **Demoscene（256 字节 / 4KB Intro 竞赛，1980 年代至今）**：欧洲最硬核的程序员亚文化（如 Revision、Assembly 年度赛事），比拼谁能在 **256 字节或 4KB** 的单个可执行文件里现场实时渲染完整 3D 动画与合成音乐。利用数学公式展开、位运算与整数溢出构造伪随机结构等技巧，最早正是 Demoscene 玩家打磨到极致的。
* **Shadertoy / Dwitter（140~280 字符图形高尔夫）**：在一条推文长度的 GLSL 或 JS 代码里，纯靠数学公式画出光线步进（Raymarching）3D 分形、地形与海面光影。
* **常设极客社区**：[Code Golf Stack Exchange](https://codegolf.stackexchange.com/)、[code.golf](https://code.golf/) 与历史悠久的 **IOCCC（国际混乱 C 代码大赛）**。

---

## 仓库规范

* 每个案例放在独立子目录中，自带 `README.md`、`download_data.py`（如需外部数据）与评测脚本。
* **所有原始数据集与二进制模型缓存均已加入 `.gitignore`**（不进入 Git 仓库），克隆后按各子目录 `README.md` 中的命令即可一键重新下载与复现。
