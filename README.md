# 第一篇｜为自主挖掘因子打基础：用 PyTRIO 训练能写对公式的 27B Agent

我们希望 Agent 最终能自己提因子、看回测、决定下一步试什么。但在让它决定**做哪个实验**之前，先要确认它能可靠地**做成自己打算做的实验**。对一个通过公式调用回测工具的 Agent 来说，稳定交付可执行、语义一致的因子公式，是自主研究的必要前提，而不是发现 Alpha 的充分条件。第一篇先把这项基本功单独拿出来训练与验收：固定研究意图后，144 道未见组合题的一次交付正确率由 22.92% 提升至 96.53%。

> **代码出处与消耗**
>
> - [v1.1.0 固定版本](https://github.com/Hansa-One/pytrio-alpha101-sft/tree/v1.1.0) · [训练代码](https://github.com/Hansa-One/pytrio-alpha101-sft/blob/v1.1.0/quant_tutorial/train_epoch.py) · [复现命令](start.md)。仓库本身就是完整案例，可独立复制运行。
> - 一轮 LoRA 监督微调：**18 次优化器更新，64,407 个输入 token，4,224 个监督目标**。训练后开发集采样 16 次，输入 3,640、生成 460 token。正式盲测每个模型各采样 144 次，基座与 LoRA 各输入 31,476 token，分别生成 4,552 和 2,848 token。运行记录只统计 token 用量，未取得货币结算账单，不以 token 数折算费用。
> - [SwanLab 公开训练曲线](https://swanlab.cn/@pescn/pytrio-alpha101-sft/runs/wt6r2fb1) · [144 题盲测](https://swanlab.cn/@pescn/pytrio-alpha101-sft/runs/1j3508jm) · [三期回测](https://swanlab.cn/@pescn/pytrio-alpha101-sft/runs/8rlv8ffb)。三项均为原实验的公开指标镜像，保留原始步号，没有重新训练或采样。如需核对原始时间戳与文件指纹，请查阅[云端导出档案](curves/source.json)。

## 介绍

假设研究员向 Agent 提出一个想法（取自本次盲测原题）：

> 今日的比较指标为开盘价相对于历史水平的倍数；历史水平取5个交易日前结束的3日均值。返回倍数的截面百分位名次。

这里由人给出研究意图，是为了让“有没有把想法写对”有一个明确的验收标准。将来即便想法由 Agent 自己提出，落到代码里也一样要过这道关。

面对这道题，基座模型给出了 `rank(open / ts_mean(delay(close, 5), 3))`：它不仅在 JSON 外层套上了 Markdown 代码围栏，还悄悄把分母从开盘价换成了收盘价。而微调后的 LoRA 完整原答是：

```json
{"expression":"rank(open/ts_mean(delay(open,5),3)-1)"}
```

`ts_mean(delay(open,5),3)` 在 t 日取的是 t−7、t−6、t−5 三个交易日的开盘价均值。做截面排名之前给所有股票统一减去常数 `1`，不会改变相对次序与并列关系，因此多出的 `-1` 不影响计算结果。详见 [ID `6d50a5a73ef263c929df` 的配对判分](examples/blind-27b-base-e1/paired.jsonl)。**我们按面板计算出的实际数值判等，而不是比对公式字符串。**

相比格式不合规，把 `open` 写成 `close` 这种字段偏差要隐蔽得多：剥掉围栏后，写错字段的公式照样能通过解析、跑完回测，并返回一个精确到小数点后多位的收益数字——但那是**另一个因子**的成绩。一旦 Agent 据此否定原本的假设，或顺着这个分数继续改写，它就是在用错误实验的反馈做研究决策。这正是第一篇先验收公式数值、而不直接拿回测收益去训练模型的原因。

本文沿用 [PyTRIO 官方 ReTool](https://docs.pytrio.com/examples/agentic-rl/retool) 的案例组织方式，但训练算法不同：本任务有可精确核验的示范公式，采用 **SFT + assistant-only loss**，不涉及 PPO、收益奖励反传或任意 Python 执行工具。模型只负责把意图翻译成公式，PyTRIO 负责远端梯度更新，白名单解释器与数值裁判则全部在本机运行。

## 实验配置

| 项目 | 参考运行 |
|---|---|
| 基座与环境 | `Qwen/Qwen3.8-27B`；Linux / Python 3.12.13；PyTRIO 0.2.9，Transformers 5.25.1，SwanLab 0.10.6 |
| 数据 | `alpha-intent-v1`；训练集 288 条（12 个组合族）；盲测终评 144 条（另 6 个组合族）；16 道已公开开发题不参与终评 |
| 更新 | LoRA rank 16，开启 attention 与 MLP，输出嵌入层不训练；batch 16 × 18 步 = 1 轮；固定样本顺序 |
| 优化器 | Adam，学习率 `1e-4`，β₁=0.9、β₂=0.95、eps=`1e-8`，权重衰减 0，梯度裁剪 1 |
| Checkpoint | 预先锁定最后一步，同时保存 sampler 权重与完整训练 state；不按盲测成绩挑选权重 |
| 采样与评分 | 关闭思考，seed 17、temperature 0.4、每题最多生成 384 个 token；仅取首答，不重采 |

## 代码结构

```text
alpha101_sft/
├── start.md                     # 从安装、离线复算，到自有权重的付费训练与评测
├── prepare_tokenizer.py          # 固定魔搭版本，只下载并校验分词器文件
├── quant_tutorial/
│   ├── factors.py               # 类 alpha101 风格白名单、历史窗口依赖与面板求值
│   ├── corpus.py                # 确定性语料生成、数据指纹校验与盲测数值裁判
│   ├── train_epoch.py           # 右移掩码、18 次更新、本地与云端双留档及 checkpoint
│   ├── semantic_exam.py         # 独立语义开发题与双层评分
│   ├── blind_sample.py          # 基座与指定训练目录的 LoRA 成对采样首答
│   └── data.py / scoring.py / environment.py / base_rollout.py 等  # 扩展回测环境
├── corpora/alpha-intent-v1/      # train、blind、evaluator 与冻结清单
├── examples/                    # 训练与开发记录、两组盲测原答、三期回测轨迹
├── curves/                      # SwanLab 指标导出数据与来源说明
├── figures/                     # 随包发布的矢量图，可离线查看与重绘
├── export_curves.py / plot_results.py
└── pyproject.toml / tests/
```

## 环境与数据

**免费复核路线**：按 [start.md 第 1 节](start.md)安装数值依赖，没有模型服务账号也能在本地完整复算并重绘图表。**重新训练路线**：额外安装 `.[train]`，运行 `python prepare_tokenizer.py`，并向当前进程注入 `PYTRIO_API_KEY`、`SWANLAB_API_KEY`、`SWANLAB_PROJ_NAME`。完整的 27B 模型权重无需、也不会随包分发；访问远端 checkpoint 受各账户自身权限约束。

每条训练样本由 `system / user / assistant` 三段消息组成：`system` 只声明公式语法规格，不给现成因子示例；`user` 描述中文研究意图；`assistant` 只输出单字段 JSON。白名单公式支持 `open`、`close`、`volume`、`amount` 四个字段、四则运算，以及 `delay(x,n)`、`ts_mean(x,n)`、`ts_std_dev(x,n)` 和 `rank(x)`。其中 `rank` 是**同一交易日跨股票**的截面百分位排名，而非单只股票自身的历史分位；窗口期 `n` 为 1–252 的整数字面量。文中称之为**类 alpha101 风格**，并不承诺完整兼容 WorldQuant Alpha101 或任何商业终端的公式语言。

构造语料时，我们先按算子组合族切分训练集与盲测集，再替换字段、窗口长度和中文表述。抹去具体字段名与数值常量后，两组的算子树骨架交集为零（这保证结构模板不重叠，但不等同于证明任意两式在代数上绝不等价）。生成器在两个固定的 42 日 × 7 股合成面板（覆盖缺失值、并列值与常数区间）上，将每道题的标准答案与独立的 pandas 参考实现逐项比对。盲测文件只暴露题面和不透明 ID；训练脚本只读取训练文件与清单——这是实验流程上的逻辑隔离，不是对拥有目录读取权限的用户做访问控制。

## 核心逻辑

### 1. 一次右移，只监督模型需要交付的答案

[`train_epoch.prepare`](quant_tutorial/train_epoch.py) 分别编码禁用思考的对话前缀与标准 JSON 答案，并在答案末尾补上结束符 EOS 得到 `target`。构造 `Datum` 的核心代码如下：

```python
ids = prompt + target
w = np.zeros(len(ids) - 1, dtype=np.float32)
w[len(prompt) - 1:] = 1
datum = trio.Datum(
    model_input=trio.ModelInput.from_ints(ids[:-1]),
    loss_fn_inputs={'target_tokens': np.asarray(ids[1:], dtype=np.int32), 'weights': w},
)
```

为什么权重从 `len(prompt) - 1` 而不是 `len(prompt)` 开始置 1？因为自回归序列右移一位后，prompt 的最后一个位置预测的正是答案的第一个 token；如果把这个位置也屏蔽掉，模型就会漏学 JSON 开头的 `{`。结尾的 EOS 同样计入损失，而前面的系统规则与用户题面全部置零。远端训练时显式传入 `auto_shift=False`，防止后端重复右移。

### 2. 每批一次反传、一次更新，远端确认才记完成

[训练主循环](quant_tutorial/train_epoch.py)依次调用 `trainer.forward_backward(batch, loss_fn='cross_entropy', auto_shift=False).result()` 计算有效监督位置的平均负对数似然，再调用 `trainer.optim_step(adam).result()` 更新参数。本地日志将“发出更新请求”和“收到更新确认”拆成两条事件记录，同时向 SwanLab 同步步号、监督 token 数、loss 与优化器统计量。在创建远端训练客户端之前，脚本会先向 SwanLab 写入一条预检指标并验证云端可读回——监控链路不通，就不启动计费训练。

第 18 步结束时，脚本同时调用 `save_weights_for_sampler` 和 `save_state`（参见[归档 checkpoint 记录](examples/alpha-sft-27b-e1-run/checkpoint.json)）：前者生成的路径专供推理采样，后者保存包含优化器在内的完整训练状态，供后续阶段恢复训练。两类 URI 用途不同，不能混用。

### 3. 成对采样与双层离线判分

[`blind_sample.py`](quant_tutorial/blind_sample.py) 让基座与微调模型共享完全相同的 prompt token 序列，唯一的区别是采样客户端是否加载训练后的 sampler 路径。等全部 288 份原始回答落盘后，[`corpus.score`](quant_tutorial/corpus.py) 再加载裁判真值统一判分。我们预先固定了两项指标：**严格正确率**要求原始输出本身就是仅含 `expression` 字段的合法 JSON，且公式可编译、在两个合成面板上的计算结果与真值完全一致；**去围栏诊断正确率**只额外允许剥离最外层完整包裹答案的一层 Markdown JSON 代码围栏，其余内容一字不改。诊断指标仅用于拆解错误来源，不能当作工具调用的实际成功率。

## 运行训练与查看曲线

正式运行前先做本地预检：`python -m quant_tutorial.train_epoch --output work/sft-check`。预检不会创建远端客户端。核对模型名称、token 规模与更新步数无误后，再显式加上 `--execute` 发起真实训练：`python -m quant_tutorial.train_epoch --output work/my-epoch1 --execute`。该命令在 18 步更新后还会自动采样 16 道开发题；指定的输出目录必须尚不存在。

![18 次更新的监督 token 平均负对数似然，纵轴为对数尺度](figures/training_loss.svg)

读这张图时要注意损失的**分母**：每个点代表当前批次中答案与 EOS token 的平均负对数似然，既不含 prompt 位置，也不是验证集正确率。第 1 批约为 0.612，第 18 批降至约 0.000061，中途批次有正常波动。读者可直接对照[SwanLab 导出数据](curves/training.csv)与[本地逐批日志](examples/alpha-sft-27b-e1-run/steps.jsonl)；不要单凭一条下降的训练损失曲线就断言模型已经泛化。

## 盲测评估

建议先用免费命令复算随包归档的原始回答，核对无误后再决定是否付费重新采样：

```sh
for arm in base lora; do
  python -m quant_tutorial.corpus score corpora/alpha-intent-v1 "examples/blind-27b-base-e1/$arm.jsonl"
done
```

![基座与 LoRA 在 144 题上的严格正确率和仅剥围栏后的数值正确率](figures/blind_strict_vs_strip_fence.svg)

在 144 道未见组合题上，**可直接交付工具执行的严格正确回答从 33 份增加到 139 份（净增 106 份）；即便先替基座剥去外层 Markdown 围栏、只比对公式数值，正确数也从 129 份增加到 139 份（净增 10 份）。** 此前在 16 道开发题上，两种口径曾给出截然不同的观感（严格口径 6→14，去围栏口径 14→14），因此我们在打开盲测集前就同时锁定了这两项指标，避免看完结果再挑选有利口径。

增益在不同结构族之间并非均匀分布：“相对于历史均值的倍数再排名”一族，去围栏后的数值正确数由 9/24 升至 24/24；而“今日与历史波动排名之差”一族则由 24/24 回落到 19/24——其中 5 道题的 LoRA 输出虽然外层 JSON 合规，但内部公式未能通过语法编译。其余四个组合族在去围栏口径下均达到 24/24。如需排查具体错例，可按题目 ID 对照查阅[基座原答](examples/blind-27b-base-e1/base.jsonl)、[LoRA 原答](examples/blind-27b-base-e1/lora.jsonl)与[逐题配对报告](examples/blind-27b-base-e1/paired.jsonl)。

若要评测你自己训练出的 checkpoint，可运行 `python -m quant_tutorial.blind_sample --training-run work/my-epoch1 --output work/my-blind`。**该命令会发起付费远程采样**，仅复核本文结果时无需执行。

## 应用演示（非训练目标）：公式能跑通回测，不等于会挖 Alpha

接下来把微调后的模型放进一个它从未被直接训练过的多轮研究场景：在 9 月可见期反复提议因子、查看回测，最后自行挑出一个候选提交给 10–11 月的独立持出期。我们在 2022、2023、2024 三个秋季窗口上固定相同的尝试预算，同时对比未微调基座、微调后 LoRA 与同预算规则脚本（30 股动态流动性股票池、等权持有 Top-5、双边各扣 10 bp 假设交易成本）。行情来自[魔搭社区日线数据集](https://modelscope.cn/datasets/qusong0627/LightGBM_Alpha300)，按后复权开盘参考价撮合；这一步只做推理评测，没有用股票收益做第二阶段训练。

![三个秋季持出窗口中，基座、LoRA 和脚本的净主动收益（百分点）](figures/autumn_net_active.svg)

结果显示，2023 年秋季 LoRA 跑输同池等权基准；三个窗口的平均净主动收益虽然高于基座，但仍低于简单脚本。这组演示验证的是“模型生成的公式已经能顺畅接入回测闭环”，而不是“模型已经学会挑选有超额收益的研究假设”。详见[分年提交公式与收益汇总](examples/alpha-active-autumn/comparison.json)及[公开指标导出](curves/autumn.csv)。

## 训练观察重点与复现边界

- **先分清失败出在哪一层。** 外层 JSON 解析失败、公式 DSL 编译失败、公式能跑但面板数值算错，是三类性质完全不同的问题。解读总体通过率时，应同时查看去围栏诊断指标和各组合族的分项表现。
- **先核对跑的是不是同一次实验。** [语料清单](corpora/alpha-intent-v1/manifest.json)锁定了训练样本与裁判源码的哈希；[训练配置](examples/alpha-sft-27b-e1-run/config.json)锁定了分词器与依赖版本；[云端核验记录](examples/alpha-sft-27b-e1-run/verification.json)对应完整的 18 次参数更新。不要把本地预检误当成真实训练步，运行中断时也不要在不检查远端状态的情况下盲目整轮重跑。
- **把结论留在实验证据支持的范围内。** 本文只包含一轮训练、一个采样种子和六个盲测结构族。模板化组合变体不代表真实投研中的开放式命题；固定随机种子也不能保证远程推理服务每次返回逐 token 一致的文本。离线复算归档原答应当严格一致，重新联网采样则不承诺逐字复现。
- **这份盲测集已经开封。** 正文和归档已经公开了具体题面与错例。如果后续根据这些错例调整了提示词、训练语料或超参数，就必须更换新的盲测集再宣称泛化改进。随包分发的内容不包含任何 API 凭证、远端权重或原始行情拷贝。

## 从第一篇到第二篇：把提问权交给 Agent

第一篇由人指定研究意图，裁判只问一件事：“模型写出的公式，是否忠实执行了这个意图？”到了[第二篇](https://github.com/Hansa-One/pytrio-feedback-rl)，我们将撤掉现成的因子描述，只给出行情时间边界、交易成本与尝试次数预算。Agent 必须自己提出第一个假设；拿到回测反馈后，还要自己决定是微调窗口期、彻底换一个选股机制，还是直接提交已有候选。

第二篇真正要检验的，不再是“它能不能连续写出几条合法公式”，而是**看到回测反馈之后，它能不能把下一次研究提案改得更好**——以及当一组尝试全部跑输基准时，怎样用 PyTRIO 从相对好坏中提取学习信号，完成从单轮公式翻译到多轮工具决策的跨越。
