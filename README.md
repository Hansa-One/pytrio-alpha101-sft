# 第一篇｜为自主挖掘因子打基础：用 PyTRIO 训练能写对公式的 27B Agent

我们希望 Agent 最终能自己提出因子、看回测、决定下一步试什么。但在让它选择**做哪个实验**之前，要先确认它能可靠地**做自己打算做的那个实验**。对一个靠公式调用回测工具的 Agent 来说，稳定输出可执行、语义正确的因子，是自主挖掘的必要前提，不是发现 Alpha 的充分条件。第一篇先把这项能力单独拿出来训练和检验：固定研究意图后，144 道未见组合题的一次交付正确率由 22.92% 升至 96.53%。

> **代码出处与消耗**
>
> - [v1.0.1 固定版本](https://github.com/Hansa-One/pytrio-alpha101-sft/tree/v1.0.1) · [训练代码](https://github.com/Hansa-One/pytrio-alpha101-sft/blob/v1.0.1/quant_tutorial/train_epoch.py) · [复现命令](start.md)。仓库本身就是完整案例，可独立复制运行。
> - 一次 LoRA 监督微调：**18 次优化器更新，64,407 个输入 token，4,224 个监督目标**。训练后开发集采样 16 次，输入 3,640、生成 460 token。正式盲测每模型 144 次，基座和 LoRA 各输入 31,476 token，分别生成 4,552 和 2,848 token。未取得货币结算账单，不用 token 数冒充费用。
> - [SwanLab 公开训练曲线](https://swanlab.cn/@pescn/pytrio-alpha101-sft/runs/wt6r2fb1) · [144 题盲测](https://swanlab.cn/@pescn/pytrio-alpha101-sft/runs/1j3508jm) · [三期回测](https://swanlab.cn/@pescn/pytrio-alpha101-sft/runs/8rlv8ffb)。这是原实验的指标镜像，保留原步号，不是重新训练或采样。需要原始时间戳与文件指纹时请查看[云端导出档案](curves/source.json)。

## 介绍

假设一位研究员对 Agent 说（取自本次盲测题面）：

> 今日的比较指标为开盘价相对于历史水平的倍数；历史水平取5个交易日前结束的3日均值。返回倍数的截面百分位名次。

这里由研究员提出想法，只是为了让“有没有把想法写对”有一个可以核对的答案。以后即使这个想法来自 Agent 自己，也要经过同一道关。

基座使用了 `rank(open / ts_mean(delay(close, 5), 3))`。它既在 JSON 外加了 Markdown 围栏，又悄悄把分母从开盘价换成了收盘价。LoRA 的完整原答是：

```json
{"expression":"rank(open/ts_mean(delay(open,5),3)-1)"}
```

`ts_mean(delay(open,5),3)` 在 t 日取 t−7、t−6、t−5 三天的开盘价。排名前给所有股票减去同一常数不改变次序或并列关系，所以多出的 `-1` 不影响本题答案。参考 [ID `6d50a5a73ef263c929df` 的配对判分](examples/blind-27b-base-e1/paired.jsonl)。**我们按实际数值而不是公式字符串判等。**

这个字段错误比格式错误更值得警惕：去掉围栏后，含 `close` 的公式依然能回测，工具甚至会返回一个精确的收益数字。但那是**另一个因子**的收益。如果 Agent 据此否定原假设，或者沿着这个分数继续修改，它就在用错误实验的反馈做研究决策。这正是为什么我们先测公式数值，而不直接用回测收益训练第一篇的模型。

本文按 [PyTRIO 官方 ReTool](https://docs.pytrio.com/examples/agentic-rl/retool) 的案例结构展开，但算法不同：本例有可验证的示范公式，使用 **SFT + assistant-only loss**；没有 PPO、反向传播收益奖励或任意 Python 工具。模型负责翻译，PyTRIO 执行远端更新，白名单解释器和数值裁判在本机运行。

## 实验配置

| 项目 | 参考运行 |
|---|---|
| 基座与环境 | `Qwen/Qwen3.8-27B`；Linux / Python 3.12.13；PyTRIO 0.2.9，Transformers 5.25.1，SwanLab 0.10.6 |
| 数据 | `alpha-intent-v1`；训练 288 条 / 12 个组合族；终评 144 条 / 另 6 族；16 道已公开开发题不作终评 |
| 更新 | LoRA rank 16，attention 与 MLP 开启，输出嵌入不训练；batch 16 × 18 步 = 一轮；固定样本顺序 |
| 优化器 | Adam，学习率 `1e-4`，β₁=0.9、β₂=0.95、eps=`1e-8`，权重衰减 0，梯度裁剪 1 |
| Checkpoint | 预先选定最后一步，同时保存 sampler 权重和完整 state；不按盲测成绩挑权重 |
| 采样与评分 | 关闭思考，seed 17、temperature 0.4、每题最多 384 个生成 token；一次作答，不补采 |

## 代码结构

```text
alpha101_sft/
├── start.md                     # 从安装、免费复算，到自有权重的付费训练与评测
├── prepare_tokenizer.py          # 固定魔搭版本；只下载并校验分词器文件
├── quant_tutorial/
│   ├── factors.py               # 类alpha101风格白名单、历史依赖、面板求值
│   ├── corpus.py                # 确定性生成语料、数据指纹和盲测数值裁判
│   ├── train_epoch.py           # 右移掩码、18 次更新、双端留档与 checkpoint
│   ├── semantic_exam.py         # 独立语义开发题与双层评分
│   ├── blind_sample.py          # 基座与指定训练目录的 LoRA 成对取首答
│   └── data.py / scoring.py / environment.py / base_rollout.py 等  # 扩展回测
├── corpora/alpha-intent-v1/      # train、blind、evaluator 与冻结清单
├── examples/                    # 训练与开发档案、两组盲测原答、三期回测轨迹
├── curves/                      # SwanLab 数值导出和来源说明
├── figures/                     # 随包的矢量插图，可离线查看
├── export_curves.py / plot_results.py
└── pyproject.toml / tests/
```

## 环境与数据

**免费复核路线**：按照 [start.md 第 1 节](start.md) 安装数值依赖，在没有模型账号的机器上也能复算。**重新训练路线**：另装 `.[train]`，运行 `python prepare_tokenizer.py`，并给进程注入 `PYTRIO_API_KEY`、`SWANLAB_API_KEY`、`SWANLAB_PROJ_NAME`。完整模型权重不需要、也不会随包分发；访问远端 checkpoint 受账户权限约束。

每条训练样本是 `system / user / assistant` 三段消息。system 只给语言规格，不给成品因子；user 写中文意图；assistant 只给单字段 JSON。公式允许 `open/close/volume/amount`、四则运算、`delay(x,n)`、`ts_mean(x,n)`、`ts_std_dev(x,n)` 与 `rank(x)`。`rank` 是**同日跨股票**的百分位排名，不是个股历史排名。`n` 是 1–252 的整数字面量。称作**类alpha101风格**，不是对 Alpha101 或任何终端语言的完整兼容承诺。

先按运算组合族分训练与终评，再改变字段、窗口和措辞。抹去字段名与数值常量后，两组的算子树结构交集为零；这不等于证明所有公式代数不等价。生成器用两个固定的 42 日 × 7 股合成面板（含缺值、并列、常量区间）将标签与独立 pandas 参照逐项核对。盲测只发题面和不透明 ID。训练只读训练文件和清单；这属于逻辑隔离，而不是对能看整个目录的人员做访问控制。

## 核心逻辑

### 1. 一次右移，只监督模型要交付的部分

[`train_epoch.prepare`](quant_tutorial/train_epoch.py) 分别编码禁用思考的 prompt、参考 JSON；在答案末尾加 EOS，得到 `target`。下面是构造 `Datum` 的关键步骤：

```python
ids = prompt + target
w = np.zeros(len(ids) - 1, dtype=np.float32)
w[len(prompt) - 1:] = 1
datum = trio.Datum(
    model_input=trio.ModelInput.from_ints(ids[:-1]),
    loss_fn_inputs={'target_tokens': np.asarray(ids[1:], dtype=np.int32), 'weights': w},
)
```

为什么不是从 `len(prompt)` 开始？prompt 最后一个位置预测的已经是第一个答案 token。把这个位置屏蔽会漏训 JSON 的开头。EOS 同样参与损失；前面的研究意图和规则不参与。后端调用 `auto_shift=False`，避免再次右移。

### 2. 每批一次反向、一次更新；成功才记作完成

[训练循环](quant_tutorial/train_epoch.py) 调用 `trainer.forward_backward(batch, loss_fn='cross_entropy', auto_shift=False).result()`，对有效监督位置的 logprob 求负均值，再调用 `trainer.optim_step(adam).result()`。本地分别记录“请求更新”和“确认更新”，SwanLab 同步记录步号、监督 token 数、loss 和优化器指标。建立训练客户端前先确认云端能读回预检指标；日志链路不通，不开始花费训练配额。

第 18 步调用 `save_weights_for_sampler` 与 `save_state`。[前者的路径](examples/alpha-sft-27b-e1-run/checkpoint.json)用于采样；后者保留完整训练状态。两者不能互换。

### 3. 成对采样与离线判分

[`blind_sample.py`](quant_tutorial/blind_sample.py) 的两个采样端共用同一份 prompt token；唯一的模型选择差异是是否传入训练后 sampler 路径。全部 288 份原答写盘后，[`corpus.score`](quant_tutorial/corpus.py) 才关联裁判答案。**严格指标**要求原答本身是只有 `expression` 的 JSON，公式能执行且两个面板上的数值均正确。**诊断指标**只允许去掉完整包住原答的一层 Markdown JSON 围栏，其余一律不改。不能把诊断结果算成工具的实际成功率。

## 运行训练与查看曲线

先预检：`python -m quant_tutorial.train_epoch --output work/sft-check`。它不创建远端客户端。确认模型、预算和步数后，才执行 `python -m quant_tutorial.train_epoch --output work/my-epoch1 --execute`。该命令另含 16 次开发评估；输出目录不得已存在。

![18 次更新的监督 token 平均负对数似然，纵轴为对数尺度](figures/training_loss.svg)

观察损失的**分母**：每步画的是本批次答案及 EOS 的平均负对数似然，不是对 prompt 的损失，也不是验证集准确率。首批约 0.612，末批约 0.000061，中间有回升。直接检查[SwanLab 导出的点](curves/training.csv)与[训练程序逐批日志](examples/alpha-sft-27b-e1-run/steps.jsonl)，不要根据一条下降曲线宣称泛化。

## 盲测评估

先用免费命令验收归档原答，再决定是否重新付费采样：

```sh
for arm in base lora; do
  python -m quant_tutorial.corpus score corpora/alpha-intent-v1 "examples/blind-27b-base-e1/$arm.jsonl"
done
```

![基座与 LoRA 在 144 题上的严格正确率和仅剥围栏后的数值正确率](figures/blind_strict_vs_strip_fence.svg)

**可直接使用的正确回答由 33 份增至 139 份，净增 106 份；仅剥围栏比较公式数值，净增 10 份。** 开发集上去围栏前后曾给出不同结论（严格 6→14，诊断 14→14，分母 16），所以在终评前固定了这两个指标，没有在看完答案后换标准。

错误不是均匀变化的：“相对于历史均值的倍数再排名”按数值由 9/24 增至 24/24；“今日与历史波动排名之差”由 24/24 退至 19/24。后一族有 5 个 LoRA 回答外层 JSON 合规，内部公式却不能编译。其余四族去围栏后均为 24/24。要查具体反例，按 ID 对照[基座原答](examples/blind-27b-base-e1/base.jsonl)、[LoRA 原答](examples/blind-27b-base-e1/lora.jsonl)和[配对报告](examples/blind-27b-base-e1/paired.jsonl)。

若用自己的 checkpoint，运行 `python -m quant_tutorial.blind_sample --training-run work/my-epoch1 --output work/my-blind`。**这是付费评测**，不是复算上述结果所必需的步骤。

## 应用演示（非训练目标）：公式可以进入回测，但不等于会挖 Alpha

把训练后的模型放回一个不同的任务：在 9 月可见窗口反复提因子，自己选一个交给 10–11 月持出窗口。固定三个秋季、同预算脚本与基座对照、30 股动态池、Top-5、每笔买卖 10 bp 假设成本。使用[魔搭日线](https://modelscope.cn/datasets/qusong0627/LightGBM_Alpha300)，收益按后复权开盘参考价计算；没有按股票收益做第二轮训练。

![三个秋季持出窗口中，基座、LoRA 和脚本的净主动收益（百分点）](figures/autumn_net_active.svg)

2023 年 LoRA 跑输同池基准；三窗平均虽高于基座，但低于脚本。这里验证的是公式可以进入研究流程，而不是模型已经学会选择有超额的假设。[完整公式与分年结果](examples/alpha-active-autumn/comparison.json) · [公开指标导出](curves/autumn.csv)。

## 训练时重点观察与复现边界

- **先问哪一层失败。** JSON 不合法、DSL 无法编译、可执行但数值错误是三类不同问题。看总体通过率时必须同时看仅剥围栏的数值指标及各运算组合族。
- **先确认跑的是同一次实验。** [清单](corpora/alpha-intent-v1/manifest.json)锁定训练文件和裁判源码；[训练配置](examples/alpha-sft-27b-e1-run/config.json)锁定分词器与版本；[云端核验](examples/alpha-sft-27b-e1-run/verification.json)对应 18 个更新。不要把未完成的预检当训练步，也不要从未知状态自动恢复整轮。
- **给结论划定范围。** 这里有一次训练、一个种子、六个终评组合族。模板变体不等于独立市场任务；固定 seed 也不保证远程服务答出逐 token 一致的原文。离线复算应该一致，重新采样不承诺一致。
- **盲测已开封。** 本文已经展示了终评题和错答。若据此改 prompt、训练集或 checkpoint，下一版须换终评集。默认离线包不含凭证、远程权重或可分发的原始行情。

## 从第一篇到第二篇：把提问权交给 Agent

第一篇由人固定意图，裁判问：“公式是否忠实地完成了这个实验？”第二篇将不再给待翻译的研究意图，只给行情边界、成本和尝试预算。Agent 要自己决定第一个假设；得到反馈后，还要决定是改窗口、换假设，还是提交已有候选。

第二篇要验证的不是“它能不能再输出六条公式”。在同样的六次回测预算下，一组可以看反馈后逐次修改；另一组先一次性提出六个候选，再从中选一个。两组都只在提交后打开独立持出窗口。这样才能检验**反馈是否改善了下一次提案**，而不是把第一篇已经测过的公式编写能力，或某一次正收益，误当成自主研究能力。
