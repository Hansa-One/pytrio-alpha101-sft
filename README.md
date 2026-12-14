# 第一篇｜27B 交了 144 份答卷，只有 33 份能直接用。先别急着微调

[总集篇：从写公式到自主优化因子](https://github.com/Hansa-One/pytrio-factor-agent/blob/main/COMPLETE_TUTORIAL.md) · **第一篇：写对公式** · [第二篇：根据回测修改](https://github.com/Hansa-One/pytrio-feedback-rl#readme) · [第三篇：判断是否换式](https://github.com/Hansa-One/pytrio-factor-agent/blob/main/PART_3_REVISION_TRAIN.md)

给你一个有点离谱的开局：我们请 27B 做了 144 道因子题，能直接拿来用的只有 33 份。

按理说，下一步该上 PyTRIO 训练了。可我们只写了个去掉 Markdown 代码围栏的处理，**一个模型参数都没动，就多救回来 96 份答案。**

那还训什么？

来看一道去掉围栏也救不回来的题。先读研究员的要求，再看模型交的公式。你能找出写错的那个单词吗？

> 今日的比较指标为开盘价相对于历史水平的倍数；历史水平取5个交易日前结束的3日均值。返回倍数的截面百分位名次。

```text
rank(open / ts_mean(delay(close, 5), 3))
```

找到了吗？分母里的 `close`。你问的是开盘价和过去几天的开盘价比，模型悄悄拿了收盘价来比。最麻烦的是，这条公式跑起来一点毛病也没有。你可能花了一个下午分析收益曲线，才想起来看一眼分母。

这道题来自 144 道盲测题，ID 为 `6d50a5a73ef263c929df`。上面是从基座原答里取出的公式。用 PyTRIO 做完一轮 LoRA 监督微调后，同一题的完整回答变成了：

```json
{"expression":"rank(open/ts_mean(delay(open,5),3)-1)"}
```

在交易日 `t`，分母取 `t−7`、`t−6`、`t−5` 三天的开盘价均值。多出的 `-1` 呢？所有股票的倍数都减去同一个数，再做截面排名，名次不变。按字符串判分会错杀这条答案；只看能不能编译，又会放过前一条。

所以我们给每份答卷打两次分。一次原封不动交给工具，一次允许拆掉最外层的代码围栏。两次都要真正执行公式，连哪一天、哪只股票应该缺值也得对上。

**你可以先把这两次分都打完，再决定值不值得训。** 我们把基座和微调后的 288 份原答都留了下来，下面这一步用自己的电脑就能跑，模型调用费为零。

## 1. 先当一回阅卷老师

在本仓库根目录运行。如果你下载的是总集篇复现包，先进入 `reproduce/alpha101_sft/`。参考环境为 Linux、Python 3.12。第一次安装依赖需要联网，判分在本地完成。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]' 'numpy==2.5.5' 'pandas==2.3.3' 'pyarrow==26.0.1'
for arm in base lora; do
  python -m quant_tutorial.corpus score corpora/alpha-intent-v1 "examples/blind-27b-base-e1/$arm.jsonl"
done
```

两份输出里都看 `all`。`strict_correct_values` 要求原答是只有 `expression` 的 JSON，公式可执行且通过数值检验。`body_correct_values` 只多做一件事：如果整份回答包在一层 Markdown 代码围栏里，去掉围栏再判。字段、窗口、括号，一个都不帮模型改。

![同一批 144 题上，严格判分和去围栏后判分的差别](figures/blind_strict_vs_strip_fence.svg)

- **直接调用工具**：33/144 → 139/144，正确率由 22.92% 升至 96.53%。
- **允许去掉围栏**：129/144 → 139/144，净增 10 题。基座有 96 份本来数值正确的回答，被外面的围栏挡住了。

看到这里，如果你手上的问题也只是多了三枚反引号，写几行解析代码就好。真正让我想试试后训练的是剩下那 15 道题：**明明每个单词都认识，模型为什么总把几个简单运算拼错？**

[基座原答](examples/blind-27b-base-e1/base.jsonl) · [LoRA 原答](examples/blind-27b-base-e1/lora.jsonl) · [逐题判分](examples/blind-27b-base-e1/paired.jsonl) · [SwanLab 盲测](https://swanlab.cn/@pescn/pytrio-alpha101-sft/runs/1j3508jm)

## 2. 别让模型靠把「五天」换成「十天」过关

假如训练题要求计算五日均量，测试题只把五日改成十日，模型照着填数字就能得分。我们先把公式按运算结构分族，再改变字段、窗口和中文措辞。训练集包含 12 族、288 条，终评集另取 6 族、144 条。去掉字段名和数值常量后，两组的算子树没有交集。这个检查能排除换数字复用模板，不能证明任意两式在代数上都不等价。

每条训练样本有三段消息。`system` 规定语言和输出格式，不给成品因子；`user` 写研究意图；`assistant` 只交公式 JSON。这里的“类 Alpha101 风格”指下面这组受限表达式：

| 写法 | 在本例里的含义 |
|---|---|
| `open`、`close`、`volume`、`amount` | 开盘价、收盘价、成交量、成交额 |
| `delay(x,n)` | 取同一只股票向前 `n` 个交易日的值 |
| `ts_mean(x,n)`、`ts_std_dev(x,n)` | 沿时间轴计算滚动均值、标准差 |
| `rank(x)` | 固定同一天，比较不同股票的百分位名次 |
| `+ - * /`、括号、常量 | 组合表达式；窗口 `n` 必须是 1–252 的整数字面量 |

[解释器](quant_tutorial/factors.py)只执行允许的运算，不执行任意 Python。[语料生成器与数值裁判](quant_tutorial/corpus.py)用两个固定的 42 日 × 7 股合成面板，覆盖缺值、并列和常量区间。参考结果用独立的 pandas 计算核对。模型盲测时只拿到题面和不透明 ID，全部 288 份原答保存后才关联答案。

到这里，一根真实的 A 股 K 线都没用上。我们故意把股价这件事做得很简单：让 `open` 和 `close` 在测试面板上产生不同的排名，开篇那道错题就藏不住。要是用赚钱多少判分，写错的公式碰巧赚得更多，反倒要给它加分。

## 3. 把答案教给 27B，第一步就容易错一格

![将提示与答案错开一位，最后一个提示位置预测答案的第一个 token](figures/sft_flow.svg)

训练目标很窄：读懂提示后输出正确的 JSON。我们把提示和答案拼在一起，给提示部分的预测位置置零权重。下面是 [`train_epoch.py`](quant_tutorial/train_epoch.py) 里的关键逻辑，`target` 包含答案末尾的 EOS：

```python
ids = prompt + target
w = np.zeros(len(ids) - 1, dtype=np.float32)
w[len(prompt) - 1:] = 1
datum = trio.Datum(
    model_input=trio.ModelInput.from_ints(ids[:-1]),
    loss_fn_inputs={'target_tokens': np.asarray(ids[1:], dtype=np.int32), 'weights': w},
)
```

最容易写错的是 `len(prompt) - 1`。假设提示有 100 个 token，下标 99 的位置就在预测答案的第一个 token。从 100 开始计损失，就漏掉了 JSON 的开头。这里已经错开一位，调用 `forward_backward` 时用 `auto_shift=False`，别再移一次。

| 设置 | 这次运行的值 |
|---|---|
| 模型 | `Qwen/Qwen3.8-27B`；LoRA rank 16，训练 attention 和 MLP，冻结输出嵌入 |
| 批次 | 固定顺序，288 条 ÷ 每批 16 条 = 18 次更新 |
| 优化器 | Adam，学习率 `1e-4`，β₁=0.9、β₂=0.95、eps=`1e-8`，权重衰减 0，梯度裁剪 1 |
| 训练目标 | `cross_entropy`，64,407 个输入 token 中有 4,224 个监督位置 |
| 评测 | 固定第 18 步；关闭思考，seed 17、temperature 0.4、最多生成 384 个 token，每题一次 |
| 环境 | Python 3.12.13、PyTRIO 0.2.9、Transformers 5.25.1、SwanLab 0.10.6 |

### 先预检，再决定是否训练

要让 27B 学会写公式，你不必先去租一台 GPU 服务器。我们用 PyTRIO 的弹性训练 API，样本在本地整理，模型在远端更新。先在本地看看这一轮要处理多少 token。

沿用第 1 节的虚拟环境。以下命令只准备分词器和训练数据，不创建远端训练客户端。对照上表检查批数、输入量、监督位置。

```sh
python -m pip install -e '.[train]'
python prepare_tokenizer.py
python -m quant_tutorial.train_epoch --output work/sft-check
```

预检结束后，找一下 `input_tokens`。我们这批 288 条样本分成 18 步，合计 64,407 个输入 token。按 [PyTRIO 价目表](https://pytrio.com/home/pricing)里 Qwen3.8-27B 的 `TRAIN/M Token` 单价，可以先给自己算笔账：

```text
64,407 ÷ 1,000,000 × 18.53 元 ≈ 1.19 元
```

这是单算训练的估价。接下来这条命令还会自动让模型答 16 道开发题，合起来约 **1.22 元**。训练量按 64,407 个输入位置估算，别只算有监督的 4,224 个位置。

按 [PyTRIO 公开标价](https://pytrio.com/home/pricing)和归档用量估算，第一篇约 1.22 元，第二篇约 0.07 元，第三篇新版约 0.53 元，**三篇主线约 1.82 元**。再加第一篇双模型盲测、第二篇四种子配对评测及第三篇扩展评测，合计约 **2.30 元**。非实扣账单，不包括旧版训练和额外试跑。[看费用明细](https://github.com/Hansa-One/pytrio-factor-agent/blob/main/COMPLETE_TUTORIAL.md#三篇一起跑怎么算钱)

**准备好就可以开训了。** 接下来这条命令会训练 18 步，并在训练后额外采样 16 次做开发评估，训练和采样都计费。通过环境注入 `PYTRIO_API_KEY`、`SWANLAB_API_KEY`、`SWANLAB_PROJ_NAME`，输出目录必须尚不存在。

```sh
python -m quant_tutorial.train_epoch --output work/my-epoch1 --execute
```

训练器先验证 SwanLab 指标能写入并读回，再创建训练客户端。每批调用一次 `forward_backward` 和一次 `optim_step`。如果中断，先看 `events.jsonl` 里最后一次更新有没有收到确认，别直接重跑整轮。

![18 批答案及结束符的平均负对数似然，纵轴为对数尺度](figures/training_loss.svg)

首批损失约 0.612，末批约 0.000061。各批题目不同，曲线也有回升。这条线告诉你模型对训练答案给了多高的概率；换一个没见过的运算结构还能不能写对，要看第 1 节的终评。

第 18 步保存两份产物。`checkpoint.json` 的 `sampler` 用于推理，`state` 用于第二篇继续训练。两者不能互换。用自己的权重重做盲测另需 288 次付费采样，命令见[复现指南](start.md)。

[训练曲线](https://swanlab.cn/@pescn/pytrio-alpha101-sft/runs/wt6r2fb1) · [逐批日志](examples/alpha-sft-27b-e1-run/steps.jsonl) · [训练配置](examples/alpha-sft-27b-e1-run/config.json) · [云端核验](examples/alpha-sft-27b-e1-run/verification.json) · [固定代码版本](https://github.com/Hansa-One/pytrio-alpha101-sft/tree/v1.1.0)

## 4. 只剩五道错题了。猜猜它们有什么共同点？

![每族 24 题，均值排名多答对 15 题，波动排名差少答对 5 题](figures/family_scores.svg)

五个错误全出在同一族：“今日与历史波动排名之差”。看 `08df439e399779ee8f70`，这是微调后的完整回答：

```json
{"expression":"rank(ts_std_dev(amount,3))-rank(delay(volume,5)?"}
```

JSON 完全合法，内部的问号和未闭合括号却让公式无法编译。只检查 JSON，这题就会被误判为成功。

去掉围栏后，开篇那类“相对历史均值的倍数再排名”从 9/24 提升到 24/24，波动排名差却从 24/24 降到 19/24，另外四族均为 24/24。总分净增 10 题，具体是**一族多答对 15 题，另一族少答对 5 题**。如果下一轮要补样本，我会先处理嵌套的波动率表达式，再另留一组新题。本文已经公开这些错例，调过模型后再考原题就不能称为新盲测。

图表复算：在本篇目录运行 `python3 plot_results.py` 可重绘训练曲线、盲测总分和秋季回测图。监督位置图和分族成绩图在[总集篇复现包](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest)的根目录用 `python3 plot_series.py` 重绘。

## 5. 答对 139 题的模型，拿去选股会怎样？

我们把同一份 SFT 权重放进三个秋季窗口，让它自己提案。9 月能看回测反馈，提交后才计算 10–11 月的成绩。每周从 30 只股票里选 5 只，买卖各按成交额扣 10 bp。行情取自[魔搭日线](https://modelscope.cn/datasets/qusong0627/LightGBM_Alpha300)，以后复权开盘价作参考。

![三个秋季持出期内，基座、LoRA 和脚本相对同池等权的净超额](figures/autumn_net_active.svg)

2023 年，模型输给了同池等权。三个秋季算下来，它赢了没微调的自己，却没赢过同样预算的一段脚本。

回头看，这个结果不奇怪。过去 288 条训练题，每道题里都有人告诉它要研究什么。现在题面只剩一句「你自己试试」，连我们最擅长的那套标准答案也没了。

[第二篇](https://github.com/Hansa-One/pytrio-feedback-rl#readme)给模型最多三次回测机会。它先按放量排名，看到负反馈后，自己给公式加了一项价格反转。要看这条放量因子后来在哪些窗口被换掉、哪一次被保留，直接读[总集篇](https://github.com/Hansa-One/pytrio-factor-agent/blob/main/COMPLETE_TUTORIAL.md)。

<details>
<summary>归档与用量：核对数据来源、采样规模和公开曲线</summary>

- [语料与裁判指纹](corpora/alpha-intent-v1/manifest.json) · [SwanLab 导出来源](curves/source.json) · [训练数值](curves/training.csv)。公开实验按原步号同步，没有重新训练。
- 训练后另做 16 次开发采样，输入 3,640、生成 460 个 token。正式盲测每模型各 144 次，输入各 31,476 个 token，基座与 LoRA 分别生成 4,552 和 2,848 个 token。没有货币账单，不能把 token 数当作费用。
- [三窗公式与成绩](examples/alpha-active-autumn/comparison.json) · [SwanLab 三期回测](https://swanlab.cn/@pescn/pytrio-alpha101-sft/runs/8rlv8ffb) · [回测指标导出](curves/autumn.csv)。固定种子不能保证远端逐字重现；第 1 节用原答复算，才适合核对本文数字。

</details>
