# 快速开始：从当前目录独立运行

`alpha101_sft/` 是一个自包含目录，可单独复制到任意位置运行，请直接以它为工作目录，无需依赖上级工程。参考运行环境为 Linux 与 Python 3.12（实测版本 3.12.13）。**第 1–2 节不调用远程模型服务，也不需要 API 密钥；第 3–5 节带有远程训练或采样的命令会产生计费调用。** 请勿将 `.env` 密钥文件、下载的原始行情或模型权重打入分发包。

## 1. 安装依赖、离线复算与重绘图表

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]' 'numpy==2.5.5' 'pandas==2.3.3' 'pyarrow==26.0.1'
python -m pytest -q
for arm in base lora; do
  python -m quant_tutorial.corpus score corpora/alpha-intent-v1 "examples/blind-27b-base-e1/$arm.jsonl"
done
python plot_results.py
```

首次安装 Python 依赖需要联网；**安装完成后**，全部单元测试、盲测判分与图表重绘均可离线执行。两条判分命令输出的 JSON 中，`all.strict_correct_values` 应依次为 `33` 和 `139`，`all.body_correct_values` 应依次为 `129` 和 `139`。重绘的矢量图直接写入 `figures/`——绘图所需数据均已随包保存在 `curves/` 和 `examples/` 下，无需登录 SwanLab。

如需验证冻结语料能否由生成器确定性重建，请指定一个尚不存在的输出目录运行：

```sh
python -m quant_tutorial.corpus build work/rebuilt-alpha-intent-v1
diff -qr corpora/alpha-intent-v1 work/rebuilt-alpha-intent-v1
```

预期 `diff` 无任何差异输出。离线判分器会校验语料文件和裁判源码的 SHA-256 指纹，请勿对这几个文件执行代码格式化或就地改写后再运行评分。注意：盲测集的 144 道题是由 6 个未见算子组合族展开的模板变体，不应解读为 144 个彼此独立的投研任务。

## 2. 准备 27B 分词器与本地训练预检（不创建训练客户端）

```sh
python -m pip install -e '.[train]'
python prepare_tokenizer.py
python -m quant_tutorial.train_epoch --output work/sft-check
```

`prepare_tokenizer.py` 会从魔搭社区的固定版本下载 4 个配置与分词器文件，并逐一核对 SHA-256，不会下载 27B 模型权重。随后的预检命令应在本地输出 `Qwen/Qwen3.8-27B`、18 个更新步、64,407 个输入 token 与 4,224 个监督目标。参考环境锁定的核心版本为 `pytrio==0.2.9`、`transformers==5.25.1`、`swanlab==0.10.6`。若继续执行下一节的真实训练，你的 PyTRIO 账户需具备该模型权限与可用额度。

## 3. 运行一轮训练与开发集评估（可选，计费）

请通过密钥管理工具向当前进程注入 `PYTRIO_API_KEY`、`SWANLAB_API_KEY` 和 `SWANLAB_PROJ_NAME`，切勿将明文密钥写入命令行、配置文件或教程目录。确认账户与预算后执行：

```sh
python -m quant_tutorial.train_epoch --output work/my-epoch1 --execute
```

该命令将 288 条训练样本按固定顺序遍历一遍（共 18 次优化器更新），在最后一步同时保存推理用 sampler 权重和完整训练 state，随后在 16 道公开开发题上采样评估。开发集基线直接复用随包归档的基座回答，整个训练阶段不会读取盲测集。注意：脚本在启动远端训练前会先向 SwanLab 写入一条预检指标并验证可读回；若在线日志链路不通，脚本会立即中止，不会创建计费训练客户端。`--output` 必须指向新目录；若运行中途异常中断，请先核查目录下的 `events.jsonl`、`steps.jsonl`、`failure.json` 及云端状态，**不要盲目整轮重跑**。

## 4. 用自有权重采样盲测集（可选，计费）

```sh
python -m quant_tutorial.blind_sample --training-run work/my-epoch1 --output work/my-blind
for arm in base lora; do
  python -m quant_tutorial.corpus score corpora/alpha-intent-v1 "work/my-blind/$arm.jsonl"
done
```

这一步会发起 288 次远程推理（基座与你训练出的第 18 步 LoRA 各 144 次，每题最多生成 384 个 token）。采样脚本从 `--training-run` 目录下的 `checkpoint.json` 读取你自己的 sampler URI，不会回退到作者的私有权重。由于本文已公开部分盲测题与错例分析，若你在参考这些信息后修改了提示词或训练配置，请勿再用同一份盲测集宣称新的泛化收益。**如果只想核验正文报告的数据，直接运行第 1 节即可，无需执行本节。**

## 5. 三个秋季窗口的历史回测演示（可选）

下面两组命令先在本地按需下载魔搭社区日线行情的对应日期分区，重建三个年份的市场面板并运行同预算规则脚本基线（原始行情缓存在本地 `work/` 目录，不随仓库分发）：

```sh
for y in 2022 2023 2024; do
  quant-tutorial prepare --cache work/market-cache --output "work/market-$y" --start "$y-08-01" --end "$y-12-07" --workers 6
  quant-tutorial baseline --market "work/market-$y/market.parquet" --feedback "$y-09-01" "$y-09-30" --judge "$y-10-01" "$y-11-30" --seed 17 --pool-size 30 --top-k 5 --cost-bps 10 --output "work/autumn-$y/script"
done
```

接着可以用第 3 节生成的自有 sampler 权重运行**付费多轮推理**（仅推理，不更新参数）。每个年份分别采样基座与 LoRA 各一条轨迹，每条轨迹最多 6 次因子评估加 1 次最终提交；脚本会自动校验 `config.json` 中的行情 manifest 哈希是否与本地刚生成的面板一致：

```sh
sampler=$(python -c 'import json; print(json.load(open("work/my-epoch1/checkpoint.json"))["sampler"])')
for y in 2022 2023 2024; do
  python -m quant_tutorial.base_rollout --market "work/market-$y/market.parquet" --tokenizer work/qwen38-27b-tokenizer --config "work/autumn-$y/script/config.json" --output "work/autumn-$y/base"
  python -m quant_tutorial.base_rollout --market "work/market-$y/market.parquet" --tokenizer work/qwen38-27b-tokenizer --config "work/autumn-$y/script/config.json" --output "work/autumn-$y/lora" --model-path "$sampler"
done
```

原实验在三个年份的完整交互轨迹、反馈明细、行情 manifest 与裁判报告均已归档在 [examples/alpha-active-autumn/](examples/alpha-active-autumn/)。请注意区分“离线复算归档记录”与“重新调用远程模型”：即使固定随机种子，远端推理服务也不保证每次返回逐 token 完全一致的文本。

## 6. 核对 SwanLab 曲线导出档案（可选，只读云端）

[curves/source.json](curves/source.json) 完整记录了公开实验的 run ID、原始指标键名、时间戳单位、导出时间与各文件哈希。其中训练曲线表共 18 行（对应 18 次优化器更新，每行 11 项指标），配套 JSONL 保留了全部 198 个带时间戳的原始数据点；[dev.csv](curves/dev.csv)、[blind.csv](curves/blind.csv) 与 [autumn.csv](curves/autumn.csv) 则记录各评测阶段的云端汇总标量，没有把单点评测成绩伪造或插值成逐步曲线。

安装第 2 节的依赖并注入具备读取权限的 `SWANLAB_API_KEY` 后，可运行 `python export_curves.py --output work/curves-readback` 重新从云端拉取核对。该脚本只读取参考运行，不会创建新实验；请输出到新目录以免覆盖随包快照。日常重绘插图只需运行 `python plot_results.py`，它直接读取本地冻结的 CSV 与评测报告，不需要云端凭证。
