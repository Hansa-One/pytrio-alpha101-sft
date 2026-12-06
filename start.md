# 快速开始：从这个目录运行

`alpha101_sft/` 可以单独复制。请以它为工作目录，不从上级工程导入任何模块。环境：Linux、Python 3.12（参考运行 3.12.13）。**第 1 节不使用密钥或模型服务；第 3、4、5 节中标为远程的命令会计费。** 不要把 `.env`、原始行情或权重放进分发包。

## 1. 安装、离线复算、重绘插图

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

第一次安装依赖需要网络；**安装后**复算与绘图可离线完成。输出 JSON 的 `all.strict_correct_values` 依次是 33 和 139，`all.body_correct_values` 是 129 和 139。图像写入 `figures/`。`curves/` 下的数据已随包发布，重绘不是截图，也不需要登录 SwanLab。

要检查冻结数据能否重建，选一个不存在的输出目录：

```sh
python -m quant_tutorial.corpus build work/rebuilt-alpha-intent-v1
diff -qr corpora/alpha-intent-v1 work/rebuilt-alpha-intent-v1
```

无差异是预期结果。归档评分器会检查数据和裁判源码的指纹；不要就地格式化或改写这几个文件再评分。现代模板化的 144 题只涵盖六种持出结构，不是 144 个独立任务族。

## 2. 27B 分词器和训练预检（不建训练客户端）

```sh
python -m pip install -e '.[train]'
python prepare_tokenizer.py
python -m quant_tutorial.train_epoch --output work/sft-check
```

准备器从魔搭固定 revision 下载四个配置/分词器文件，逐一核对 SHA-256，不下载 27B 模型权重。预检应报告 `Qwen/Qwen3.8-27B`、18 步、64,407 个输入 token、4,224 个监督目标。项目实际使用 `pytrio==0.2.9`、`transformers==5.25.1`、`swanlab==0.10.6`。运行自己的实验需要账户有对应模型和额度。

## 3. 一轮训练与开发评估（可选，计费）

由 secret 管理注入 `PYTRIO_API_KEY`、`SWANLAB_API_KEY`、`SWANLAB_PROJ_NAME`。这些是脚本读取的环境变量，不要把真实值放进命令、配置或教程。核准预算后才执行：

```sh
python -m quant_tutorial.train_epoch --output work/my-epoch1 --execute
```

288 条各一次；18 次更新；保存最后一步的 sampler 和完整训练 state，然后评估 16 道公开开发题。开发对照使用包内原始基座响应，训练过程不读盲测。训练脚本要求 SwanLab **在线预检读回成功**；不能在线记录则不创建训练客户端。`--output` 必须是新目录；若中断，先检查 `events.jsonl`、`steps.jsonl`、`failure.json` 和云端状态，**不要直接重跑整轮**。

## 4. 采集自己的冻结盲测（可选，计费）

```sh
python -m quant_tutorial.blind_sample --training-run work/my-epoch1 --output work/my-blind
for arm in base lora; do
  python -m quant_tutorial.corpus score corpora/alpha-intent-v1 "work/my-blind/$arm.jsonl"
done
```

这次会发起 288 次采样，base 和你第 18 步的 LoRA 各 144 次，每次最多生成 384 token。程序从指定的 `--training-run/checkpoint.json` 读取你的 sampler 路径，没有默认使用作者的私有权重。已公开题目不能在后续调参后再用于宣称新盲测增益。**只想复核原文成绩时不要运行这一节，使用第 1 节即可。**

## 5. 历史应用验证（可选）

下列示例在三个预定窗口重建魔搭日线面板与脚本对照。只下载各日期范围所需分区，数据近源缓存，不分发现成原始行情：

```sh
for y in 2022 2023 2024; do
  quant-tutorial prepare --cache work/market-cache --output "work/market-$y" --start "$y-08-01" --end "$y-12-07" --workers 6
  quant-tutorial baseline --market "work/market-$y/market.parquet" --feedback "$y-09-01" "$y-09-30" --judge "$y-10-01" "$y-11-30" --seed 17 --pool-size 30 --top-k 5 --cost-bps 10 --output "work/autumn-$y/script"
done
```

以下是另一次**付费推理**，不训练。使用第 3 节自己的 sampler 权重；每个年份分别跑基座和 LoRA，每条轨迹至多 6 次评估加一次提交。`config.json` 中的 manifest 哈希必须匹配刚准备的行情：

```sh
sampler=$(python -c 'import json; print(json.load(open("work/my-epoch1/checkpoint.json"))["sampler"])')
for y in 2022 2023 2024; do
  python -m quant_tutorial.base_rollout --market "work/market-$y/market.parquet" --tokenizer work/qwen38-27b-tokenizer --config "work/autumn-$y/script/config.json" --output "work/autumn-$y/base"
  python -m quant_tutorial.base_rollout --market "work/market-$y/market.parquet" --tokenizer work/qwen38-27b-tokenizer --config "work/autumn-$y/script/config.json" --output "work/autumn-$y/lora" --model-path "$sampler"
done
```

原实验的逐年提交、反馈、市场 manifest、裁判报告均在 [examples/alpha-active-autumn/](examples/alpha-active-autumn/)。固定种子不是远程推理逐 token 重现的保证；请区分“复算归档原答”和“重新运行模型”。

## 6. 复核曲线来源（可选，只读 SwanLab）

[来源清单](curves/source.json)记录了 run ID、原始指标名、时间戳单位、读取时间与文件哈希。训练表的 18 行对应完整 18 个更新，每行 11 个指标；JSONL 保留 198 个有时间戳的原始数值点。另附 [dev](curves/dev.csv)、[blind](curves/blind.csv)、[autumn](curves/autumn.csv) 的云端聚合标量，不把单点开发/终评成绩插值成逐步曲线。

安装第 2 节依赖、注入有读权限的 `SWANLAB_API_KEY` 后，可执行 `python export_curves.py --output work/curves-readback`。该命令只读参考运行，不创建实验；用新目录避免改动随包快照。`python plot_results.py` 从冻结 CSV 和本地评测报告画图，无需云端凭证。
