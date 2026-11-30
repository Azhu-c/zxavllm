# Azure2024 Conversation：第二段 10,000 条真机压测包

本包对应 CPU 模拟的 **confirmation 段**：微软 Azure2024 Conversation trace 中，按原文件顺序、筛选 `GeneratedTokens > 1000` 后，第 **10,001–20,000** 个请求。保留全部长度配对和顺序。

Azure 没有公开原始 prompt 文本。本包用新构造的确定性文本，匹配原始输入长度，并要求模型生成对应的输出长度。它用于长度负载回放，不用于回答质量评估。CPU 模拟中该段的准入选择效果不代表真实硬件性能收益。

| 项目 | 数值 |
|---|---:|
| 请求数 | 10,000 |
| 平均完整 chat 输入 | 4667.4734 tokens |
| 平均输出 | 1057.5954 tokens |
| 完整 chat 输入范围 | 643–7999 tokens |
| 输出范围 | 1001–1200 tokens |
| 最大输入＋输出 | 9023 tokens |
| 全部输入 / 输出总量 | 46,674,734 / 10,575,954 tokens |
| 原始 CSV 源行范围 | 3,363,567–8,605,900（非连续） |

有序长度 SHA-256：`a56448cdc821ed601c37b8369c2d2d713101e98edaa0de00c450dcfd916fc2d5`。计算方式为全部输入长度、再全部输出长度，均为 little-endian int64。

## 在公司服务器使用

先进入已经安装 vLLM/vLLM-Ascend 的运行环境，拉取 `newvllm` 分支。本包不会启动、停止或修改已有服务。

```bash
git pull origin newvllm
cd datasets/azure2024-conversation-confirmation
tar -xzf azure2024_conversation_confirmation_10000.tar.gz
sha256sum -c SHA256SUMS
```

解压后的可用数据：

```text
data/azure2024_conversation_confirmation_10000_qwen3_chat.jsonl
```

每行只有两个字段，格式示意如下（示意文本长度不对应实际样本）：

```json
{"prompt":"...user text...","output_tokens":1024}
```

预生成包使用 **Qwen/Qwen3-30B-A3B-Instruct-2507** 的固定版本 tokenizer。它是 raw user 文本；服务端套用一次 chat template 后，完整输入 token 数才等于表中的原 trace 长度。请设置实际服务模型名称、tokenizer 目录和 proxy 地址：

```bash
export TOKENIZER_PATH=/path/to/Qwen3-30B-A3B-Instruct-2507
export BENCHMARK_MODEL=qwen3_30B
export HOST_IP=127.0.0.1
export PROXY_PORT=8080

# 先检查服务端所用 tokenizer 文件与预生成数据是否一致。
python3 prepare.py --check --tokenizer-dir "$TOKENIZER_PATH"

# 仅打印完整命令，不访问服务。
DRY_RUN=1 bash run_benchmark.sh

# 16 条、低并发，检查链路及实际 token 长度。
NUM_PROMPTS=16 MAX_CONCURRENCY=16 MODE=smoke bash run_benchmark.sh

# 完整 1 万条，持续供给。
NUM_PROMPTS=10000 MAX_CONCURRENCY=1632 REQUEST_RATE=inf MODE=baseline bash run_benchmark.sh
```

`MODE` **只标记结果目录，不切换算法**。对比另一算法时，先按自己的部署方式切换 proxy/decode 配置，再用相同参数执行，例如 `MODE=dyntralb bash run_benchmark.sh`。保持模型、KV dtype/预算、TP/DP/EP、服务端 `max-num-seqs`、输出长度与客户端负载一致。

结果在 `results/<MODE>/`，包括原始 benchmark JSON、逐条长度核对、日志、精确命令、数据元信息和 vLLM 版本。默认发送到已有 `/v1/chat/completions` 服务。脚本使用 `vllm bench serve`，已核对上游 vLLM **v0.27.0** 的 CustomDataset、chat backend 与 CLI；运行时还会检查关键选项是否存在。

## 如果服务器模型不是 Instruct-2507

如果实际是 `Qwen3-30B-A3B` 原版、Thinking 模式或其它 tokenizer，直接校验可能失败。这时用服务器实际模型目录重新生成，长度和顺序保持相同：

```bash
export TOKENIZER_PATH=/path/to/actual/Qwen3-30B-A3B
python3 prepare.py --tokenizer-dir "$TOKENIZER_PATH"
python3 prepare.py --check --tokenizer-dir "$TOKENIZER_PATH"
```

如需禁用原版 Qwen3 的 thinking：

```bash
python3 prepare.py --tokenizer-dir "$TOKENIZER_PATH" \
  --chat-template-kwargs '{"enable_thinking":false}'
```

生成元信息记录此设置，`run_benchmark.sh` 自动通过请求的 `chat_template_kwargs` 传给服务端。服务端若另外指定了 chat template、system prompt 或默认模板参数，应保持生成与服务渲染一致，并检查跑后的 token 数。转换只读本地 tokenizer，不下载模型权重；在 vLLM 环境中使用已有的 `transformers`，或安装 `tokenizers`、`jinja2` 后用 `--renderer jinja`。

重新生成会替换 `data/` 下的 JSONL 和其 metadata，不改动 `lengths.jsonl`。随包 `SHA256SUMS` 对应预生成版本；使用新 tokenizer 后，应以新 metadata 中的 JSONL 哈希和 `prepare.py --check` 为准。

## 负载和长度设置

- **客户端并发 1632 是整个 proxy 的在途请求上限**，取自模拟的 `8×128 + 608` 供给规模；它不等于每个 decode rank 的 `max-num-seqs=128`。仅给全局 128 并发可能无法让 8 个 decode rank 持续有候选。1632 不是已测得的最优真机参数，可用 `MAX_CONCURRENCY` 修改。
- `REQUEST_RATE=inf` 是饱和回放。`lengths.jsonl` 保留 Azure 时间戳，但此脚本不复现约 27 小时的原始到达间隔。
- 服务端至少允许 **9023 tokens 上下文**、单请求输出 **1200 tokens**。PD prefill/decode 使用相同 tokenizer/template；KV 预算应从实际服务的可用 blocks 确认。客户端脚本不强制设定 40GiB 显存预算。
- 固定 `--custom-output-len -1` 使用逐条输出长度；`--disable-shuffle` 保留顺序；`--ignore-eos` 避免提前结束；`--skip-chat-template` 避免客户端先套模板后又作为 user 文本送入 chat 服务。
- 唯一的十六进制前缀和 “Continue writing” 是本次生成文本的一部分，不是 Azure 原文。前缀使首个 16-token 片段各不相同，减少跨请求共享前缀缓存；它们不改变原 trace 的长度配对。
- 标准 vLLM benchmark 会先做单条连接测试，正式统计仍是 `NUM_PROMPTS` 条。对比多个模式时，应保持同样预热方式。

脚本默认在结束时运行 `check_results.py`，要求请求完成数、逐条输入及输出长度全部匹配。检查失败时保留结果并返回非零；不要把失败/提前终止的运行与完整 trace 混作一组。也可独立核对：

```bash
python3 check_results.py results/baseline/<timestamp>_baseline.json --num-prompts 10000
```

`--save-detailed` 必须保留。vLLM v0.27.0 的 chat 客户端优先从 SSE `usage` 更新实际输入/输出计数；proxy 应透传 `usage.prompt_tokens` 与 `usage.completion_tokens`。如果没有 usage，输入统计可能仅为 raw user 文本长度，比完整 chat 少模板开销，脚本会报出差值。

## 文件与校验范围

- `azure2024_conversation_confirmation_10000.tar.gz`：预生成 JSONL、metadata、固定版本 tokenizer（无权重）。
- `lengths.jsonl`：与 CPU confirmation 输入逐字节相同的长度、源行、时间记录。
- `source.json`：数据 URL、筛选规则、两个 cohort 的统计及哈希，当前压测包只选 confirmation 段。
- `prepare.py`：确定性生成、10,000 条完整 chat token 校验、首前缀唯一性及顺序检查；`--check` 校验冻结长度、JSONL 哈希和 tokenizer 文件指纹。
- `check_results.py`：对服务器实际返回的逐条计数与冻结长度进行比对。
- `run_benchmark.sh`：压测已有服务，支持 `DRY_RUN=1`。
- `validation.json`：本地实际执行的格式/tokenizer/上游采样兼容性检查记录；**本地没有执行 NPU 真机吞吐实验**。

## 来源与许可

数据源：[微软 Azure2024 说明](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)、[官方 Conversation CSV](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv)。长度 trace 使用 CC-BY-4.0，附 `LICENSE-CC-BY-4.0.txt` 与官方 `AZURE_SOURCE_README.md`。引用：Jovan Stojkovic, Chaojie Zhang, Íñigo Goiri, Josep Torrellas, Esha Choukse. *DynamoLLM: Designing LLM Inference Clusters for Performance and Energy Efficiency*, HPCA 2025。

[BalanceRoute §6.1](https://arxiv.org/html/2605.06113) 使用相同 split、输出筛选条件和 10,000 请求规模，但未公布其精确请求 ID。本包的第二段由本次实验固定提取，不声称是论文原始样本。

Tokenizer 来源：[Qwen/Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507)，固定 revision `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`，Apache-2.0；见包内 tokenizer 来源和许可。转换脚本及新构造 prompt 采用 Apache-2.0；Azure 派生长度记录保留 CC-BY-4.0 归属。
