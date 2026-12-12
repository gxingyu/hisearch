# HiSearch

HiSearch 面向知识问答，由同一策略自主选择 Dense 语义检索、Shell 直接语料搜索、检索范围与停止时机。训练流程支持多轨迹 SFT、基于答案奖励的 GRPO 和可选过程奖励的 GSPO。

完整安装和运行命令见 [英文 README](README.md)。

## 实现主线

- **混合检索：**`dense_search(query)` 固定返回 top-3；`shell(command, scope)` 可以搜索完整语料或同一 rollout 内 dense 返回的候选集。两者使用同一 Wikipedia 快照，候选集保留原始 JSONL 字节并隔离清理，没有额外路由模型，也不要求每题混用工具。
- **多轨迹 SFT：**teacher 真实执行自由选择、dense 起手、shell 起手以及两类单工具策略。通过答案与可见证据审查后，导出带双工具 schema 的 messages；同一问题的轨迹留在同一数据划分。自动审查仍有漏判边界，需要人工复核。
- **Rubric RL：**沿用 GRPO 组优势与 GSPO loss，合法轨迹奖励严格为 `F1 + 0.1 × 五条标准中的通过数`，上限 1.5。每个 outer step 与全部补采冻结同一版本，更新后至多修订一条，通过语义与独立训练参考面板检查后于下一步生效。

## Qwen3.5-4B 与纯 Dense 入口

| 用途 | 脚本 | 默认行为 |
| --- | --- | --- |
| 原生 XML 双工具 | `run_gspo_hybrid_4b_native_optimized.sh` | 8 卡，仅验证。优先执行首个有效调用，工具预算耗尽后要求简答 |
| 双工具 GRPO | `run_grpo_hybrid_4b_120.sh` | 立即启动 8 卡训练，共 120 步，每 40 步验证并保存 |
| 纯 Dense GSPO | `run_gspo_dense_rubric.sh` | 4 张策略卡，显式选择 `--reference-rollouts` 或 `--train` |

前两个入口默认从 `models/Qwen3.5-4B` 加载原始权重，可用 `GREPSEEK_MODEL_PATH` 指定模型目录。
运行前请核对[模型和数据路径、资源保护阈值](rl/README.md#native-qwen35-4b-tools)及[检索索引要求](inference/README.md)。
纯 Dense 训练需要单独准备[裁判和训练参考面板](docs/rubric_rl.md#dense-only-gspo)。

## 当前验证范围

混合检索、SFT、纯结果奖励 RL 和纯 Dense 动态 rubric 训练有历史运行记录。本次发布在 CPU 上测试代码和启动配置，未重新训练。现有实验尚不足以单独确定过程奖励的收益。仓库附带的五条标准为人工初始模板。参见[发布状态](docs/release_status.md)。

## 快速离线检查

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-offline.txt
export PYTHONPATH="$PWD:$PWD/rl:$PWD/verl:${PYTHONPATH:-}"
bash run_gspo_hybrid_rubric.sh --check-only
python -m unittest rl.tests.test_rubric_workflow \
  rl.tests.test_rubric_launcher rl.tests.test_rubric_cli -v
```

这些命令无需 GPU，不启动训练或服务。完整流程依次参见[训练环境](TRAINING_ENV.md)、[检索服务](retrieval/README.md)、[SFT](sft/README.md)、[RL](rl/README.md)和[五条动态 rubric](docs/rubric_rl.md)。

本仓库只发布实现源码、配置、提示与测试。模型权重、数据集、语料、FAISS 索引、生成轨迹、日志、缓存、实验历史和凭据均不随源码上传。大型资源需自行下载或生成。训练环境与检索环境分开安装，所有机器路径、服务地址和可选鉴权通过配置传入。

代码基于 GrepSeek 和 verl，保留原项目归属与 Apache-2.0 许可，详见 [NOTICE](NOTICE) 与[来源说明](docs/PROVENANCE.md)。
