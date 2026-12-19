# Spider-Agent-Lite

An Agent Method Baseline for Spider 2.0-Lite based on Docker environment.

## 🚀 Quickstart

#### Run Spider-Agent(Lite)

1. **Install Docker**. Follow the instructions in the [Docker setup guide](https://docs.docker.com/engine/install/) to install Docker on your machine. 
2. **Install conda environment**.
```
git clone https://github.com/xlang-ai/Spider2.git
cd methods/spider-agent-lite

# Optional: Create a Conda environment for Spider 2.0
# conda create -n spider2 python=3.11
# conda activate spider2

# Install required dependencies
pip install -r requirements.txt
```
3. **Configure credential**: You must update `snowflake_credential.json` and `bigquery_credential.json`.

Biguqery: To sign up for a BigQuery account, please follow this [guideline](https://github.com/xlang-ai/Spider2/blob/main/assets/Bigquery_Guideline.md).

Snowflake: Follow this [guideline](https://github.com/xlang-ai/Spider2/blob/main/assets/Snowflake_Guideline.md)) and fill out this [Snowflake form](https://docs.google.com/forms/d/e/1FAIpQLScbVIYcBkADVr-NcYm9fLMhlxR7zBAzg-jaew1VNRj6B8yD3Q/viewform?usp=sf_link), and we will send you an account sign-up email, which will allow you to access the Snowflake database.


4. **Spider 2.0-Lite Setup**
```
gdown 'https://drive.google.com/uc?id=1coEVsCZq-Xvj9p2TnhBFoFTsY-UoYGmG' -O ../../spider2-lite/resource/
rm -rf ../../spider2-lite/resource/databases/spider2-localdb
mkdir -p ../../spider2-lite/resource/databases/spider2-localdb
unzip ../../spider2-lite/resource/local_sqlite.zip -d ../../spider2-lite/resource/databases/spider2-localdb

python spider_agent_setup_lite.py
```

5. **Run agent**
```
export OPENAI_API_KEY=your_openai_api_key
python run.py --model gpt-4o -s test1
```




### Evaluation

#### Extract Results

Reorganize run results into a standard submission format, here we store the answer directly into the evaluation suite

```python
python get_spider2lite_submission_data.py --experiment_suffix <The name of this experiment> --results_folder_name <Standard Submission Folders>
python get_spider2lite_submission_data.py --experiment_suffix gpt-4o-test1 --results_folder_name ../../spider2-lite/evaluation_suite/gpt-4o-test1
```

#### Run Evaluation Scripts

You can run `evaluate.py` in the [evaluation suite](https://github.com/xlang-ai/Spider2/tree/main/spider2-lite/evaluation_suite) folder of `spider2-lite` to get the evaluation results.


```bash
python evaluate.py --result_dir gpt-4o-test1 --mode exec_result
```



### AutoDL 本地 SQLite 实验

从仓库根目录执行。使用 Linux、Python 3.11、GNU coreutils、ldd 和
libseccomp.so.2。SQLite 数据库按上面的解压步骤准备，放到
`spider2-lite/resource/databases/spider2-localdb/`。此入口直接读取题目和文档，
无需云数据库凭据或运行 `spider_agent_setup_lite.py`。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 连接本地 OpenAI 兼容服务，先试一题
export OPENAI_API_BASE=http://127.0.0.1:8000/v1
export MODEL_NAME=Qwen3-8B
export TEMPERATURE=0.6
export CONTEXT_RETRIES=3
export API_RETRIES=3
export RUN_ID=smoke01
bash run_exp_spider-agent-lite_sqlite.sh --ids local002
bash eval_spider-agent-lite_sqlite.sh

# 全量使用新的输出目录
export RUN_ID=full01
bash run_exp_spider-agent-lite_sqlite.sh
bash eval_spider-agent-lite_sqlite.sh
```

两个脚本默认优先使用仓库的 `.venv/bin/python`。可通过 `PYTHON_BIN` 指定解释器，
通过 `OUTPUT_DIR` 指定新目录，也可直接用 `bash eval_spider-agent-lite_sqlite.sh RUN_DIR` 评估。
任一题失败时运行脚本返回 1。若已生成 `summary.json`，仍可单独运行评估。
以 `evaluation/metrics.json` 中的 `accuracy_all_selected` 报告 SQLite 子集 EX。
分母为所选全部题目，失败和缺失均按错误计。覆盖率只统计成功任务的提交文件。

本地实验只指定采样温度 `TEMPERATURE`（默认 0.6）。其余采样参数（包括
`top_p`、`top_k`、`min_p` 及重复惩罚）由模型服务决定。复现实验时请保留服务启动配置。
请求仍包含生成长度上限 `MAX_TOKENS`、Agent 停止序列及 `ENABLE_THINKING` 模板选项。

上下文超限时保留系统提示和当前观察，每次删除最早的一轮用户与助手消息后重试。
每步最多重试 `CONTEXT_RETRIES` 次（默认 3，设为 0 可关闭）。没有完整历史可删或
重试用尽时该题失败。每次请求都单独留档，重试不消耗 Agent 步数。

连接失败、请求超时、HTTP 408、429 或 5xx 时，使用原消息重试，保留完整上下文。
每个请求最多额外重试 `API_RETRIES` 次（默认 3，设为 0 可关闭），与上下文裁剪独立计数。
等待时间从 1 秒开始逐次翻倍，服务返回秒数形式的 `Retry-After` 时取较长时间，
单次最多等待 60 秒。其他错误（如认证失败）直接结束该题。
`config.json` 中的 `api_retries` 和 `context_retries` 记录实际采用的两个上限。

隔离环境包含 SciPy、scikit-learn、statsmodels、XGBoost CPU、tabulate、openpyxl、
PyArrow、Matplotlib、Seaborn 和 Plotly。joblib 串行执行，Matplotlib 使用无界面后端。

每题的 `tasks/<id>/` 保存模型请求和响应（`requests/`）、已执行动作与返回值
（`actions.jsonl`）、Agent 轨迹与结束状态（`result.json`）以及工作文件
（`workspace/`）。结束后清理数据库副本。请求、响应和工作文件可能含数据样本，请限制访问。

本地启动器需要容器内 root、chroot、切换 UID/GID 和加载 seccomp 过滤器的权限。
每题单独创建文件系统根目录，使用独立的非零数字 UID/GID，清空附加组并限制环境变量。
只有运行时依赖和本题材料可见。模型动作在降权后执行，禁止创建网络套接字。
启动自检失败会停止运行。输出文件系统需支持执行程序和硬链接。
SQL 使用上游 LOCAL_SQL_TEMPLATE 的查询函数，按数据传入参数。
与官方 Docker 镜像相比，可用命令及包有差异，且没有独立的内核、PID 命名空间或整题磁盘配额。
每次动作限时 200 秒，反馈截取前 40000 字符。此配置适用于受控实验，不能用于运行任意不可信服务。

#### 分析实验结果

新实验自动生成以下文件。所有时间戳使用 UTC，耗时用单调时钟测量，单位为秒。

| 文件 | 分析用途 |
| --- | --- |
| `summary.json` | `wall_seconds` 记录从本地实验初始化到汇总写入前的耗时，含环境构建和自检，不含最终模板清理和评测。另存总量、按全部选中题目计算的平均值、终止原因与动作错误分布。 |
| `tasks/<id>/metrics.json`、`analysis/tasks.csv` | 每题完成后先写入独立指标，批次结束后汇成一表。包括数据库、终止原因、步数、请求与动作统计、提交行数和 Token。 |
| `analysis/requests.csv` | 每次 API 尝试一行，含请求编号、所属步骤、重试序号、累计裁剪轮数、状态、生成停止原因、解析动作、耗时和 Token。 |
| `analysis/actions.csv` | 每个实际执行的动作一行，含动作类型、耗时、退出码、错误类别、观察长度与截断标记。 |
| `evaluation/tasks.csv` | 运行评测脚本后生成。逐题指标附加本次实际参与评测的提交标志 `submitted` 和官方得分 `correct`。原始推理文件不含评分。 |

用 `instance_id` 和 `step` 关联请求与动作。`request_id` 对应每题 `requests/001.json` 等原始文件。
`steps` 为已有模型输出进入轨迹的步数，包含解析失败与重复动作。重试沿用同一步号，
请求最终失败时可能没有对应轨迹。动作表只记录环境收到的动作，包含 Terminate。
SQL 错误类别根据工具反馈识别，具体语句、完整请求和返回内容请查原始记录。

每题 `elapsed_seconds` 从工作线程开始执行计至工作区清理结束，含重试等待，不含线程池排队。
`request_seconds` 为所有尝试的客户端请求耗时之和，`retry_wait_seconds` 单独累计退避等待，
`action_seconds` 累计环境动作耗时。并发时各题耗时之和不能作为批次总耗时。

`reported_tokens` 仅累计服务已报告的用量，含最终未提交题目。推理和缓存 Token
是输出和输入的细分，不能重复相加。`responses_missing_tokens` 统计正常返回中各字段的缺报次数，
缺报的字段在 `mean_per_selected` 中留空。请求错误另计，服务未报告的消耗无法恢复。

运行 `.venv/bin/python methods/spider-agent-lite/test_sqlite_metrics.py -v` 可使用模拟模型响应
验证隔离执行、重试、统计及评测合并流程。
