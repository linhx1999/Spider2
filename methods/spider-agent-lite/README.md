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
