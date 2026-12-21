# 适禾农业证据智能问答与知识管理系统

面向作物病虫害知识服务与农业技术问答的本地化 Web 系统。系统围绕农业文献中的文献、章节、文本块、关键点、证据和结构化事实建立层级关联，提供双路径证据检索、QCR-3 重排、证据稽核、可追溯回答生成、知识库管理与知识图谱浏览能力。

## 主要能力

- **层级知识组织**：保留文献、章节、文本块、关键点、证据单元和结构化事实之间的来源关系，支持从证据回溯到原文与页码。
- **R13 双路径候选检索**：在同一向量视图内并行执行直接证据检索（Direct Evidence）和章节引导扩展（Section-guided Expansion），合并去重后形成候选池。
- **QCR-3 重排**：在固定候选池上融合 R13 检索先验、CE 语义分数与 F3 复合词法特征；模型文件缺失时自动回退到 R13 融合排序。
- **证据稽核与定向补检**：检索管线提供 Keep / Soft_keep / Drop 证据稽核，以及证据不足时的一次定向补充检索与复审能力。
- **可追溯问答生成**：组织文本块原文、证据单元、结构化事实和来源位置生成回答，并在证据不足时进行保守说明。
- **知识库管理**：支持文献导入登记、风险审核、证据与事实草稿、归一化审核、版本发布与回滚，以及导入任务队列。
- **知识图谱浏览**：提供实体搜索、邻域关系、图谱缩略图、力导向交互布局和来源证据回查。
- **角色会话**：区分普通用户与系统管理员；登录身份由账号决定，登录后不能在线切换角色。
- **天气上下文**：支持实时天气、三日预报和可选的历史场景回放；天气信息只作为环境上下文，不作为文献证据。

## 处理流程

```text
用户问题
  -> 查询规划与问题标准化
  -> R13 双路径候选检索（Direct Evidence + Section-guided Expansion）
  -> 候选去重、证据映射与文本块折叠
  -> QCR-3 重排（可选，模型可用时启用）
  -> 证据稽核与充分性判断
  -> 必要时执行一次定向补充检索并复审
  -> 基于保留证据生成回答并附来源引用
```

Web 问答入口固定使用 `r13` 模式。知识库发布切换控制 Web 端知识库与图谱浏览快照；Milvus、Neo4j 等外部索引需要按版本单独同步。

## 目录结构

```text
webapp/                          FastAPI 后端、认证会话与前端页面
online/agentic_retrieval/        查询规划、R13 检索、融合、稽核与答案生成
online/agentic_retrieval/views/  向量检索视图及历史检索实现
kg_clean/                        配置、Embedding、LLM 客户端与通用工具
scripts/                         离线知识库构建、增量导入与 QCR-3 训练脚本
experiments/providers/           和风天气与天气回放提供器
configs/                         脱敏配置模板
docs/                            检索、图谱、增量导入与发布说明
tests/                           单元测试与接口测试
```

## 运行环境

- Python 3.10 及以上（当前验证环境为 Python 3.12）
- FastAPI、Uvicorn、NumPy、SciPy、scikit-learn、XGBoost
- PyTorch、Transformers（用于 BGE / CE 模型）
- Milvus 或 Milvus Lite 向量库
- Neo4j（仅历史多视图检索和部分离线构建流程需要，R13 在线检索不依赖 Neo4j）
- 支持现代浏览器的客户端

安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 配置

复制配置模板并填写本机路径与凭据：

```bash
cp configs/runtime.env.example .env
```

主要配置项：

| 配置项 | 用途 |
| --- | --- |
| `WEB_KB_DATASET_DIR` | 只读知识库目录，需包含 `01_documents.json`、`03_structure.json`、`04_chunks.jsonl`、`05_keypoints.jsonl`、`06_evidence.jsonl`、`11_facts.jsonl` 等文件 |
| `WEB_KB_IMPORT_DIR` / `WEB_KB_RELEASE_ROOT` | 增量导入登记、草稿与 release 目录 |
| `KG_MILVUS_URI` / `KG_MILVUS_COLLECTION` | 向量库地址与集合名 |
| `KG_BGE_MODEL_PATH` / `WEB_BGE_HEALTH_URL` | BGE 模型目录与向量服务健康检查地址 |
| `KG_QCR3_ENABLED` / `KG_QCR3_MODEL_DIR` | 是否启用 QCR-3 及模型目录 |
| `KG_QCR3_CE_MODEL_PATH` | 交叉编码器模型目录 |
| `KG_API_URL` / `KG_API_KEY` / `KG_MODEL` | OpenAI 兼容大语言模型接口 |
| `KG_LLM_BACKENDS_JSON` | 多后端 LLM 路由配置，优先级高于单后端配置 |
| `QWEATHER_API_HOST` / `QWEATHER_API_KEY` | 可选天气服务 |
| `WEATHER_MODE` | `live` 或 `replay` |
| `WEB_SESSION_SECRET` | 会话签名密钥，生产部署必须设置为稳定的随机值 |

所有真实密钥只应保存在本地 `.env` 或部署平台的环境变量中，不要提交到版本库。

## 启动服务

向量库、BGE 模型或向量服务、LLM 接口需要按部署环境单独准备并启动；本仓库不包含模型权重和知识库数据。确认依赖可用后启动 Web 服务：

```bash
bash run_webapp.sh
```

或直接使用 Uvicorn：

```bash
python -m uvicorn webapp.server:app --host 0.0.0.0 --port 8090 --workers 1
```

浏览器访问 `http://127.0.0.1:8090/`，健康检查接口为 `http://127.0.0.1:8090/api/health`。

## 演示账号与权限

代码内置以下本地演示账号，仅用于开发与界面验证：

| 账号 | 密码 | 角色 |
| --- | --- | --- |
| `admin01` | `Shihe@Admin1` | 系统管理员 |
| `farmer01` | `Shihe@User1` | 普通用户 |

登录身份由账号决定，登录后不能在线切换角色；更换角色需要先退出当前账号，再使用对应角色账号登录。生产部署前请修改 `webapp/auth.py` 中的示例账号与密码哈希，并设置稳定的 `WEB_SESSION_SECRET`。

## R13 与 QCR-3

Web 端冻结的 R13 检索配置：

```text
KG_VECTOR_ROUTES=direct,section
KG_VECTOR_VARIANTS=full
KG_VECTOR_CONSENSUS=0
KG_VECTOR_SLOT_RERANK=0
KG_VECTOR_CONDITION_MODE=off
KG_FUSION_MODE=simple_rrf
```

QCR-3 模型不可用时，系统回退到 R13 融合排序，不影响基础问答链路。如需从冻结清单、知识库和 CE 分数重新训练/导出 QCR-3 模型，可使用：

```bash
python scripts/21_train_qcr3_production.py \
  --manifest /path/to/rerank_manifest.jsonl \
  --dataset-dir /path/to/knowledge_base \
  --ce-scores /path/to/ce_scores.jsonl \
  --output-dir runtime/models/qcr3_v1_2_m3
```

## 知识库与图谱

- 知识库管理、草稿审核、导入队列、版本发布与回滚说明见 `docs/INCREMENTAL_IMPORT.md` 和 `docs/PUBLICATION.md`。
- 知识图谱的数据来源、查询接口与角色权限见 `docs/KNOWLEDGE_GRAPH.md`。
- R13 检索流程与冻结配置见 `docs/R13_RETRIEVAL.md`。

## 测试

```bash
python -m py_compile webapp/server.py \
  online/agentic_retrieval/step_09_pipeline.py \
  online/agentic_retrieval/views/step_03_vector_view.py
node --check webapp/static/app.js
python -m unittest discover -s tests -v
```

## 数据与安全说明

本仓库只包含程序源码、配置模板和说明文档，不包含以下内容：

- 农业文献原文、PDF、数据集和问答金标；
- 知识库 JSONL 快照、Milvus/Neo4j 数据库文件；
- BGE、CE、QCR-3 等模型权重；
- 运行日志、缓存、导入产物和历史实验输出；
- `.env`、API Key、数据库密码、天气密钥等真实凭据；
- 软件著作权登记材料、用户手册和内部截图。

请勿将上述文件提交到公开仓库；`.gitignore` 已对常见路径和文件类型进行排除。
