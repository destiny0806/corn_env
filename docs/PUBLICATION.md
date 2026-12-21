# 知识库版本发布与回滚

## 1. 目标与边界

系统把每次后台导入构建出的产物放在不可变的 `release` 目录中，通过一个活动版本指针决定网页知识库与图谱页面读取哪一份数据。发布流程遵守以下规则：

1. `03_dataset/` 不会被增量发布覆盖；新版本始终位于独立 release。
2. 发布前必须重新校验 release 完整性，不能只相信 worker 留下的 `prepared` 状态。
3. 知识库索引与图谱索引全部预热成功后，才写入活动版本指针。
4. 校验、登记检查或索引预热任一步失败，当前活动版本保持不变。
5. 回滚可以指定历史 release，也可以回到基线 v30。

当前发布切换控制 Web 管理端的知识库浏览、文献详情和图谱浏览快照。问答检索所依赖的 Milvus、Neo4j 或路径索引尚未随 Web 发布指针自动切换，不能把本功能表述为“向量库与图数据库已经支持在线热更新”。在这些外部索引完成同一版本的导入和校验前，不应把 Web 指针指向尚未同步的 release。

## 2. 目录与状态文件

默认结构如下，实际路径由 `WEB_KB_DATASET_DIR`、`WEB_KB_IMPORT_DIR` 和 `WEB_KB_RELEASE_ROOT` 决定：

```text
corn_rust_corpus_v30/
  03_dataset/                        基线 v30，只读
  05_ingest/
    document_registry.json           文献登记与状态
    active_release.json              当前活动版本指针
    active_release_manifest.json     当前活动版本清单
    release_manifests/               按版本归档的清单
    publication_history.jsonl        发布与回滚历史
    .publication.lock                跨进程发布锁
    releases/
      release_20261130_001/
        release.json                 发布元数据
        release_manifest.json        随版本保存的清单副本
        03_dataset/                  隔离构建产物
```

`active_release.json` 不存在时，系统按基线 v30 运行。指针写入采用临时文件、`fsync` 和 `os.replace`，避免进程中断后留下半写入文件。

## 3. 发布前置条件

管理员只能激活满足以下条件的 release：

- `release.json` 中的 `state` 为 `prepared` 或 `published`；
- `target_doc_ids` 非空，且对应目录存在；
- release 已通过到第 12 步的完整性校验；
- 目标文献全部已在登记表中登记；
- 目标文献中没有仍处于 `processing` 的记录；
- 知识库与图谱索引能在目标数据目录上成功预热。

默认配置示例：

```bash
WEB_KB_DATASET_DIR=/path/to/corn_rust_corpus_v30/03_dataset
WEB_KB_IMPORT_DIR=/path/to/corn_rust_corpus_v30/05_ingest
WEB_KB_RELEASE_ROOT=/path/to/corn_rust_corpus_v30/05_ingest/releases
```

## 4. 发布顺序

`POST /api/admin/kb/releases/{release_id}/publish` 的实际执行顺序为：

1. 校验 release 结构和 UID 回源关系；
2. 检查登记表与目标文献状态；
3. 从 release 的 `03_dataset` 预热知识库与图谱索引；
4. 生成内容指纹与版本清单，写入清单归档和活动清单；
5. 原子写入活动版本指针；
6. 将新运行时快照安装到 Web 进程，并清理文献元数据、页码、检索与回答缓存；
7. 同步登记表：目标文献转为 `active`，被替换的旧活动文献转为 `superseded`。

第 1 至 5 步失败不会写指针，旧版本继续服务。第 6 步完成后，即使登记表同步失败，数据和指针已经切换，接口会返回 `warning`，管理员应修复登记表后再次核对状态。

## 5. 回滚顺序

回滚遵循与发布相同的校验和预热流程：

1. 优先使用请求中的 `target_release_id`；
2. 未指定时使用当前指针的 `previous_release_id`；
3. 没有上一 release 时回到基线 v30；
4. 校验并预热目标数据，成功后原子切换指针；
5. 重新安装运行时快照并同步登记状态。

回滚同样不会修改或删除任何 release，只会改变活动版本指针。

## 5.1 版本清单

每次发布或回滚都会写入：

- release 目录中的 `release_manifest.json`；
- `05_ingest/release_manifests/{version}.json` 归档；
- `05_ingest/active_release_manifest.json` 当前活动清单。

清单包含 `release_id`、`dataset_fingerprint`、知识库与图谱快照计数、
R13 配置标识、release 校验结果、生成时间和操作者。
`dataset_fingerprint` 是对 `01_documents.json`、`03_structure.json`、
`04_chunks.jsonl`、`05_keypoints.jsonl`、`06_evidence.jsonl`、
`07_triple_mentions.jsonl` 与 `11_facts.jsonl` 做流式 SHA-256 得到的
内容指纹。另存一个基于文件大小和修改时间的轻量 `dataset_signature`，
用于频繁检查活动指针与清单是否仍然匹配。

`external_indices.milvus` 与 `external_indices.neo4j` 在完成外部索引
版本同步前必须保持 `not_synced`。清单证明的是 Web 知识库、图谱快照与
R13 配置版本一致，不是外部索引已经热更新。

## 6. 管理员接口

所有接口都要求田间管理员会话；普通用户访问返回 `403`。

```text
GET  /api/admin/kb/publication
GET  /api/admin/kb/releases
POST /api/admin/kb/releases/{release_id}/publish?confirm=true&actor=田间管理员
POST /api/admin/kb/publication/rollback?confirm=true&actor=田间管理员
POST /api/admin/kb/publication/rollback?target_release_id=release_xxx&confirm=true&actor=田间管理员
```

发布示例：

```bash
curl -b /tmp/shihe.cookie -X POST \
  'http://127.0.0.1:8090/api/admin/kb/releases/release_20261130_001/publish?confirm=true&actor=%E7%94%B0%E9%97%B4%E7%AE%A1%E7%90%86%E5%91%98'
```

回滚到上一版本：

```bash
curl -b /tmp/shihe.cookie -X POST \
  'http://127.0.0.1:8090/api/admin/kb/publication/rollback?confirm=true&actor=%E7%94%B0%E9%97%B4%E7%AE%A1%E7%90%86%E5%91%98'
```

`GET /api/admin/kb/releases` 返回活动版本、release 列表、校验计数、文档数量、是否可激活，以及最近 20 次发布/回滚记录。`GET /api/admin/kb/publication` 额外返回发布根目录、指针位置、活动清单、清单是否过期、待发布数量和最近历史。`GET /api/health` 的 `readiness` 中以 `release_manifest` 组件报告同一状态。

## 7. 管理页面

知识库页面顶部显示当前活动版本，并提供：

- “发布管理”：展开 release 列表、状态和可执行操作；
- “回滚上一版本”：按 `previous_release_id` 回滚，没有上一 release 时回到基线 v30；
- 单条 release 操作：发布 `prepared` 版本，或回滚到历史 `published` 版本。
- 版本影响预览：每个 release 卡片显示相对当前在线版本新增、移除和保留的文献数量及编号样本。
- “发布与回滚记录”：展示最近 20 次操作的发布号、来源版本、目标文献、操作者、时间与校验计数，便于审计追溯。
- “运行就绪”：展示 Web、知识库、图谱、发布清单、向量服务、模型等组件的当前状态；阻断项会直接列出，不再只依赖 BGE/Milvus 两个布尔值。

发布和回滚期间按钮会锁定，页面在成功后刷新知识库、图谱、release 列表和操作记录。失败时显示后端返回的具体错误，不刷新当前数据。操作记录仅反映 Web 发布指针的变更历史，不代表 Milvus/Neo4j 等外部索引已经完成同一版本的热更新。

## 8. 多进程与部署

指针切换对多个进程是原子的，但每个 Web 进程各自持有索引快照。当前部署建议保持 `--workers 1`。如果扩展到多个 worker，发布后应通知其他进程刷新，或滚动重启其他 worker，不能假设它们会自动释放旧索引。

## 9. 验证

```bash
python -m unittest tests.test_readiness -v
python -m unittest tests.test_kb_publication -v
python -m unittest tests.test_incremental_import -v
python -m unittest tests.test_knowledge_graph -v
```

测试覆盖：就绪状态聚合、基线状态、无效 release 不切换、预热失败不切换、发布与回滚、内容指纹与清单、HTTP 接口同时切换知识库与图谱、活动元数据回退、发布历史顺序与操作者记录、前端历史与就绪面板绑定，以及登记状态同步不重排 `doc_id`。
