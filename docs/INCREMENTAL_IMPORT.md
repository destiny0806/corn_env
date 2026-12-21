# 文献增量导入设计

## 1. 不可变约定

1. `sha256(pdf_bytes)` 是文献内容身份，用于判重，不随文件名改变。
2. `doc_id` 首次分配后永久稳定，不因目录排序、增删文件或重跑流水线而变化。
3. 正式知识库按发布版本生效；上传后只进入 `05_ingest/` 暂存区，不直接改 `03_dataset/`。
4. 同名但内容不同的文献不做隐式覆盖。确认后分配新 `doc_id`，并记录 `revision_of`。
5. 删除采用状态变更，保留原始文件、历史 UID 与引用链；是否物理清理由独立的保留策略执行。

## 2. 判定矩阵

| 场景 | 判定 | 动作 |
| --- | --- | --- |
| 新 SHA，且没有同名有效文献 | `new` | 分配下一个 `doc_id`，状态 `staged` |
| 已存在相同 SHA | `duplicate` | 不分配编号，不写第二个文件 |
| 相同 SHA、换文件名再次上传 | `duplicate` | 仍按内容身份判重，不新增文献 |
| 文件名相同、SHA 不同 | `revision_candidate` | 暂停并请求确认版本关系 |
| 确认作为新版本 | `new_revision` | 新 `doc_id`，`revision_of=旧 doc_id`，旧版本继续有效直到发布 |
| 删除文献 | `deleted` | 从检索中排除，保留历史和来源 |
| 恢复已删除文献 | `restored` | 复用原 `doc_id`，重新进入 `staged`，不分配新编号 |

文件名归一化仅用于发现“可能的修订”，不能单独作为身份。最终身份始终是 SHA-256；版本关系必须由管理员确认。

修订版不复用旧 `doc_id`，也不覆盖旧文件。这样每一条历史引用都能定位到当时实际使用的原文；只有新版本成功发布后，旧版本才变为 `superseded`。如果发布失败，旧版本继续作为在线版本，不产生“新旧都不在线”的空窗。

## 3. 状态机

```text
staged -> processing -> review_required -> prepared -> active
                     -> prepared (无事实变更)
                     -> failed   -> failed
processing --租约超时/主动回收--> staged
prepared -> failed
failed -> staged
active -> superseded
active/staged/prepared/failed -> deleted
deleted -> staged
```

- `staged`：文件已校验、编号已预留，尚未解析。
- `processing`：后台任务持有带有效期的租约；worker 通过心跳续租。
- `review_required`：隔离 release 已构建，但仍有新增、来源变更、删除或冲突事实待审核。
- `prepared`：隔离 release 已构建并通过完整性校验，等待索引发布。
- `active`：产物已发布，可被检索。
- `failed`：失败并可重试，编号不回收。
- `superseded`：被新版本替代，但历史 UID 仍可回溯。
- `deleted`：软删除，不参与新的检索。

状态迁移由登记表统一校验，后台任务不能直接改 JSON：

| 操作 | 允许的起始状态 | 结果 |
| --- | --- | --- |
| `claim_next_job` | `staged` | `processing`，`attempts + 1` |
| `heartbeat` | `processing`，且 worker 与租约令牌匹配 | 延长 `lease_expires_at`，更新 `heartbeat_at` |
| `recover_expired_jobs` | `processing` 且租约已到期 | `staged`，记录 `lease_recoveries`，旧令牌立即失效 |
| `mark_failed` | `processing` / `prepared` | `failed`，记录 `last_error` |
| `mark_prepared` | `processing` | `prepared`，记录 `release_id` 和 `artifacts_dir` |
| `mark_review_required` | `processing` | `review_required`，记录事实候选数量 |
| `mark_review_applied` | `review_required` | `prepared`，事实审核已应用 |
| `retry` | `failed` | `staged`，保留原编号和尝试次数 |
| `publish` | `processing` / `prepared` | `active`，发布成功后旧版本转 `superseded` |
| `soft_delete` | `staged` / `prepared` / `failed` / 已切换发布的 `active` | `deleted`，记录删除原因 |
| `restore` | `deleted` | `staged`，复用原 `doc_id` |

`processing` 不能删除或重复领取。领取任务会返回一次性 `lease_token`，完成、失败与心跳都必须同时提供 `worker_id` 和该令牌；旧 worker 在任务被回收或重新领取后不能再写入状态。活动文献的网页删除必须返回冲突，等新发布版本排除该文献并切换在线指针后，再由发布任务写入 `deleted`。

`prepared` 只表示隔离产物可进入发布，不能视为已经上线。`publish` 必须使用与 `prepared.release_id` 相同的发布号，避免把 A 目录校验通过后误切换成 B 目录。

发布还会阻止两种错序：同名旧版本仍在 `processing` 时不能发布新版本；已存在更高编号的同名 `active` 或 `processing` 文献时，不能发布恢复出来的旧编号。后一种情况应把旧文献作为新修订重新导入。

## 4. 文件与登记表

```text
05_ingest/
  document_registry.json
  .registry.lock
  inbox/<sha256>.pdf
```

`document_registry.json` 是唯一编号来源。正式文献清单 `00_manifest/pdf_manifest.jsonl` 只用于首次引导；一旦登记表存在，登记表中的 `next_doc_id` 和文档状态优先。

每个隔离 release 的审核账本位于：

```text
releases/<release_id>/review/
  fact_candidates.jsonl
  review_decisions.jsonl
  review_summary.json
  review_audit.jsonl
  11_facts_reviewed.jsonl
```

候选和决定都是追加式记录；`review_summary.json` 只保存可重建的汇总。应用审核时才原子替换 release 内的 `03_dataset/11_facts.jsonl`，活动数据集不会在这里被修改。发布门禁读取该 summary；只要仍有 `pending` 或审核尚未 `applied`，就无法切换活动版本。

归一化审核使用独立的追加式账本，避免与事实审核状态互相覆盖：

```text
releases/<release_id>/normalization_review/
  normalization_decisions.jsonl
  normalization_summary.json
  normalization_audit.jsonl
```

候选来自 `03_dataset/10_normalization_result/10_normalization_review.jsonl`。只有“旧词项规范化后相同，但数值或单位签名不一致”等无法安全自动合并的词项才进入这里。审核动作支持批准、驳回和编辑 canonical；应用后只把已批准映射写入对应的 `10_*_replace_map.json`，再强制重建 11 事实表。若重建后仍有事实候选，任务继续停留在 `review_required`，并切换到事实审核；否则进入 `prepared`。

## 5. 后台发布流程

网页请求不执行 MinerU 或 LLM。后台 worker 只消费 `staged` 记录，并遵循以下顺序：

1. 原子领取 `staged` 任务并置为 `processing`；领取失败或进程退出时保留编号，不复制任务。
2. 将 PDF 送入 MinerU，生成 `02_layout/doc_<id>/layout.json`。
3. 校验 layout 与 `doc_id` 对应关系，禁止把其他文献的 layout 挂到当前编号。
4. 将新记录追加到 layout manifest，保留已分配 `doc_id`。
5. 在隔离 staging 目录执行 01-07，只处理新增文献，使用显式 manifest 编号；已有文献可复用抽取缓存。
6. 已有活动词表时默认执行 `scripts/20_incremental_normalize.py`：冻结旧 canonical，只从新增 `doc_id` 收集词项；规范化词项和数值签名都一致时才映射到旧 canonical，否则保留为独立 canonical，并写出 `10_normalization_delta.jsonl` / `10_normalization_review.jsonl`。需要全量重聚类时显式传 `--full-renormalization`。
7. 若存在待确认词项，任务立即进入 `review_required`，`review_stage=normalization`，本次不生成事实候选；发布门禁同时阻断。管理员在归一化审核界面批准、驳回或编辑 canonical。
8. 应用归一化审核时，先原子写入已批准的 `10_*_replace_map.json`，再强制执行 `11_build_facts.py --force`；旧事实审核账本归档，随后重新生成事实候选。该操作不修改活动 v30 数据。
9. 归一化应用后若仍有事实候选，任务保持 `review_required`，但 `review_kind/review_stage` 切换为事实审核；若无事实候选，则进入 `prepared`。
10. 管理员在“事实审核”界面批准、驳回、编辑后批准或合并；决定写入追加式 `review/review_decisions.jsonl`。候选分为新增、合并来源、替换来源、删除、冲突和归一化变更。
11. “应用审核结果”只重写隔离 release 的 `11_facts.jsonl`。旧 `fact_id` 保持稳定，新事实从当前最大编号之后分配；驳回的新事实不进入发布版本，驳回的删除候选保留原事实。
12. 两类审核均应用并通过 release 完整性校验后，任务才进入 `prepared`。发布接口仍会拒绝存在待审候选、审核未应用或完整性校验失败的 release。
13. 写入 Milvus/Neo4j 前仍须按 `doc_id` 隔离或替换旧产物；这部分外部索引同步尚未接入 Web 发布流程。
14. `publish` 成功后，修订链上的旧版本转 `superseded`，记录 `superseded_by`；任一步失败保留 `failed` 状态和日志，不删除编号，不回滚已存在文献。

## 6. 增量合并约束

- 01-07：按 `doc_id` 独立，可只处理新增文献。
- 08-10：已有 canonical map 冻结；增量模式只处理新 `doc_id` 的词项，不再对旧词项重新聚类。
- 11：基于“旧 normalized triples + 新 normalized triples”确定性全局重建，因为一个 `fact_key` 可能跨文献合并；旧 fact 的 ID 由审核应用阶段按基线恢复。
- 12：从合并后的 Chunk/Keypoint/Evidence 确定性重建，不调用模型；旧 UID 不变，新增 UID 追加。
- Milvus：写入前按 `doc_id` 删除旧行；主键必须由 `vector_id` 稳定派生，不能使用行号。
- Neo4j：先删除该 `doc_id` 的子图，再用 `MERGE` 写入；共享实体节点不能误删。
- 路径索引、图覆盖索引：发布阶段整体重建，或显式增量追加并校验覆盖率。
- 发布前必须通过引用完整性检查：chunk/keypoint/evidence/triple/fact 的 UID 可回查到同一 `doc_id`。

需要区分两种“增量”：

- **登记增量**：上传、判重、编号、版本确认只追加登记记录，已经是当前实现。
- **抽取增量**：release 只对新增或修订 `doc_id` 重新执行 01-07；旧文献的章节、Chunk、Keypoint、Evidence 与 Triple 从活动库逐行复用，并在合并后校验内容摘要和 UID 集合完全不变。
- **索引增量**：在抽取增量基础上，只同步新增或修订 `doc_id` 的向量与图数据库局部记录；Milvus/Neo4j 的按文献增量写入仍待完成。

在索引增量完成前，不能声称 Milvus/Neo4j 已经支持按文献热更新。特别是现有 14 脚本使用行号作为 Milvus 主键，只适合整库重建，不能直接用于修订覆盖。

## 7. 当前实现边界

当前版本已经完成：

- SHA-256 判重；
- 稳定 `doc_id` 分配；
- 同名修订确认；
- 暂存文件与登记表原子写入；
- 管理员接口与页面入口；
- 01 注册脚本对显式 manifest 和 `--doc-id-start` 的支持；
- 任务原子领取、失败记录、重试、发布、软删除与恢复的状态机；
- 任务租约、worker 心跳、超时自动回收与旧令牌写入保护；
- 发布时按修订链自动淘汰旧版本，并阻止同名旧版本在 `processing` 时并发发布；
- 隔离 release 构建：复制正式库到独立目录，只把新增 `doc_id` 送入 01-07 抽取，再与旧文献冻结产物按 `doc_id` 合并，不修改在线数据；
- release 工作区不复制 `_logs`、`_debug`、`_checkpoints`、`_compat` 和 `_quarantine*`；这些目录由发布流程重建或与发布验收无关，避免每篇新文献都复制数百 MB 历史文件；
- 复用保护：合并后逐项比较旧文献元数据、章节结构、Chunk/Keypoint/Evidence/Triple 内容及其 UID；任一变化都会中止发布；
- release 完整性校验：文档集合、Chunk/Keypoint/Evidence/Triple/Fact 的 UID 与 `doc_id` 回源检查；
- Web 活动版本指针：校验、登记检查、知识库/图谱预热成功后原子发布，失败保留旧版本；
- 发布回滚：支持回到上一 release、指定历史 release 或基线 v30；
- `scripts/19_incremental_import_worker.py` 单任务 worker，支持 dry-run、MinerU、mock smoke 和 prepared 落盘。

已完成：

- 管理页面“导入任务”队列，支持最新任务优先、按状态筛选、自动刷新、失败重试、暂存/失败文献软删除和已删除文献恢复；
- 管理页面可显示任务租约状态与超时回收次数，并手动回收所有已超时任务；
- 任务详情可展开版本链、处理时间线、完整错误、删除原因与 SHA-256；`prepared` 任务可直接定位对应 release 再发布；
- 已上线文献的“导入同名新版本”入口。
- 增量归一化词表、delta 与待复核记录；
- 归一化审核页面与接口：批准、驳回、编辑 canonical，应用后自动重建事实并切换后续审核阶段；
- release 级事实候选账本，以及新增、来源合并、来源替换、删除和数值冲突分类；
- 事实审核页面，支持筛选、搜索、批量批准/驳回、编辑后批准和合并到既有事实；
- 待审或未应用审核结果的 release 发布门禁。

尚未完成：

- worker 的常驻队列与多任务并发调度；
- 按 `doc_id` 增量写 Milvus/Neo4j；
- 问答检索索引与 Web 发布指针的联动切换；
- 删除/恢复与检索索引切换的联动；
- 外部向量库/图数据库的按 `doc_id` 同步。

### 7.1 后台 worker 用法

默认只展示计划，不领取任务：

```bash
python scripts/19_incremental_import_worker.py \
  --dataset-dir /path/to/corn_rust_corpus_v30/03_dataset \
  --import-dir /path/to/corn_rust_corpus_v30/05_ingest
```

实际执行一个 staged 任务，构建到 07：

```bash
python scripts/19_incremental_import_worker.py \
  --dataset-dir /path/to/corn_rust_corpus_v30/03_dataset \
  --import-dir /path/to/corn_rust_corpus_v30/05_ingest \
  --release-root /path/to/corn_rust_corpus_v30/05_ingest/releases \
  --through 7 --execute
```

完整构建到 12：

```bash
python scripts/19_incremental_import_worker.py \
  --dataset-dir /path/to/corn_rust_corpus_v30/03_dataset \
  --import-dir /path/to/corn_rust_corpus_v30/05_ingest \
  --release-root /path/to/corn_rust_corpus_v30/05_ingest/releases \
  --through 12 --execute
```

不调用 LLM/BGE 的连通性 smoke：

```bash
python scripts/19_incremental_import_worker.py ... \
  --through 7 --mock --rule-only --execute
```

worker 成功后会先检查归一化待确认词项，再检查事实差异，并按顺序进入 `review_required` 或直接进入 `prepared`；不会自动写 Milvus/Neo4j，也不会切换在线读取指针。两类审核都必须审核并应用后，任务才会转为 `prepared`。管理员可通过 Web 发布接口切换知识库与图谱浏览快照；问答检索所用外部索引的同步仍待接入。详见 `docs/PUBLICATION.md`。

`--through 12` 的默认路径是：新增文献单独执行 01-07 → 合并旧产物并校验 UID 不变 → 执行 20 增量归一化 → 确定性重建 11/12。旧文献不会重新经过 MinerU、标题判定、Chunk 构建或 05-07 的模型抽取。release 元数据中的 `incremental_reuse` 会记录复用的 `doc_id`、本次抽取的 `doc_id` 以及各层 UID 校验计数。

管理页的 release 卡片会直接显示“复用 N 篇 / 本次抽取 N 篇”和本次抽取的文献编号，便于在发布前确认增量范围。

领取任务后，worker 会按 `WEB_KB_IMPORT_LEASE_SECONDS`（默认 1800 秒）持有租约，并以约三分之一租约时长的心跳间隔续租。进程失联后，下一次领取或管理员“回收超时”会把任务重新置为 `staged`，旧令牌不能再提交 `prepared` 或 `failed`。需要人工续跑一个仍处于 `processing` 的任务时，必须提供原 `--worker-id` 与 `--lease-token`；令牌丢失时应先回收超时任务，再重新领取。

默认对已有活动词表执行 20 步增量归一化，只处理新增 `doc_id` 的词项。`--full-renormalization` 才会回到 08/09/10 全量重聚类。`--reuse-normalization` 只适用于已确认聚类簇内容和顺序未变化的复用场景；否则可能把旧的规范化决定错误套到新簇上。

当前管理员接口：

- `GET /api/admin/kb/import/summary`
- `GET /api/admin/kb/import/jobs?status=&limit=`
- `GET /api/admin/kb/import/jobs/{doc_id}`
- `POST /api/admin/kb/import/jobs/{doc_id}/heartbeat`
- `POST /api/admin/kb/import/leases/recover?limit=200`
- `POST /api/admin/kb/import/jobs/{doc_id}/retry`
- `POST /api/admin/kb/import/jobs/{doc_id}/delete?reason=`
- `POST /api/admin/kb/import/jobs/{doc_id}/restore`
- `POST /api/admin/kb/import/stage?filename=&revision_of=`
- `GET /api/admin/kb/import/audit?limit=50`
- `GET /api/admin/kb/releases/{release_id}/review/summary`
- `GET /api/admin/kb/releases/{release_id}/review/candidates?status=&type=&risk=&q=&page=`
- `GET /api/admin/kb/releases/{release_id}/review/candidates/{candidate_id}`
- `POST /api/admin/kb/releases/{release_id}/review/decisions`
- `POST /api/admin/kb/releases/{release_id}/review/apply?actor=`
- `GET /api/admin/kb/releases/{release_id}/normalization/review/summary`
- `GET /api/admin/kb/releases/{release_id}/normalization/review/candidates?status=&category=&q=&page=`
- `GET /api/admin/kb/releases/{release_id}/normalization/review/candidates/{candidate_id}`
- `POST /api/admin/kb/releases/{release_id}/normalization/review/decisions`
- `POST /api/admin/kb/releases/{release_id}/normalization/review/apply?actor=`

## 8. 写请求防护与上传审计

- 所有 `/api/admin/` 写请求及角色切换请求会检查 `Origin` 或 `Referer`；存在跨站标记 `Sec-Fetch-Site: cross-site` 时直接拒绝。未携带来源头的命令行或测试客户端保持兼容，Cookie 仍使用 `SameSite=Lax`。
- 上传接口按客户端地址与角色执行进程内滑动窗口限流，默认每分钟 20 次；部署多个 Web worker 时每个进程独立计数，不能把该限制视为集群级配额。
- 每次上传尝试追加一行 JSONL 到 `05_ingest/import_audit.jsonl`，记录时间、客户端、文件名、大小、SHA-256、doc_id、判定结果、限流信息或拒绝原因，不记录 PDF 正文。文件以 `0600` 权限创建，并同时使用进程内锁与 `flock` 追加。
- 管理页“导入任务”面板提供“上传审计”折叠区，可刷新最近 100 条记录并导出 JSONL；页面只展示操作元数据，不提供正文下载。
- 审计日志只用于操作追溯；删除、重试、租约回收和发布仍以登记表、release 校验与发布历史为准。
