# R13 层级证据检索

Web 问答入口固定使用 R13，不再提供 VKP 或其他检索模式入口。

## 冻结配置

```text
KG_VECTOR_ROUTES=direct,section
KG_VECTOR_VARIANTS=full
KG_VECTOR_CONSENSUS=0
KG_VECTOR_SLOT_RERANK=0
KG_VECTOR_CONDITION_MODE=off
KG_GRAPH_COVERAGE=0
KG_FUSION_MODE=simple_rrf
view_top_k=20
final_top_k=10
sub_questions=off
```

`webapp/server.py` 在导入检索模块前冻结这些检索开关，避免旧 `.env`
中的 VKP、Keypoint 或条件重排配置改变 Web 主结果。Milvus、BGE 模型、
数据目录和 LLM 凭据仍由部署环境提供，不在代码中硬编码。

## 检索流程

```text
question
  -> plan
  -> vector_view
       -> direct evidence ANN
       -> chunk ANN -> section anchor -> evidence
       -> merge / deduplicate -> top-20
  -> simple RRF -> top-10
  -> audit
  -> answer synthesis
```

`direct,section` 是 `VectorViewRetriever` 内部的两条候选发现路线，
不是两个独立视图。旧 KG View、Path View 和 Keypoint 路线仍保留在代码中
以便历史实验复现，但 Web 管线只初始化 `vector_view`。

## 验证

```bash
python -m py_compile webapp/server.py \
  online/agentic_retrieval/step_09_pipeline.py \
  online/agentic_retrieval/views/step_03_vector_view.py
node --check webapp/static/app.js
python -m unittest discover -s tests -v
```

`tests/test_r13_mode.py` 会检查默认模式、旧模式拒绝、前端入口和
向量视图的单检索器初始化。
