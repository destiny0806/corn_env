# -*- coding: utf-8 -*-
"""
Clean KG pipeline package.

核心约定：
- doc_id: 全局整数，从 1 开始
- chunk_id: 每篇文档内整数，从 1 开始
- keypoint_id: 每个 chunk 内整数，从 1 开始
- evidence_id: 每个 keypoint 内整数，从 1 开始
- triple_id: 每条 evidence 内整数，从 1 开始
- fact_id: 归一化事实全局整数，从 1 开始

组合 ID:
- chunk_uid: doc_id_chunk_id
- keypoint_uid: doc_id_chunk_id_keypoint_id
- evidence_uid: doc_id_chunk_id_keypoint_id_evidence_id
- triple_uid: doc_id_chunk_id_keypoint_id_evidence_id_triple_id
"""
