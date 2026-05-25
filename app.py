"""
客服 SOP 知识库问答 Demo

一个轻量级 RAG 原型：默认使用本地 TF-IDF 检索 + 模板生成答案，
不依赖外部 API Key，适合面试现场稳定演示。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="客服 SOP 知识库问答",
    page_icon="KB",
    layout="wide",
    initial_sidebar_state="expanded",
)


@dataclass
class KnowledgeChunk:
    source: str
    title: str
    text: str


DEFAULT_KNOWLEDGE = [
    KnowledgeChunk(
        "退改签 SOP",
        "退票诉求处理原则",
        "当用户提出退票诉求时，客服需先确认订单状态、航班状态、票规类型和是否涉及航变。若为自愿退票，需按票规说明手续费；若为非自愿退票，需核实航变、取消、延误等证据，并优先引导用户提交相关材料。",
    ),
    KnowledgeChunk(
        "退改签 SOP",
        "改签诉求处理原则",
        "当用户提出改签诉求时，客服需确认原航班信息、目标航班、舱位价格差、航司改签规则和用户可接受时间。若目标航班无票或价格变动，应明确告知限制并提供替代方案。",
    ),
    KnowledgeChunk(
        "风险预警 SOP",
        "舆情风险识别",
        "出现民航局、12315、媒体曝光、微博投诉、集体维权、律师函等关键词时，应将事件标记为高风险。客服需避免情绪化表达，优先安抚用户，并同步主管介入评估是否升级处理。",
    ),
    KnowledgeChunk(
        "风险预警 SOP",
        "批量异常识别",
        "短时间内多个用户反馈相同航班、相同商家、相同物流节点或相同错误提示时，需判断是否为批量异常。处理动作包括聚合样本、定位共同特征、评估影响面、建立临时处理规则并同步一线话术。",
    ),
    KnowledgeChunk(
        "质检标准",
        "识别需求",
        "客服首先需要复述并确认用户核心诉求，避免直接给方案但没有确认问题。高质量表达应包含用户问题、订单或服务对象、用户希望达成的结果。",
    ),
    KnowledgeChunk(
        "质检标准",
        "有效共情",
        "有效共情不是简单说抱歉，而是结合用户处境表达理解。例如用户因航班取消影响行程，应回应其时间损失、情绪压力和后续安排不确定性。",
    ),
    KnowledgeChunk(
        "质检标准",
        "达成一致",
        "服务过程需要和用户就处理方案达成明确一致，包括退款、补偿、改签、等待回电或升级处理等。若用户未确认接受方案，应继续解释并记录分歧点。",
    ),
    KnowledgeChunk(
        "质检标准",
        "承诺回复",
        "需要后续跟进的服务场景，客服应给出明确的回复时间、处理节点和联系方式。只说稍后处理但没有时间承诺，属于闭环不完整。",
    ),
    KnowledgeChunk(
        "摘要规范",
        "服务事件摘要字段",
        "结构化摘要应包含事件类型、用户诉求、关键事实、已处理动作、当前状态、待跟进事项和风险等级。摘要应避免冗余聊天内容，保留可供复盘和交接的信息。",
    ),
    KnowledgeChunk(
        "摘要规范",
        "高风险摘要要求",
        "高风险事件摘要必须写明风险触发原因，例如监管投诉、媒体曝光、批量反馈、特殊身份或金额争议，并标注建议升级处理的对象和时限。",
    ),
]


SAMPLE_QUESTIONS = [
    "用户说要投诉到民航局，客服应该怎么处理？",
    "怎么判断一个客诉是不是批量异常？",
    "客服对话质检里，承诺回复应该怎么判断？",
    "服务事件摘要应该包含哪些字段？",
    "用户要退票，客服第一步应该确认什么？",
]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def split_uploaded_text(raw_text: str, source: str) -> list[KnowledgeChunk]:
    paragraphs = [normalize_text(p) for p in re.split(r"\n\s*\n|(?<=。)", raw_text) if normalize_text(p)]
    chunks: list[KnowledgeChunk] = []
    for index, paragraph in enumerate(paragraphs, start=1):
        if len(paragraph) < 12:
            continue
        chunks.append(KnowledgeChunk(source, f"上传片段 {index}", paragraph))
    return chunks


def build_dataframe(chunks: Iterable[KnowledgeChunk]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source": chunk.source,
                "title": chunk.title,
                "text": chunk.text,
                "display": f"{chunk.source}｜{chunk.title}：{chunk.text}",
            }
            for chunk in chunks
        ]
    )


def retrieve(query: str, df: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
    corpus = df["display"].tolist()
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    matrix = vectorizer.fit_transform(corpus + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    result = df.copy()
    result["score"] = scores
    return result.sort_values("score", ascending=False).head(top_k)


def generate_answer(query: str, hits: pd.DataFrame) -> str:
    if hits.empty or hits["score"].max() <= 0:
        return "知识库中没有检索到足够相关的内容。建议补充 SOP、规则说明或历史案例后再查询。"

    best_titles = "、".join(hits["title"].head(3).tolist())
    evidence = "\n".join(
        f"- {row.title}：{row.text}" for row in hits.itertuples(index=False)
    )
    return (
        f"根据知识库中与“{query}”最相关的内容，建议优先参考：{best_titles}。\n\n"
        f"可执行回答：\n"
        f"1. 先确认用户问题的事件类型、影响范围和风险等级。\n"
        f"2. 如果涉及监管投诉、媒体曝光、批量异常或明确时限承诺，应按高风险/需升级场景处理。\n"
        f"3. 输出方案时需要说明依据、下一步动作和回复时限，保证服务闭环。\n\n"
        f"引用依据：\n{evidence}"
    )


def render_header():
    st.title("客服 SOP 知识库问答")
    st.caption("轻量 RAG 原型 | 默认无需 API Key | 文档切分 → 检索 → 引用依据 → 结构化回答")
    st.info(
        "面试展示建议：先用内置 SOP 问一个风险或质检问题，展示检索来源和回答；再说明后续可接入向量数据库和大模型生成。"
    )


def render_sidebar() -> list[KnowledgeChunk]:
    st.sidebar.header("知识库")
    st.sidebar.caption("默认内置模拟 SOP，可上传补充知识文本。")

    chunks = list(DEFAULT_KNOWLEDGE)
    uploaded = st.sidebar.file_uploader("上传 SOP / 规则文本", type=["txt", "md"])
    if uploaded is not None:
        raw = uploaded.read().decode("utf-8", errors="ignore")
        extra_chunks = split_uploaded_text(raw, uploaded.name)
        chunks.extend(extra_chunks)
        st.sidebar.success(f"已添加 {len(extra_chunks)} 个上传片段")

    st.sidebar.metric("知识片段", len(chunks))
    st.sidebar.markdown("**内置来源**")
    for source in sorted({chunk.source for chunk in chunks}):
        st.sidebar.write(f"- {source}")
    return chunks


def main():
    render_header()
    chunks = render_sidebar()
    df = build_dataframe(chunks)

    left, right = st.columns([2, 1])
    with left:
        st.subheader("提问")
        sample = st.selectbox("选择示例问题", ["自定义输入"] + SAMPLE_QUESTIONS)
        default_query = "" if sample == "自定义输入" else sample
        query = st.text_area("输入你想查询的服务规则问题", value=default_query, height=100)
        top_k = st.slider("检索片段数", min_value=1, max_value=5, value=3)

        if st.button("检索并生成回答", type="primary", disabled=not query.strip()):
            hits = retrieve(query, df, top_k=top_k)
            answer = generate_answer(query, hits)
            st.session_state["last_hits"] = hits
            st.session_state["last_answer"] = answer
            st.session_state["last_query"] = query

    with right:
        st.subheader("RAG 流程")
        st.markdown(
            """
            1. 文档切分：把 SOP 拆成可检索片段  
            2. 检索召回：用 TF-IDF 找相关规则  
            3. 引用依据：展示来源、标题和相似度  
            4. 生成回答：按服务处理逻辑组织答案  
            """
        )
        st.caption("当前版本用 TF-IDF 做稳定兜底，后续可替换为 Embedding + 向量数据库 + LLM。")

    if "last_answer" in st.session_state:
        st.divider()
        st.subheader("回答")
        st.markdown(st.session_state["last_answer"])

        st.subheader("检索依据")
        hits = st.session_state["last_hits"].copy()
        hits["score"] = hits["score"].map(lambda value: f"{value:.3f}")
        st.dataframe(hits[["source", "title", "score", "text"]], use_container_width=True, height=280)

        export = {
            "question": st.session_state["last_query"],
            "answer": st.session_state["last_answer"],
            "references": hits[["source", "title", "score", "text"]].to_dict("records"),
        }
        st.download_button(
            "下载问答记录 JSON",
            data=pd.Series(export).to_json(force_ascii=False, indent=2),
            file_name="rag_qa_record.json",
            mime="application/json",
        )

    st.divider()
    st.subheader("知识库预览")
    st.dataframe(df[["source", "title", "text"]], use_container_width=True, height=260)


if __name__ == "__main__":
    main()
