"""
charts.py
可视化图表组件
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_dimension_scores(scores_dict: dict, title: str = "各维度匹配分数", key: str = ""):
    """
    绘制各维度分数柱状图
    Args:
        scores_dict: 维度名称 -> 分数的字典
        title: 图表标题
        key: 唯一标识符
    """
    if not scores_dict:
        st.warning("暂无分数数据")
        return

    # 创建 DataFrame
    df = pd.DataFrame({
        '维度': list(scores_dict.keys()),
        '分数': list(scores_dict.values())
    })

    fig = px.bar(
        df,
        x='维度',
        y='分数',
        title=title,
        color='分数',
        color_continuous_scale='RdYlGn',
        range_color=[0, 100],
        text='分数'
    )

    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    fig.update_layout(
        height=400,
        yaxis_title='分数 (0-100)',
        xaxis_title='',
        showlegend=False
    )

    unique_key = f"dimension_scores_{key}" if key else None
    st.plotly_chart(fig, use_container_width=True, key=unique_key)


def plot_skill_comparison(matched_skills: list, missing_skills: list, title: str = "技能匹配分析"):
    """
    绘制技能匹配对比图
    Args:
        matched_skills: 匹配的技能列表
        missing_skills: 缺失的技能列表
        title: 图表标题
    """
    matched_count = len(matched_skills)
    missing_count = len(missing_skills)
    total = matched_count + missing_count

    if total == 0:
        st.info("暂无技能数据")
        return

    # 创建饼图
    fig = go.Figure(data=[go.Pie(
        labels=['匹配的技能', '缺失的技能'],
        values=[matched_count, missing_count],
        hole=0.4,
        marker_colors=['#2ecc71', '#e74c3c'],
        textinfo='label+percent',
        textposition='auto'
    )])

    fig.update_layout(
        title=title,
        height=350,
        annotations=[dict(text=f'共{total}项', x=0.5, y=0.5, font_size=16, showarrow=False)]
    )

    st.plotly_chart(fig, use_container_width=True)

    # 显示技能详情
    col1, col2 = st.columns(2)
    with col1:
        if matched_skills:
            st.success(f"✅ 匹配技能 ({matched_count})")
            st.write("、".join(matched_skills))
        else:
            st.info("暂无匹配技能")

    with col2:
        if missing_skills:
            st.error(f"❌ 缺失技能 ({missing_count})")
            st.write("、".join(missing_skills))
        else:
            st.success("无缺失技能")


def plot_top_results(df: pd.DataFrame, x_col: str, y_col: str, text_col: str, title: str):
    """
    绘制 TOP-N 结果柱状图
    Args:
        df: 结果 DataFrame
        x_col: X轴列名（如 'job_title' 或 'resume_name'）
        y_col: Y轴列名（如 'composite_score'）
        text_col: 显示文本列名
        title: 图表标题
    """
    if df.empty:
        st.warning("暂无数据")
        return

    fig = px.bar(
        df,
        x=x_col,
        y=y_col,
        title=title,
        color=y_col,
        color_continuous_scale='RdYlGn',
        range_color=[0, 100],
        text=text_col
    )

    fig.update_traces(textposition='outside')
    fig.update_layout(
        height=400,
        yaxis_title='综合匹配分数',
        xaxis_title='',
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)