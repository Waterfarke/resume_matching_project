"""
job_view.py
岗位招聘筛选视角页面
"""

import sys
import os
import streamlit as st
import pandas as pd
import plotly.express as px

# 添加路径
PROJECT_ROOT = "/home/aodiary/PycharmProjects/resume_matching_project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "app"))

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


def show_job_view(jobs_df, top_matches_df, explainable_df):
    """
    显示岗位招聘筛选视角
    """
    st.header("🏢 岗位招聘筛选")
    st.markdown("---")

    # 获取岗位列表
    job_list = jobs_df[['job_id', 'job_title', 'company']].drop_duplicates().to_dict('records')
    job_options = {f"{j['job_title']} ({j['company']})": j['job_id'] for j in job_list}

    # 侧边栏筛选
    with st.sidebar:
        st.subheader("筛选条件")
        selected_job_display = st.selectbox(
            "选择岗位",
            options=list(job_options.keys()),
            help="选择要查看候选人推荐的岗位",
            key="job_select"
        )
        selected_job_id = job_options[selected_job_display]

        top_n = st.slider(
            "推荐数量 (TOP-N)",
            min_value=1,
            max_value=10,
            value=5,
            help="选择要显示的候选人数量",
            key="job_top_n_slider"
        )

    # 获取该岗位的信息
    job_info = jobs_df[jobs_df['job_id'] == selected_job_id].iloc[0]

    # 显示岗位基本信息
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("岗位名称", job_info['job_title'])
    with col2:
        st.metric("公司", job_info['company'])
    with col3:
        st.metric("最低学历", job_info['required_education'])
    with col4:
        st.metric("工作城市", job_info['city'])

    st.markdown("---")

    # 显示岗位技能要求
    st.subheader("🔧 岗位技能要求")
    skills = job_info.get('required_skills', '')
    if skills and not pd.isna(skills):
        skill_list = [s.strip() for s in str(skills).split(';') if s.strip()]
        st.write("、".join(skill_list))
    else:
        st.info("无特殊技能要求")

    st.markdown("---")

    # 获取该岗位的 TOP-N 候选人
    job_top = top_matches_df[
        (top_matches_df['type'] == 'job_to_student') &
        (top_matches_df['source_id'] == selected_job_id)
    ].head(top_n)

    if job_top.empty:
        st.warning(f"未找到 {job_info['job_title']} 的候选人推荐结果")
        return

    # 获取该岗位的完整评分数据
    job_scores = explainable_df[explainable_df['job_id'] == selected_job_id]

    # 显示候选人列表
    st.subheader(f"📋 TOP-{top_n} 候选人推荐")

    for idx, (_, row) in enumerate(job_top.iterrows(), 1):
        expander_key = f"job_expander_{selected_job_id}_{row['target_id']}"
        with st.expander(f"{idx}. {row['target_id']} - 综合分数: {row['composite_score']:.1f}", key=expander_key):
            detail = job_scores[job_scores['resume_id'] == row['target_id']]
            if not detail.empty:
                detail_row = detail.iloc[0]

                col1, col2 = st.columns(2)
                with col1:
                    st.write("**📊 各维度分数**")
                    scores_dict = {
                        '技能匹配': float(detail_row.get('skill_score', 0)) if not pd.isna(detail_row.get('skill_score', 0)) else 0,
                        '学历匹配': float(detail_row.get('education_score', 0)) if not pd.isna(detail_row.get('education_score', 0)) else 0,
                        '经验匹配': float(detail_row.get('experience_score', 0)) if not pd.isna(detail_row.get('experience_score', 0)) else 0,
                        '城市匹配': float(detail_row.get('city_score', 0)) if not pd.isna(detail_row.get('city_score', 0)) else 0,
                        '薪资匹配': float(detail_row.get('salary_score', 0)) if not pd.isna(detail_row.get('salary_score', 0)) else 0,
                        '证书匹配': float(detail_row.get('certificate_score', 0)) if not pd.isna(detail_row.get('certificate_score', 0)) else 0
                    }
                    chart_key = f"job_dimension_chart_{selected_job_id}_{row['target_id']}"
                    plot_dimension_scores(scores_dict, f"{row['target_id']} 各维度分数", key=chart_key)

                with col2:
                    st.write("**🔧 技能匹配详情**")
                    matched_val = detail_row.get('matched_skills', '')
                    if pd.isna(matched_val) or matched_val is None:
                        matched = []
                    else:
                        matched = str(matched_val).split(';') if matched_val else []

                    missing_val = detail_row.get('missing_skills', '')
                    if pd.isna(missing_val) or missing_val is None:
                        missing = []
                    else:
                        missing = str(missing_val).split(';') if missing_val else []

                    if matched:
                        st.success(f"✅ 匹配技能 ({len(matched)})")
                        st.write("、".join(matched))
                    else:
                        st.info("暂无匹配技能")

                    if missing:
                        st.error(f"❌ 缺失技能 ({len(missing)})")
                        st.write("、".join(missing))

                st.write("**💡 推荐理由**")
                reason = detail_row.get('recommendation_reason', '暂无推荐理由')
                if pd.isna(reason):
                    reason = '暂无推荐理由'
                st.info(reason)

    # 全局分数对比
    st.subheader("📊 候选人匹配对比")

    compare_df = job_top[['target_id', 'composite_score']].copy()
    if not compare_df.empty:
        resume_names = explainable_df[['resume_id', 'resume_name']].drop_duplicates()
        compare_df = compare_df.merge(resume_names, left_on='target_id', right_on='resume_id', how='left')
        compare_df['display'] = compare_df['resume_name'] + ' (' + compare_df['target_id'] + ')'

        fig = px.bar(
            compare_df,
            x='display',
            y='composite_score',
            title='各候选人综合匹配分数对比',
            color='composite_score',
            color_continuous_scale='RdYlGn',
            range_color=[0, 100],
            text='composite_score'
        )
        fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        fig.update_layout(height=400, yaxis_title='综合分数', xaxis_title='候选人')
        st.plotly_chart(fig, use_container_width=True, key=f"job_compare_chart_{selected_job_id}")

    # 下载功能
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        download_df = job_top[['target_id', 'composite_score', 'rank']].copy()
        csv = download_df.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            label="📥 下载候选人推荐 (CSV)",
            data=csv,
            file_name=f"{job_info['job_title']}_候选人推荐.csv",
            mime="text/csv",
            key=f"job_download_top_{selected_job_id}"
        )

    with col2:
        if not job_scores.empty:
            csv_full = job_scores.to_csv(index=False).encode('utf-8-sig')
            st.download_button(
                label="📥 下载完整评分 (CSV)",
                data=csv_full,
                file_name=f"{job_info['job_title']}_完整评分.csv",
                mime="text/csv",
                key=f"job_download_full_{selected_job_id}"
            )