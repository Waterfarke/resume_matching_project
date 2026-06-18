"""
student_view.py
学生求职匹配视角页面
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

def plot_skill_comparison(matched_skills, missing_skills, title="技能匹配分析", key_suffix=""):
    """
    绘制技能匹配对比图
    Args:
        matched_skills: 匹配的技能列表
        missing_skills: 缺失的技能列表
        title: 图表标题
        key_suffix: 唯一标识后缀
    """
    import plotly.graph_objects as go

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

    # 使用唯一 key
    st.plotly_chart(fig, use_container_width=True, key=f"skill_chart_{key_suffix}")

    # 显示技能详情
    col1, col2 = st.columns(2)
    with col1:
        if matched_skills:
            st.success(f"✅ 匹配技能 ({matched_count})")
            st.write("、".join(matched_skills[:10]))
        else:
            st.info("暂无匹配技能")

    with col2:
        if missing_skills:
            st.error(f"❌ 缺失技能 ({missing_count})")
            st.write("、".join(missing_skills[:10]))
        else:
            st.success("无缺失技能")


def show_student_view(resumes_df, top_matches_df, explainable_df):
    """
    显示学生求职匹配视角
    """
    st.header("🎓 学生求职匹配")
    st.markdown("---")

    # 获取学生列表
    student_list = resumes_df[['resume_id', 'name']].drop_duplicates().to_dict('records')
    student_options = {f"{s['name']} ({s['resume_id']})": s['resume_id'] for s in student_list}

    # 侧边栏筛选
    with st.sidebar:
        st.subheader("筛选条件")
        selected_student_display = st.selectbox(
            "选择学生",
            options=list(student_options.keys()),
            help="选择要查看推荐结果的学生",
            key="student_select"
        )
        selected_student_id = student_options[selected_student_display]

        top_n = st.slider(
            "推荐数量 (TOP-N)",
            min_value=1,
            max_value=10,
            value=5,
            help="选择要显示的推荐岗位数量",
            key="student_top_n_slider"
        )

    # 获取该学生的信息
    student_info = resumes_df[resumes_df['resume_id'] == selected_student_id].iloc[0]

    # 显示学生基本信息
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("姓名", student_info['name'])
    with col2:
        st.metric("学历", student_info['education'])
    with col3:
        exp_years = student_info['experience_years']
        if pd.isna(exp_years):
            exp_years = 0
        st.metric("经验年限", f"{int(exp_years)} 年")
    with col4:
        st.metric("期望城市", student_info['city'])

    st.markdown("---")

    # 获取该学生的 TOP-N 岗位推荐
    student_top = top_matches_df[
        (top_matches_df['type'] == 'student_to_job') &
        (top_matches_df['source_id'] == selected_student_id)
    ].head(top_n)

    if student_top.empty:
        st.warning(f"未找到 {student_info['name']} 的岗位推荐结果")
        return

    # 获取该学生的完整评分数据
    student_scores = explainable_df[explainable_df['resume_id'] == selected_student_id]

    # 显示推荐列表
    st.subheader(f"📋 TOP-{top_n} 岗位推荐")

    for idx, (_, row) in enumerate(student_top.iterrows(), 1):
        expander_key = f"student_expander_{selected_student_id}_{row['target_id']}"
        with st.expander(f"{idx}. {row['target_id']} - 综合分数: {row['composite_score']:.1f}", key=expander_key):
            detail = student_scores[student_scores['job_id'] == row['target_id']]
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
                    chart_key = f"dimension_chart_{selected_student_id}_{row['target_id']}"
                    plot_dimension_scores(scores_dict, f"{row['target_id']} 各维度分数", key=chart_key)

                with col2:
                    st.write("**🔧 技能匹配分析**")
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

                    plot_skill_comparison(matched, missing, key_suffix=f"{selected_student_id}_{row['target_id']}")

                st.write("**💡 推荐理由**")
                reason = detail_row.get('recommendation_reason', '暂无推荐理由')
                if pd.isna(reason):
                    reason = '暂无推荐理由'
                st.info(reason)

    # 全局分数对比
    st.subheader("📊 岗位匹配对比")

    compare_df = student_top[['target_id', 'composite_score']].copy()
    if not compare_df.empty:
        fig = px.bar(
            compare_df,
            x='target_id',
            y='composite_score',
            title='各岗位综合匹配分数对比',
            color='composite_score',
            color_continuous_scale='RdYlGn',
            range_color=[0, 100],
            text='composite_score'
        )
        fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        fig.update_layout(height=400, yaxis_title='综合分数', xaxis_title='岗位ID')
        st.plotly_chart(fig, use_container_width=True, key=f"compare_chart_{selected_student_id}")

    # 下载功能
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        download_df = student_top[['target_id', 'composite_score', 'rank']].copy()
        csv = download_df.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            label="📥 下载推荐结果 (CSV)",
            data=csv,
            file_name=f"{student_info['name']}_岗位推荐.csv",
            mime="text/csv",
            key=f"download_top_{selected_student_id}"
        )

    with col2:
        if not student_scores.empty:
            csv_full = student_scores.to_csv(index=False).encode('utf-8-sig')
            st.download_button(
                label="📥 下载完整评分 (CSV)",
                data=csv_full,
                file_name=f"{student_info['name']}_完整评分.csv",
                mime="text/csv",
                key=f"download_full_{selected_student_id}"
            )