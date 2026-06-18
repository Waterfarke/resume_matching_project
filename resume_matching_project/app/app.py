"""
app.py
Streamlit 可视化应用主入口
终端运行 PYTHONPATH=. streamlit run app/app.py
"""

import sys
import os

# ========== 将项目根目录添加到 Python 路径 ==========
PROJECT_ROOT = "/home/aodiary/PycharmProjects/resume_matching_project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
from src.config import OUTPUT_DIR
from src.utils import load_csv

# ==================== 页面配置 ====================
st.set_page_config(
    page_title="简历-岗位智能匹配系统",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================== 数据加载（带缓存） ====================

@st.cache_data(ttl=3600)
def load_resumes():
    """加载简历数据"""
    path = os.path.join(OUTPUT_DIR, "cleaned", "cleaned_resumes.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = load_csv(path)
    return df if df is not None else pd.DataFrame()


@st.cache_data(ttl=3600)
def load_jobs():
    """加载岗位数据"""
    path = os.path.join(OUTPUT_DIR, "cleaned", "cleaned_jobs.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = load_csv(path)
    return df if df is not None else pd.DataFrame()


@st.cache_data(ttl=3600)
def load_top_matches():
    """加载 TOP 匹配结果"""
    path = os.path.join(OUTPUT_DIR, "top_matches.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = load_csv(path)
    return df if df is not None else pd.DataFrame()


@st.cache_data(ttl=3600)
def load_explainable_results():
    """加载带推荐理由的完整结果"""
    path = os.path.join(OUTPUT_DIR, "explainable_results.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = load_csv(path)
    return df if df is not None else pd.DataFrame()


# ==================== 主函数 ====================

def main():
    """主函数"""
    st.title("🎯 简历-岗位智能匹配系统")
    st.caption("基于 TF-IDF + Word2Vec 双算法的智能匹配引擎")

    # 侧边栏
    with st.sidebar:
        st.markdown("## 系统导航")

        page = st.radio(
            "选择视角",
            ["🎓 学生求职匹配", "🏢 岗位招聘筛选"],
            index=0,
            key="main_page_select"
        )

        st.markdown("---")
        st.markdown("### 📊 系统状态")

        resumes = load_resumes()
        jobs = load_jobs()
        top_matches = load_top_matches()

        if len(resumes) > 0:
            st.success(f"✅ 简历数据: {len(resumes)} 条")
        else:
            st.error("❌ 简历数据加载失败")

        if len(jobs) > 0:
            st.success(f"✅ 岗位数据: {len(jobs)} 条")
        else:
            st.error("❌ 岗位数据加载失败")

        if len(top_matches) > 0:
            st.success(f"✅ 匹配结果: {len(top_matches)} 条")
        else:
            st.warning("⚠️ 匹配结果为空，请先运行流水线")

    resumes = load_resumes()
    jobs = load_jobs()
    top_matches = load_top_matches()
    explainable = load_explainable_results()

    if len(resumes) == 0 or len(jobs) == 0:
        st.error("数据加载失败，请确保已运行流水线生成结果文件")
        st.info("运行命令: python run_pipeline.py")
        return

    if page == "🎓 学生求职匹配":
        from pages.student_view import show_student_view
        show_student_view(resumes, top_matches, explainable)
    else:
        from pages.job_view import show_job_view
        show_job_view(jobs, top_matches, explainable)


if __name__ == "__main__":
    main()