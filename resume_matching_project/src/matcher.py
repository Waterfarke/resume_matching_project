"""
matcher.py
匹配引擎模块
功能：
1. 双向 Top-N 匹配（学生→岗位，岗位→学生）
2. 整合推荐理由
3. 输出最终结果文件
"""

import os
import pandas as pd
from typing import Tuple, Optional, List

from src.config import (
    CLEANED_RESUME_PATH, CLEANED_JOB_PATH,
    SCORES_DIR, OUTPUT_DIR, TOP_N, LOGGER
)
from src.utils import ensure_dir, load_csv, save_csv
from src.explainer import RecommendationExplainer


class Matcher:
    """匹配引擎类"""

    def __init__(self, top_n: int = TOP_N):
        self.top_n = top_n
        self.explainer = RecommendationExplainer()

    def load_data(self) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """
        加载所需数据
        Returns:
            (resumes, jobs, dimension_scores)
        """
        LOGGER.info("加载数据...")

        # 加载清洗后的简历和岗位数据
        if not os.path.exists(CLEANED_RESUME_PATH):
            LOGGER.error(f"简历文件不存在: {CLEANED_RESUME_PATH}")
            return None, None, None
        if not os.path.exists(CLEANED_JOB_PATH):
            LOGGER.error(f"岗位文件不存在: {CLEANED_JOB_PATH}")
            return None, None, None

        resumes = load_csv(CLEANED_RESUME_PATH)
        jobs = load_csv(CLEANED_JOB_PATH)

        # 加载评分数据
        scores_path = os.path.join(SCORES_DIR, "dimension_scores.csv")
        if not os.path.exists(scores_path):
            LOGGER.error(f"评分文件不存在: {scores_path}，请先运行 scoring.py")
            return None, None, None

        dimension_scores = load_csv(scores_path)

        if resumes is None or jobs is None or dimension_scores is None:
            return None, None, None

        LOGGER.info(f"数据加载完成: 简历 {len(resumes)} 条, 岗位 {len(jobs)} 条, 评分 {len(dimension_scores)} 条")

        return resumes, jobs, dimension_scores

    def get_student_top_matches(self, dimension_scores: pd.DataFrame) -> pd.DataFrame:
        """
        为每个学生计算 Top-N 岗位推荐
        Args:
            dimension_scores: 评分数据框
        Returns:
            学生视角的 Top-N 匹配结果
        """
        LOGGER.info(f"计算学生视角 Top-{self.top_n} 岗位推荐...")

        results = []

        # 按学生分组
        for resume_id, group in dimension_scores.groupby('resume_id'):
            # 按综合分数降序排序
            group_sorted = group.sort_values('composite_score', ascending=False)

            # 取前 N 个
            top_n = group_sorted.head(self.top_n)

            for rank, (_, row) in enumerate(top_n.iterrows(), 1):
                results.append({
                    'type': 'student_to_job',
                    'source_id': resume_id,
                    'target_id': row['job_id'],
                    'composite_score': row['composite_score'],
                    'rank': rank,
                    'skill_score': row.get('skill_score', 0),
                    'matched_skills': row.get('matched_skills', ''),
                    'missing_skills': row.get('missing_skills', ''),
                    'education_score': row.get('education_score', 0),
                    'experience_score': row.get('experience_score', 0),
                    'city_score': row.get('city_score', 0),
                    'salary_score': row.get('salary_score', 0),
                    'certificate_score': row.get('certificate_score', 0),
                    'tfidf_score': row.get('tfidf_score', 0),
                    'word2vec_score': row.get('word2vec_score', 0)
                })

        df_results = pd.DataFrame(results)
        LOGGER.info(f"学生视角匹配完成，共 {len(df_results)} 条记录")
        return df_results

    def get_job_top_matches(self, dimension_scores: pd.DataFrame) -> pd.DataFrame:
        """
        为每个岗位计算 Top-N 候选人推荐
        Args:
            dimension_scores: 评分数据框
        Returns:
            岗位视角的 Top-N 匹配结果
        """
        LOGGER.info(f"计算岗位视角 Top-{self.top_n} 候选人推荐...")

        results = []

        # 按岗位分组
        for job_id, group in dimension_scores.groupby('job_id'):
            # 按综合分数降序排序
            group_sorted = group.sort_values('composite_score', ascending=False)

            # 取前 N 个
            top_n = group_sorted.head(self.top_n)

            for rank, (_, row) in enumerate(top_n.iterrows(), 1):
                results.append({
                    'type': 'job_to_student',
                    'source_id': job_id,
                    'target_id': row['resume_id'],
                    'composite_score': row['composite_score'],
                    'rank': rank,
                    'skill_score': row.get('skill_score', 0),
                    'matched_skills': row.get('matched_skills', ''),
                    'missing_skills': row.get('missing_skills', ''),
                    'education_score': row.get('education_score', 0),
                    'experience_score': row.get('experience_score', 0),
                    'city_score': row.get('city_score', 0),
                    'salary_score': row.get('salary_score', 0),
                    'certificate_score': row.get('certificate_score', 0),
                    'tfidf_score': row.get('tfidf_score', 0),
                    'word2vec_score': row.get('word2vec_score', 0)
                })

        df_results = pd.DataFrame(results)
        LOGGER.info(f"岗位视角匹配完成，共 {len(df_results)} 条记录")
        return df_results

    def build_explainable_results(self, dimension_scores: pd.DataFrame,
                                  resumes: pd.DataFrame,
                                  jobs: pd.DataFrame) -> pd.DataFrame:
        """
        构建带推荐理由的完整结果
        Args:
            dimension_scores: 评分数据框
            resumes: 简历数据框
            jobs: 岗位数据框
        Returns:
            带推荐理由的完整结果数据框
        """
        LOGGER.info("构建带推荐理由的完整结果...")

        # 添加简历和岗位的基本信息
        result = dimension_scores.copy()

        # 添加学生姓名
        resume_name_map = dict(zip(resumes['resume_id'], resumes['name']))
        result['resume_name'] = result['resume_id'].map(resume_name_map)

        # 添加岗位名称和公司
        job_title_map = dict(zip(jobs['job_id'], jobs['job_title']))
        job_company_map = dict(zip(jobs['job_id'], jobs['company']))
        result['job_title'] = result['job_id'].map(job_title_map)
        result['company'] = result['job_id'].map(job_company_map)

        # 添加学生详细字段（用于推荐理由）
        for field in ['education', 'experience_years', 'city']:
            field_map = dict(zip(resumes['resume_id'], resumes[field]))
            result[f'resume_{field}'] = result['resume_id'].map(field_map)

        # 添加岗位详细字段
        for field in ['required_education', 'min_experience_years', 'city', 'preferred_certificates']:
            field_name = field.replace('required_', '').replace('min_', '')
            field_map = dict(zip(jobs['job_id'], jobs[field]))
            result[f'job_{field_name}'] = result['job_id'].map(field_map)

        # 生成推荐理由
        result = self.explainer.batch_generate(result, resumes, jobs)

        # 按综合分数降序排序
        result = result.sort_values('composite_score', ascending=False).reset_index(drop=True)

        LOGGER.info(f"完整结果构建完成，共 {len(result)} 条记录")
        return result

    def save_results(self, student_matches: pd.DataFrame,
                     job_matches: pd.DataFrame,
                     explainable_results: pd.DataFrame) -> bool:
        """
        保存匹配结果
        Args:
            student_matches: 学生视角匹配结果
            job_matches: 岗位视角匹配结果
            explainable_results: 带推荐理由的完整结果
        Returns:
            是否成功
        """
        ensure_dir(OUTPUT_DIR)

        # 合并学生和岗位视角的匹配结果
        top_matches = pd.concat([student_matches, job_matches], ignore_index=True)

        # 保存 top_matches.csv
        top_matches_path = os.path.join(OUTPUT_DIR, "top_matches.csv")
        if not save_csv(top_matches, top_matches_path):
            return False

        # 保存 explainable_results.csv
        explainable_path = os.path.join(OUTPUT_DIR, "explainable_results.csv")
        if not save_csv(explainable_results, explainable_path):
            return False

        LOGGER.info(f"结果保存完成: {top_matches_path}, {explainable_path}")
        return True

    def run(self) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """
        执行完整的匹配流程
        Returns:
            (student_matches, job_matches, explainable_results)
        """
        LOGGER.info("=" * 60)
        LOGGER.info("开始智能匹配流程")
        LOGGER.info("=" * 60)

        # 1. 加载数据
        resumes, jobs, dimension_scores = self.load_data()
        if resumes is None or jobs is None or dimension_scores is None:
            LOGGER.error("数据加载失败")
            return None, None, None

        # 2. 计算学生视角 Top-N 匹配
        student_matches = self.get_student_top_matches(dimension_scores)

        # 3. 计算岗位视角 Top-N 匹配
        job_matches = self.get_job_top_matches(dimension_scores)

        # 4. 构建带推荐理由的完整结果
        explainable_results = self.build_explainable_results(dimension_scores, resumes, jobs)

        # 5. 保存结果
        if not self.save_results(student_matches, job_matches, explainable_results):
            LOGGER.error("结果保存失败")
            return None, None, None

        # 6. 输出统计信息
        LOGGER.info("=" * 60)
        LOGGER.info("智能匹配完成！")
        LOGGER.info(f"学生视角推荐数: {len(student_matches)}")
        LOGGER.info(f"岗位视角推荐数: {len(job_matches)}")
        LOGGER.info(f"完整结果记录数: {len(explainable_results)}")
        LOGGER.info(f"综合分数范围: [{explainable_results['composite_score'].min():.2f}, "
                    f"{explainable_results['composite_score'].max():.2f}]")

        # 打印示例
        print("\n📋 学生视角 Top 5 推荐示例：")
        print(student_matches[['source_id', 'target_id', 'composite_score', 'rank']].head())

        print("\n📋 岗位视角 Top 5 推荐示例：")
        print(job_matches[['source_id', 'target_id', 'composite_score', 'rank']].head())

        print("\n📋 推荐理由示例：")
        sample = explainable_results.iloc[0]
        print(f"   {sample['resume_name']} → {sample['job_title']} ({sample['company']})")
        print(f"   综合分数: {sample['composite_score']}")
        print(f"   推荐理由: {sample['recommendation_reason'][:150]}...")

        return student_matches, job_matches, explainable_results


def main():
    """主函数"""
    matcher = Matcher()
    result = matcher.run()

    if result[0] is not None:
        print("\n✅ 智能匹配成功完成！")
        print(f"   输出文件: {OUTPUT_DIR}/top_matches.csv")
        print(f"   输出文件: {OUTPUT_DIR}/explainable_results.csv")
    else:
        print("\n❌ 智能匹配失败！")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())