"""
scoring.py
多维评分模块
功能：
1. 技能匹配分（简历技能与岗位技能的交集比例）
2. 学历匹配分（是否满足最低学历要求）
3. 经验匹配分（是否满足最低经验要求）
4. 城市匹配分（期望城市与工作城市是否一致）
5. 薪资匹配分（岗位薪资是否达到学生期望）
6. 证书匹配分（学生证书是否满足岗位偏好）
7. 综合权重评分（加权计算最终匹配分数）
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Optional, List, Dict, Any

from src.config import (
    CLEANED_RESUME_PATH, CLEANED_JOB_PATH,
    SCORES_DIR, SCORE_WEIGHTS, EDUCATION_LEVEL,
    SALARY_MATCH_RULES, CITY_MATCH_SCORE, CITY_MISMATCH_SCORE,
    EXPERIENCE_MATCH_SCORE, EXPERIENCE_MISMATCH_SCORE,
    EDUCATION_MATCH_SCORE, EDUCATION_MISMATCH_SCORE,
    CERTIFICATE_STRICT_MODE, LOGGER
)
from src.utils import (
    ensure_dir, load_csv, save_csv, split_and_clean
)


class SkillScorer:
    """技能匹配评分"""

    @staticmethod
    def parse_skills(skills_str: str) -> set:
        """
        解析技能字符串为集合
        Args:
            skills_str: 分号分隔的技能字符串，如 "Python;SQL;数据分析"
        Returns:
            技能集合
        """
        if not skills_str or pd.isna(skills_str):
            return set()
        return set(split_and_clean(skills_str))

    @staticmethod
    def compute_score(resume_skills: set, job_skills: set) -> Tuple[float, set, set]:
        """
        计算技能匹配分数
        Args:
            resume_skills: 简历技能集合
            job_skills: 岗位技能集合
        Returns:
            (分数, 匹配的技能集合, 缺失的技能集合)
        """
        if not job_skills:
            # 岗位无技能要求，给满分
            return 100.0, set(), set()

        if not resume_skills:
            # 简历无技能，给0分
            return 0.0, set(), job_skills

        matched = resume_skills & job_skills
        missing = job_skills - resume_skills

        # 技能匹配分数 = 匹配数量 / 岗位技能总数 × 100
        score = (len(matched) / len(job_skills)) * 100
        score = round(score, 2)

        return score, matched, missing

    def score_all(self, resumes: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
        """
        批量计算所有简历-岗位的技能匹配分数
        Args:
            resumes: 简历数据
            jobs: 岗位数据
        Returns:
            技能评分结果 DataFrame
        """
        LOGGER.info("计算技能匹配分数...")

        results = []

        for _, resume in resumes.iterrows():
            resume_id = resume['resume_id']
            resume_skills = self.parse_skills(resume.get('skills', ''))

            for _, job in jobs.iterrows():
                job_id = job['job_id']
                job_skills = self.parse_skills(job.get('required_skills', ''))

                score, matched, missing = self.compute_score(resume_skills, job_skills)

                results.append({
                    'resume_id': resume_id,
                    'job_id': job_id,
                    'skill_score': score,
                    'matched_skills': ';'.join(sorted(matched)) if matched else '',
                    'missing_skills': ';'.join(sorted(missing)) if missing else ''
                })

        df_results = pd.DataFrame(results)
        LOGGER.info(f"技能匹配计算完成，共 {len(df_results)} 条记录")
        return df_results


class EducationScorer:
    """学历匹配评分"""

    @staticmethod
    def get_education_level(education: str) -> int:
        """
        获取学历等级
        Args:
            education: 学历字符串
        Returns:
            学历等级（大专=1，本科=2，硕士=3，博士=4），未知返回0
        """
        if not education or pd.isna(education):
            return 0
        edu_str = str(education).strip()
        return EDUCATION_LEVEL.get(edu_str, 0)

    @staticmethod
    def compute_score(resume_education: str, job_education: str) -> float:
        """
        计算学历匹配分数
        Args:
            resume_education: 简历学历
            job_education: 岗位最低学历要求
        Returns:
            分数：满足要求100分，不满足0分
        """
        resume_level = EducationScorer.get_education_level(resume_education)
        job_level = EducationScorer.get_education_level(job_education)

        if resume_level == 0 or job_level == 0:
            # 无法判断时给中等分数
            return 50.0

        if resume_level >= job_level:
            return float(EDUCATION_MATCH_SCORE)
        else:
            return float(EDUCATION_MISMATCH_SCORE)

    def score_all(self, resumes: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
        """
        批量计算学历匹配分数
        """
        LOGGER.info("计算学历匹配分数...")

        results = []

        for _, resume in resumes.iterrows():
            resume_id = resume['resume_id']
            resume_education = resume.get('education', '')

            for _, job in jobs.iterrows():
                job_id = job['job_id']
                job_education = job.get('required_education', '')

                score = self.compute_score(resume_education, job_education)

                results.append({
                    'resume_id': resume_id,
                    'job_id': job_id,
                    'education_score': score
                })

        df_results = pd.DataFrame(results)
        LOGGER.info(f"学历匹配计算完成，共 {len(df_results)} 条记录")
        return df_results


class ExperienceScorer:
    """经验匹配评分"""

    @staticmethod
    def compute_score(resume_years: int, job_years: int) -> float:
        """
        计算经验匹配分数
        Args:
            resume_years: 简历经验年限
            job_years: 岗位最低经验要求
        Returns:
            分数：满足要求100分，不满足0分
        """
        try:
            resume_years = int(resume_years) if not pd.isna(resume_years) else 0
            job_years = int(job_years) if not pd.isna(job_years) else 0
        except (ValueError, TypeError):
            resume_years = 0
            job_years = 0

        if resume_years >= job_years:
            return float(EXPERIENCE_MATCH_SCORE)
        else:
            return float(EXPERIENCE_MISMATCH_SCORE)

    def score_all(self, resumes: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
        """
        批量计算经验匹配分数
        """
        LOGGER.info("计算经验匹配分数...")

        results = []

        for _, resume in resumes.iterrows():
            resume_id = resume['resume_id']
            resume_years = resume.get('experience_years', 0)

            for _, job in jobs.iterrows():
                job_id = job['job_id']
                job_years = job.get('min_experience_years', 0)

                score = self.compute_score(resume_years, job_years)

                results.append({
                    'resume_id': resume_id,
                    'job_id': job_id,
                    'experience_score': score
                })

        df_results = pd.DataFrame(results)
        LOGGER.info(f"经验匹配计算完成，共 {len(df_results)} 条记录")
        return df_results


class CityScorer:
    """城市匹配评分"""

    @staticmethod
    def compute_score(resume_city: str, job_city: str) -> float:
        """
        计算城市匹配分数（严格匹配）
        Args:
            resume_city: 简历期望城市
            job_city: 岗位工作城市
        Returns:
            分数：相同100分，不同0分
        """
        if not resume_city or not job_city or pd.isna(resume_city) or pd.isna(job_city):
            return CITY_MISMATCH_SCORE

        resume_city = str(resume_city).strip()
        job_city = str(job_city).strip()

        if resume_city == job_city:
            return float(CITY_MATCH_SCORE)
        else:
            return float(CITY_MISMATCH_SCORE)

    def score_all(self, resumes: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
        """
        批量计算城市匹配分数
        """
        LOGGER.info("计算城市匹配分数...")

        results = []

        for _, resume in resumes.iterrows():
            resume_id = resume['resume_id']
            resume_city = resume.get('city', '')

            for _, job in jobs.iterrows():
                job_id = job['job_id']
                job_city = job.get('city', '')

                score = self.compute_score(resume_city, job_city)

                results.append({
                    'resume_id': resume_id,
                    'job_id': job_id,
                    'city_score': score
                })

        df_results = pd.DataFrame(results)
        LOGGER.info(f"城市匹配计算完成，共 {len(df_results)} 条记录")
        return df_results


class SalaryScorer:
    """薪资匹配评分"""

    @staticmethod
    def compute_score(resume_salary: int, job_salary: int) -> float:
        """
        计算薪资匹配分数（方案A）
        - 岗位薪资 ≥ 期望薪资 → 100分
        - 低于期望但差额 ≤ 20% → 80分
        - 差额 > 20% → 60分
        Args:
            resume_salary: 简历期望薪资
            job_salary: 岗位薪资
        Returns:
            分数
        """
        try:
            resume_salary = int(resume_salary) if not pd.isna(resume_salary) else 0
            job_salary = int(job_salary) if not pd.isna(job_salary) else 0
        except (ValueError, TypeError):
            return 50.0

        if resume_salary <= 0 or job_salary <= 0:
            # 薪资数据无效，给中等分数
            return 50.0

        if job_salary >= resume_salary:
            return float(SALARY_MATCH_RULES["full_match_score"])

        # 计算差额比例
        gap_ratio = (resume_salary - job_salary) / resume_salary

        if gap_ratio <= SALARY_MATCH_RULES["partial_threshold"]:
            return float(SALARY_MATCH_RULES["partial_match_score"])
        else:
            return float(SALARY_MATCH_RULES["low_match_score"])

    def score_all(self, resumes: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
        """
        批量计算薪资匹配分数
        """
        LOGGER.info("计算薪资匹配分数...")

        results = []

        for _, resume in resumes.iterrows():
            resume_id = resume['resume_id']
            resume_salary = resume.get('expected_salary', 0)

            for _, job in jobs.iterrows():
                job_id = job['job_id']
                job_salary = job.get('salary', 0)

                score = self.compute_score(resume_salary, job_salary)

                results.append({
                    'resume_id': resume_id,
                    'job_id': job_id,
                    'salary_score': score
                })

        df_results = pd.DataFrame(results)
        LOGGER.info(f"薪资匹配计算完成，共 {len(df_results)} 条记录")
        return df_results


class CertificateScorer:
    """证书匹配评分"""

    @staticmethod
    def parse_certificates(cert_str: str) -> set:
        """
        解析证书字符串为集合
        Args:
            cert_str: 分号分隔的证书字符串
        Returns:
            证书集合
        """
        if not cert_str or pd.isna(cert_str):
            return set()
        return set(split_and_clean(cert_str))

    @staticmethod
    def compute_score(resume_certs: set, job_certs: set) -> float:
        """
        计算证书匹配分数（严格匹配）
        Args:
            resume_certs: 简历证书集合
            job_certs: 岗位偏好证书集合
        Returns:
            分数：满足全部要求100分，部分满足按比例，不满足0分
        """
        if not job_certs:
            # 岗位无证书要求，给100分
            return 100.0

        if not resume_certs:
            return 0.0

        if CERTIFICATE_STRICT_MODE:
            # 严格模式：必须包含所有要求的证书
            if job_certs.issubset(resume_certs):
                return 100.0
            else:
                return 0.0
        else:
            # 非严格模式：按比例给分
            matched = resume_certs & job_certs
            score = (len(matched) / len(job_certs)) * 100
            return round(score, 2)

    def score_all(self, resumes: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
        """
        批量计算证书匹配分数
        """
        LOGGER.info("计算证书匹配分数...")

        results = []

        for _, resume in resumes.iterrows():
            resume_id = resume['resume_id']
            resume_certs = self.parse_certificates(resume.get('certificates', ''))

            for _, job in jobs.iterrows():
                job_id = job['job_id']
                job_certs = self.parse_certificates(job.get('preferred_certificates', ''))

                score = self.compute_score(resume_certs, job_certs)

                results.append({
                    'resume_id': resume_id,
                    'job_id': job_id,
                    'certificate_score': score
                })

        df_results = pd.DataFrame(results)
        LOGGER.info(f"证书匹配计算完成，共 {len(df_results)} 条记录")
        return df_results


class SimilarityScorer:
    """文本相似度分数读取与处理"""

    @staticmethod
    def load_tfidf_scores() -> Optional[pd.DataFrame]:
        """加载 TF-IDF 相似度分数"""
        tfidf_path = os.path.join(SCORES_DIR, "tfidf_scores.csv")
        return load_csv(tfidf_path)

    @staticmethod
    def load_word2vec_scores() -> Optional[pd.DataFrame]:
        """加载 Word2Vec 相似度分数"""
        w2v_path = os.path.join(SCORES_DIR, "word2vec_scores.csv")
        return load_csv(w2v_path)

    @staticmethod
    def merge_similarity_scores(tfidf_df: pd.DataFrame, w2v_df: pd.DataFrame) -> pd.DataFrame:
        """
        合并 TF-IDF 和 Word2Vec 分数
        Args:
            tfidf_df: TF-IDF 分数 DataFrame
            w2v_df: Word2Vec 分数 DataFrame
        Returns:
            合并后的 DataFrame
        """
        # 将宽表转换为长表
        tfidf_long = pd.melt(
            tfidf_df,
            id_vars=['resume_id'],
            var_name='job_id',
            value_name='tfidf_score'
        )

        w2v_long = pd.melt(
            w2v_df,
            id_vars=['resume_id'],
            var_name='job_id',
            value_name='word2vec_score'
        )

        # 合并
        merged = pd.merge(tfidf_long, w2v_long, on=['resume_id', 'job_id'])

        LOGGER.info(f"相似度分数合并完成，共 {len(merged)} 条记录")
        return merged


class WeightedScorer:
    """综合权重评分"""

    def __init__(self):
        self.weights = SCORE_WEIGHTS

    def compute_composite_score(self, row: pd.Series) -> float:
        """
        计算综合匹配分数
        公式：
        综合分 = 技能分 × 0.30 + TF-IDF分 × 0.20 + Word2Vec分 × 0.15
                + 学历分 × 0.15 + 经验分 × 0.10 + 城市分 × 0.05 + 证书分 × 0.05
        """
        total = 0.0

        total += row.get('skill_score', 0) * self.weights['skill_weight']
        total += row.get('tfidf_score', 0) * self.weights['tfidf_weight']
        total += row.get('word2vec_score', 0) * self.weights['word2vec_weight']
        total += row.get('education_score', 0) * self.weights['education_weight']
        total += row.get('experience_score', 0) * self.weights['experience_weight']
        total += row.get('city_score', 0) * self.weights['city_weight']
        total += row.get('certificate_score', 0) * self.weights['certificate_weight']

        return round(total, 2)

    def add_composite_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        为 DataFrame 添加综合分数列
        """
        LOGGER.info("计算综合匹配分数...")
        df['composite_score'] = df.apply(self.compute_composite_score, axis=1)

        LOGGER.info(f"综合分数范围: [{df['composite_score'].min():.2f}, {df['composite_score'].max():.2f}], "
                    f"均值: {df['composite_score'].mean():.2f}")
        return df


class DimensionScorer:
    """多维评分主类，整合所有评分维度"""

    def __init__(self):
        self.skill_scorer = SkillScorer()
        self.education_scorer = EducationScorer()
        self.experience_scorer = ExperienceScorer()
        self.city_scorer = CityScorer()
        self.salary_scorer = SalaryScorer()
        self.certificate_scorer = CertificateScorer()
        self.similarity_scorer = SimilarityScorer()
        self.weighted_scorer = WeightedScorer()

    def load_data(self) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """加载清洗后的数据"""
        LOGGER.info("加载清洗后的数据...")

        if not os.path.exists(CLEANED_RESUME_PATH):
            LOGGER.error(f"简历文件不存在: {CLEANED_RESUME_PATH}")
            return None, None
        if not os.path.exists(CLEANED_JOB_PATH):
            LOGGER.error(f"岗位文件不存在: {CLEANED_JOB_PATH}")
            return None, None

        resumes = load_csv(CLEANED_RESUME_PATH)
        jobs = load_csv(CLEANED_JOB_PATH)

        if resumes is None or jobs is None:
            return None, None

        LOGGER.info(f"数据加载完成: 简历 {len(resumes)} 条, 岗位 {len(jobs)} 条")
        return resumes, jobs

    def load_similarity_scores(self) -> Optional[pd.DataFrame]:
        """加载相似度分数"""
        tfidf_df = self.similarity_scorer.load_tfidf_scores()
        w2v_df = self.similarity_scorer.load_word2vec_scores()

        if tfidf_df is None or w2v_df is None:
            LOGGER.error("相似度分数文件不存在，请先运行 similarity.py")
            return None

        return self.similarity_scorer.merge_similarity_scores(tfidf_df, w2v_df)

    def merge_all_scores(self, skill_df: pd.DataFrame, education_df: pd.DataFrame,
                         experience_df: pd.DataFrame, city_df: pd.DataFrame,
                         salary_df: pd.DataFrame, certificate_df: pd.DataFrame,
                         similarity_df: pd.DataFrame) -> pd.DataFrame:
        """合并所有维度的评分"""
        LOGGER.info("合并所有维度评分...")

        # 从 skill_df 开始
        result = skill_df.copy()

        # 逐次合并
        result = pd.merge(result, education_df, on=['resume_id', 'job_id'])
        result = pd.merge(result, experience_df, on=['resume_id', 'job_id'])
        result = pd.merge(result, city_df, on=['resume_id', 'job_id'])
        result = pd.merge(result, salary_df, on=['resume_id', 'job_id'])
        result = pd.merge(result, certificate_df, on=['resume_id', 'job_id'])
        result = pd.merge(result, similarity_df, on=['resume_id', 'job_id'])

        LOGGER.info(f"合并完成，共 {len(result)} 条记录，{len(result.columns)} 个字段")
        return result

    def save_results(self, df: pd.DataFrame) -> bool:
        """保存评分结果"""
        output_path = os.path.join(SCORES_DIR, "dimension_scores.csv")
        return save_csv(df, output_path)

    def run(self) -> Optional[pd.DataFrame]:
        """执行完整的多维评分流程"""
        LOGGER.info("=" * 60)
        LOGGER.info("开始多维评分流程")
        LOGGER.info("=" * 60)

        # 确保输出目录存在
        ensure_dir(SCORES_DIR)

        # 1. 加载数据
        resumes, jobs = self.load_data()
        if resumes is None or jobs is None:
            return None

        # 2. 加载相似度分数
        similarity_df = self.load_similarity_scores()
        if similarity_df is None:
            return None

        # 3. 计算各维度评分
        LOGGER.info("-" * 40)
        skill_df = self.skill_scorer.score_all(resumes, jobs)
        education_df = self.education_scorer.score_all(resumes, jobs)
        experience_df = self.experience_scorer.score_all(resumes, jobs)
        city_df = self.city_scorer.score_all(resumes, jobs)
        salary_df = self.salary_scorer.score_all(resumes, jobs)
        certificate_df = self.certificate_scorer.score_all(resumes, jobs)

        # 4. 合并所有评分
        result_df = self.merge_all_scores(
            skill_df, education_df, experience_df, city_df,
            salary_df, certificate_df, similarity_df
        )

        # 5. 计算综合分数
        result_df = self.weighted_scorer.add_composite_scores(result_df)

        # 6. 保存结果
        if not self.save_results(result_df):
            return None

        # 7. 输出统计信息
        LOGGER.info("=" * 60)
        LOGGER.info("多维评分完成！")
        LOGGER.info(f"输出文件: {SCORES_DIR}/dimension_scores.csv")
        LOGGER.info(f"记录数: {len(result_df)}")
        LOGGER.info(f"综合分数统计: 最高 {result_df['composite_score'].max():.2f}, "
                    f"最低 {result_df['composite_score'].min():.2f}, "
                    f"平均 {result_df['composite_score'].mean():.2f}")

        # 打印前5条结果示例
        print("\n📊 评分结果示例（前5条）：")
        print(result_df[['resume_id', 'job_id', 'skill_score', 'tfidf_score',
                         'word2vec_score', 'composite_score']].head())

        return result_df


def main():
    """主函数"""
    scorer = DimensionScorer()
    result = scorer.run()

    if result is not None:
        print("\n✅ 多维评分成功完成！")
        print(f"   输出文件: {SCORES_DIR}/dimension_scores.csv")
    else:
        print("\n❌ 多维评分失败！")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())