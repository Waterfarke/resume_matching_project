"""
explainer.py
推荐理由生成模块
功能：根据各维度分数自动生成自然语言推荐说明
"""

import pandas as pd
from typing import Dict, Any, Tuple, Optional
from src.config import EDUCATION_LEVEL, LOGGER


class RecommendationExplainer:
    """推荐理由生成器"""

    def __init__(self):
        # 技能匹配文案
        self.skill_templates = {
            'high': (80, 100, '技能高度匹配，掌握了{matched_skills}等核心技能'),
            'medium': (50, 79, '技能部分匹配，{matched_skills}等技能符合要求，但缺失{missing_skills}等关键技能'),
            'low': (0, 49, '技能匹配度较低，缺失{missing_skills}等关键技能')
        }

        # 学历匹配文案
        self.education_templates = {
            'meet': '学历满足要求（{resume_edu} ≥ {job_edu}）',
            'not_meet': '学历未达要求（{resume_edu} < {job_edu}）',
            'unknown': '学历信息无法判断'
        }

        # 经验匹配文案
        self.experience_templates = {
            'meet': '经验年限符合要求（{resume_years}年 ≥ {job_years}年）',
            'not_meet': '经验年限不足（{resume_years}年 < {job_years}年）'
        }

        # 城市匹配文案
        self.city_templates = {
            'match': '期望城市与岗位城市一致（{city}）',
            'mismatch': '期望城市与岗位城市不一致（{resume_city} vs {job_city}）'
        }

        # 薪资匹配文案
        self.salary_templates = {
            'full': '薪资期望完全匹配（岗位薪资 ≥ 期望薪资）',
            'partial': '薪资略低于期望（差额≤20%）',
            'low': '薪资与期望差距较大（差额>20%）',
            'unknown': '薪资信息无法判断'
        }

        # 证书匹配文案
        self.certificate_templates = {
            'match': '持有岗位偏好证书',
            'not_match': '缺少岗位偏好证书',
            'no_requirement': '岗位无证书要求'
        }

    def _get_skill_reason(self, score: float, matched_skills: str, missing_skills: str) -> str:
        """生成技能匹配理由"""
        if pd.isna(score):
            return ''

        matched_list = matched_skills.split(';') if matched_skills and not pd.isna(matched_skills) else []
        missing_list = missing_skills.split(';') if missing_skills and not pd.isna(missing_skills) else []

        matched_str = '、'.join(matched_list[:5])  # 最多显示5个
        missing_str = '、'.join(missing_list[:5])

        for min_score, max_score, template in self.skill_templates.values():
            if min_score <= score <= max_score:
                if score >= 80:
                    return template.format(matched_skills=matched_str)
                elif score >= 50:
                    return template.format(matched_skills=matched_str, missing_skills=missing_str)
                else:
                    return template.format(missing_skills=missing_str)

        return ''

    def _get_education_reason(self, score: float, resume_edu: str, job_edu: str) -> str:
        """生成学历匹配理由"""
        if pd.isna(score):
            return ''

        resume_level = EDUCATION_LEVEL.get(resume_edu, 0)
        job_level = EDUCATION_LEVEL.get(job_edu, 0)

        if resume_level == 0 or job_level == 0:
            return self.education_templates['unknown']

        if resume_level >= job_level:
            return self.education_templates['meet'].format(resume_edu=resume_edu, job_edu=job_edu)
        else:
            return self.education_templates['not_meet'].format(resume_edu=resume_edu, job_edu=job_edu)

    def _get_experience_reason(self, score: float, resume_years: int, job_years: int) -> str:
        """生成经验匹配理由"""
        if pd.isna(score):
            return ''

        resume_years = int(resume_years) if not pd.isna(resume_years) else 0
        job_years = int(job_years) if not pd.isna(job_years) else 0

        if resume_years >= job_years:
            return self.experience_templates['meet'].format(resume_years=resume_years, job_years=job_years)
        else:
            return self.experience_templates['not_meet'].format(resume_years=resume_years, job_years=job_years)

    def _get_city_reason(self, score: float, resume_city: str, job_city: str) -> str:
        """生成城市匹配理由"""
        if pd.isna(score):
            return ''

        if score >= 100:
            return self.city_templates['match'].format(city=resume_city)
        else:
            return self.city_templates['mismatch'].format(resume_city=resume_city, job_city=job_city)

    def _get_salary_reason(self, score: float) -> str:
        """生成薪资匹配理由"""
        if pd.isna(score):
            return ''

        if score >= 100:
            return self.salary_templates['full']
        elif score >= 80:
            return self.salary_templates['partial']
        elif score > 0:
            return self.salary_templates['low']
        else:
            return self.salary_templates['unknown']

    def _get_certificate_reason(self, score: float, job_certs: str) -> str:
        """生成证书匹配理由"""
        if pd.isna(score):
            return ''

        if not job_certs or pd.isna(job_certs) or job_certs.strip() == '':
            return self.certificate_templates['no_requirement']

        if score >= 100:
            return self.certificate_templates['match']
        else:
            return self.certificate_templates['not_match']

    def generate_full_reason(self, row: pd.Series) -> str:
        """
        生成完整的推荐理由
        Args:
            row: 包含所有评分字段的行数据
        Returns:
            完整的推荐理由字符串
        """
        # 提取各维度分数和信息
        composite_score = row.get('composite_score', 0)
        skill_score = row.get('skill_score', 0)
        matched_skills = row.get('matched_skills', '')
        missing_skills = row.get('missing_skills', '')
        education_score = row.get('education_score', 0)
        experience_score = row.get('experience_score', 0)
        city_score = row.get('city_score', 0)
        salary_score = row.get('salary_score', 0)
        certificate_score = row.get('certificate_score', 0)

        resume_edu = row.get('resume_education', '')
        job_edu = row.get('job_education', '')
        resume_years = row.get('resume_experience', 0)
        job_years = row.get('job_experience', 0)
        resume_city = row.get('resume_city', '')
        job_city = row.get('job_city', '')
        job_certs = row.get('job_certificates', '')

        # 生成各维度理由
        reasons = []

        # 技能理由（最重要，放第一个）
        skill_reason = self._get_skill_reason(skill_score, matched_skills, missing_skills)
        if skill_reason:
            reasons.append(skill_reason)

        # 学历理由
        edu_reason = self._get_education_reason(education_score, resume_edu, job_edu)
        if edu_reason:
            reasons.append(edu_reason)

        # 经验理由
        exp_reason = self._get_experience_reason(experience_score, resume_years, job_years)
        if exp_reason:
            reasons.append(exp_reason)

        # 城市理由
        city_reason = self._get_city_reason(city_score, resume_city, job_city)
        if city_reason:
            reasons.append(city_reason)

        # 薪资理由
        salary_reason = self._get_salary_reason(salary_score)
        if salary_reason:
            reasons.append(salary_reason)

        # 证书理由
        cert_reason = self._get_certificate_reason(certificate_score, job_certs)
        if cert_reason:
            reasons.append(cert_reason)

        # 组合成完整理由
        if not reasons:
            return '暂无详细推荐理由'

        # 根据综合分数添加总结语
        if composite_score >= 80:
            summary = '综合匹配度较高，强烈推荐。'
        elif composite_score >= 60:
            summary = '综合匹配度中等，可考虑。'
        elif composite_score >= 40:
            summary = '综合匹配度一般，建议进一步了解。'
        else:
            summary = '综合匹配度较低，需谨慎评估。'

        full_reason = '；'.join(reasons) + '。' + summary

        return full_reason

    def batch_generate(self, df: pd.DataFrame,
                       resumes: pd.DataFrame,
                       jobs: pd.DataFrame) -> pd.DataFrame:
        """
        批量为所有配对生成推荐理由
        Args:
            df: 评分数据框（dimension_scores.csv）
            resumes: 简历数据框
            jobs: 岗位数据框
        Returns:
            添加了 recommendation_reason 列的数据框
        """
        LOGGER.info("开始生成推荐理由...")

        # 创建简历和岗位的快速查找字典
        resume_dict = {}
        for _, row in resumes.iterrows():
            resume_dict[row['resume_id']] = row

        job_dict = {}
        for _, row in jobs.iterrows():
            job_dict[row['job_id']] = row

        # 为每行生成理由
        reasons = []

        for idx, row in df.iterrows():
            resume_id = row['resume_id']
            job_id = row['job_id']

            # 获取简历和岗位信息
            resume_info = resume_dict.get(resume_id, {})
            job_info = job_dict.get(job_id, {})

            # 将额外信息添加到 row 中供 generate_full_reason 使用
            row_with_info = row.copy()
            row_with_info['resume_education'] = resume_info.get('education', '')
            row_with_info['job_education'] = job_info.get('required_education', '')
            row_with_info['resume_experience'] = resume_info.get('experience_years', 0)
            row_with_info['job_experience'] = job_info.get('min_experience_years', 0)
            row_with_info['resume_city'] = resume_info.get('city', '')
            row_with_info['job_city'] = job_info.get('city', '')
            row_with_info['job_certificates'] = job_info.get('preferred_certificates', '')

            reason = self.generate_full_reason(row_with_info)
            reasons.append(reason)

            # 进度提示
            if (idx + 1) % 100 == 0:
                LOGGER.info(f"已生成 {idx + 1}/{len(df)} 条推荐理由")

        df['recommendation_reason'] = reasons

        LOGGER.info(f"推荐理由生成完成，共 {len(df)} 条")
        return df


def main():
    """测试函数"""
    print("=" * 50)
    print("RecommendationExplainer 测试")
    print("=" * 50)

    explainer = RecommendationExplainer()

    # 测试单条理由生成
    test_row = pd.Series({
        'composite_score': 85.5,
        'skill_score': 90.0,
        'matched_skills': 'Python;SQL;数据分析',
        'missing_skills': 'Spark',
        'education_score': 100,
        'experience_score': 100,
        'city_score': 100,
        'salary_score': 100,
        'certificate_score': 100,
        'resume_education': '本科',
        'job_education': '本科',
        'resume_experience': 2,
        'job_experience': 1,
        'resume_city': '南昌',
        'job_city': '南昌',
        'job_certificates': '英语四级'
    })

    reason = explainer.generate_full_reason(test_row)
    print("\n测试用例1（高匹配）:")
    print(reason)

    test_row2 = pd.Series({
        'composite_score': 45.0,
        'skill_score': 40.0,
        'matched_skills': 'Python',
        'missing_skills': 'Spark;Hadoop',
        'education_score': 0,
        'experience_score': 0,
        'city_score': 0,
        'salary_score': 80,
        'certificate_score': 0,
        'resume_education': '本科',
        'job_education': '硕士',
        'resume_experience': 0,
        'job_experience': 2,
        'resume_city': '南昌',
        'job_city': '上海',
        'job_certificates': '英语六级'
    })

    reason2 = explainer.generate_full_reason(test_row2)
    print("\n测试用例2（低匹配）:")
    print(reason2)

    print("\n✅ 测试完成")


if __name__ == "__main__":
    main()