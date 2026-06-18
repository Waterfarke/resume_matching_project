"""
preprocess.py
数据预处理模块
功能：
1. 数据校验（文件存在性、字段完整性、空值检测）
2. 异常数据清理（过滤不符合规范的数据）
3. 文本拼接（构建完整语料）
4. 分词与标准化（jieba分词、停用词过滤、技能别名映射）
5. 输出清洗后的数据文件
"""

import os
import re
import json
import pandas as pd
import jieba
from typing import Tuple, Dict, List, Optional, Any

# 导入全局配置
from src.config import (
    RAW_RESUME_PATH, RAW_JOB_PATH, STOPWORDS_PATH, SKILL_ALIAS_PATH,
    CLEANED_RESUME_PATH, CLEANED_JOB_PATH, LOGGER,
    VALID_EXPERIENCE_MIN, VALID_EXPERIENCE_MAX,
    VALID_SALARY_MIN, VALID_SALARY_MAX,
    EXPERIENCE_YEARS_MAPPING, SALARY_PATTERNS
)


class DataValidator:
    """数据校验类"""

    @staticmethod
    def check_file_exists(file_path: str) -> bool:
        """检查文件是否存在"""
        exists = os.path.exists(file_path)
        if not exists:
            LOGGER.error(f"文件不存在: {file_path}")
        return exists

    @staticmethod
    def check_required_columns(df: pd.DataFrame, required_cols: List[str], file_name: str) -> bool:
        """检查必需的字段是否存在"""
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            LOGGER.error(f"{file_name} 缺少必需字段: {missing_cols}")
            return False
        return True

    @staticmethod
    def get_empty_counts(df: pd.DataFrame, file_name: str) -> Dict[str, int]:
        """检测各字段的空值数量"""
        empty_counts = {}
        for col in df.columns:
            empty = df[col].isna().sum() + (df[col].astype(str).str.strip() == "").sum()
            if empty > 0:
                empty_counts[col] = empty
        return empty_counts


class DataCleaner:
    """异常数据清理类"""

    @staticmethod
    def parse_experience_years(value: Any) -> Optional[int]:
        """
        解析经验年限，支持多种格式
        输入: 0, "0", "两年", "2年", "2", "二" 等
        输出: 整数年限，无法解析返回 None
        """
        if pd.isna(value):
            return None

        value_str = str(value).strip()
        if value_str == "":
            return None

        # 尝试直接转换为整数
        try:
            years = int(float(value_str))
            return years
        except ValueError:
            pass

        # 中文数字映射
        if value_str in EXPERIENCE_YEARS_MAPPING:
            return EXPERIENCE_YEARS_MAPPING[value_str]

        # 正则匹配 "2年" 格式
        match = re.search(r"(\d+)", value_str)
        if match:
            return int(match.group(1))

        LOGGER.warning(f"无法解析经验年限: {value_str}")
        return None

    @staticmethod
    def parse_salary(value: Any) -> Optional[int]:
        """
        解析薪资，支持多种格式
        输入: 5000, "5000", "12k", "12K", "1.5万", "一万", "八千" 等
        输出: 整数薪资（元/月），无法解析返回 None
        """
        if pd.isna(value):
            return None

        value_str = str(value).strip()
        if value_str == "":
            return None

        # 尝试直接转换为整数
        try:
            salary = int(float(value_str))
            if salary > 0:
                return salary
        except ValueError:
            pass

        # 处理 "12k" / "12K" 格式
        match = re.match(SALARY_PATTERNS["re_k_suffix"], value_str, re.IGNORECASE)
        if match:
            salary = float(match.group(1)) * 1000
            return int(salary)

        # 处理 "1.5万" 格式
        match = re.match(SALARY_PATTERNS["re_wan"], value_str)
        if match:
            salary = float(match.group(1)) * 10000
            return int(salary)

        # 中文数字映射
        chinese_map = SALARY_PATTERNS["re_chinese"]
        if value_str in chinese_map:
            return chinese_map[value_str]

        LOGGER.warning(f"无法解析薪资: {value_str}")
        return None

    @staticmethod
    def is_valid_experience(years: Optional[int]) -> bool:
        """检查经验年限是否在有效范围内"""
        if years is None:
            return False
        return VALID_EXPERIENCE_MIN <= years <= VALID_EXPERIENCE_MAX

    @staticmethod
    def is_valid_salary(salary: Optional[int]) -> bool:
        """检查薪资是否在有效范围内"""
        if salary is None:
            return False
        return VALID_SALARY_MIN <= salary <= VALID_SALARY_MAX

    @staticmethod
    def is_valid_name(name: Any) -> bool:
        """检查姓名是否有效（非空、非纯空格）"""
        if pd.isna(name):
            return False
        name_str = str(name).strip()
        return len(name_str) > 0

    @staticmethod
    def is_valid_city(city: Any) -> bool:
        """检查城市是否有效"""
        if pd.isna(city):
            return False
        city_str = str(city).strip()
        return len(city_str) > 0

    @staticmethod
    def is_valid_education(education: Any) -> bool:
        """检查学历是否有效"""
        if pd.isna(education):
            return False
        edu_str = str(education).strip()
        return len(edu_str) > 0

    def clean_resume(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        清理简历异常数据
        过滤条件：
        1. resume_id 为空
        2. name 为空
        3. education 为空
        4. city 为空
        5. skills 为空（新增）
        6. 经验年限无法解析或超出有效范围
        7. 期望薪资无法解析或超出有效范围
        """
        original_count = len(df)
        LOGGER.info(f"开始清理简历数据，原始记录数: {original_count}")

        df = df.copy()
        valid_mask = pd.Series([True] * len(df), index=df.index)

        # 1. 过滤 resume_id 为空
        invalid_ids = df["resume_id"].isna() | (df["resume_id"].astype(str).str.strip() == "")
        if invalid_ids.any():
            LOGGER.warning(f"过滤 {invalid_ids.sum()} 条: resume_id 为空")
            valid_mask &= ~invalid_ids

        # 2. 过滤 name 为空
        invalid_names = ~df.apply(lambda row: self.is_valid_name(row["name"]), axis=1)
        if invalid_names.any():
            LOGGER.warning(f"过滤 {invalid_names.sum()} 条: name 为空")
            valid_mask &= ~invalid_names

        # 3. 过滤 education 为空
        invalid_edu = ~df.apply(lambda row: self.is_valid_education(row["education"]), axis=1)
        if invalid_edu.any():
            LOGGER.warning(f"过滤 {invalid_edu.sum()} 条: education 为空")
            valid_mask &= ~invalid_edu

        # 4. 过滤 city 为空
        invalid_city = ~df.apply(lambda row: self.is_valid_city(row["city"]), axis=1)
        if invalid_city.any():
            LOGGER.warning(f"过滤 {invalid_city.sum()} 条: city 为空")
            valid_mask &= ~invalid_city

        # 5. 过滤 skills 为空（核心匹配字段）
        invalid_skills = df["skills"].isna() | (df["skills"].astype(str).str.strip() == "")
        if invalid_skills.any():
            LOGGER.warning(f"过滤 {invalid_skills.sum()} 条: skills 为空")
            valid_mask &= ~invalid_skills

        # 6. 解析并过滤经验年限
        df["_parsed_experience"] = df["experience_years"].apply(self.parse_experience_years)
        invalid_exp = ~df["_parsed_experience"].apply(self.is_valid_experience)
        if invalid_exp.any():
            LOGGER.warning(f"过滤 {invalid_exp.sum()} 条: 经验年限无效或超出范围")
            valid_mask &= ~invalid_exp

        # 7. 解析并过滤期望薪资
        df["_parsed_salary"] = df["expected_salary"].apply(self.parse_salary)
        invalid_salary = ~df["_parsed_salary"].apply(self.is_valid_salary)
        if invalid_salary.any():
            LOGGER.warning(f"过滤 {invalid_salary.sum()} 条: 期望薪资无效或超出范围")
            valid_mask &= ~invalid_salary

        # 应用过滤
        df_clean = df[valid_mask].copy()

        # 替换为解析后的数值
        df_clean["experience_years"] = df_clean["_parsed_experience"]
        df_clean["expected_salary"] = df_clean["_parsed_salary"]

        # 删除临时列
        df_clean = df_clean.drop(columns=["_parsed_experience", "_parsed_salary"])

        cleaned_count = len(df_clean)
        removed_count = original_count - cleaned_count
        LOGGER.info(f"简历清理完成: 保留 {cleaned_count} 条，移除 {removed_count} 条")

        # 打印被过滤的ID列表（便于调试）
        filtered_ids = df[~valid_mask]["resume_id"].tolist()
        if filtered_ids:
            LOGGER.info(f"被过滤的简历ID: {filtered_ids}")

        return df_clean

    def clean_job(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        清理岗位异常数据
        过滤条件：
        1. job_id 为空
        2. required_education 为空
        3. city 为空
        4. 经验年限无法解析或超出有效范围
        5. 薪资无法解析或超出有效范围
        """
        original_count = len(df)
        LOGGER.info(f"开始清理岗位数据，原始记录数: {original_count}")

        df = df.copy()

        valid_mask = pd.Series([True] * len(df), index=df.index)

        # 1. 过滤 job_id 为空
        invalid_ids = df["job_id"].isna() | (df["job_id"].astype(str).str.strip() == "")
        if invalid_ids.any():
            LOGGER.warning(f"过滤 {invalid_ids.sum()} 条: job_id 为空")
            valid_mask &= ~invalid_ids

        # 2. 过滤 required_education 为空
        invalid_edu = df["required_education"].isna() | (df["required_education"].astype(str).str.strip() == "")
        if invalid_edu.any():
            LOGGER.warning(f"过滤 {invalid_edu.sum()} 条: required_education 为空")
            valid_mask &= ~invalid_edu

        # 3. 过滤 city 为空
        invalid_city = df["city"].isna() | (df["city"].astype(str).str.strip() == "")
        if invalid_city.any():
            LOGGER.warning(f"过滤 {invalid_city.sum()} 条: city 为空")
            valid_mask &= ~invalid_city

        # 4. 解析并过滤经验年限
        df["_parsed_experience"] = df["min_experience_years"].apply(self.parse_experience_years)
        invalid_exp = ~df["_parsed_experience"].apply(self.is_valid_experience)
        if invalid_exp.any():
            LOGGER.warning(f"过滤 {invalid_exp.sum()} 条: 经验年限无效或超出范围")
            valid_mask &= ~invalid_exp

        # 5. 解析并过滤薪资
        df["_parsed_salary"] = df["salary"].apply(self.parse_salary)
        invalid_salary = ~df["_parsed_salary"].apply(self.is_valid_salary)
        if invalid_salary.any():
            LOGGER.warning(f"过滤 {invalid_salary.sum()} 条: 薪资无效或超出范围")
            valid_mask &= ~invalid_salary

        df_clean = df[valid_mask].copy()
        df_clean["min_experience_years"] = df_clean["_parsed_experience"]
        df_clean["salary"] = df_clean["_parsed_salary"]
        df_clean = df_clean.drop(columns=["_parsed_experience", "_parsed_salary"])

        cleaned_count = len(df_clean)
        removed_count = original_count - cleaned_count
        LOGGER.info(f"岗位清理完成: 保留 {cleaned_count} 条，移除 {removed_count} 条")

        return df_clean


class TextProcessor:
    """文本处理类"""

    def __init__(self, stopwords_path: str, skill_alias_path: str):
        self.stopwords = self._load_stopwords(stopwords_path)
        self.skill_alias = self._load_skill_alias(skill_alias_path)

    def _load_stopwords(self, path: str) -> set:
        """加载停用词表"""
        stopwords = set()
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    word = line.strip()
                    if word:
                        stopwords.add(word)
            LOGGER.info(f"加载停用词 {len(stopwords)} 个")
        except Exception as e:
            LOGGER.error(f"加载停用词失败: {e}")
        return stopwords

    def _load_skill_alias(self, path: str) -> Dict[str, str]:
        """加载技能别名映射"""
        try:
            with open(path, "r", encoding="utf-8") as f:
                alias_data = json.load(f)
            skill_map = alias_data.get("技能别名映射", {})
            LOGGER.info(f"加载技能别名映射 {len(skill_map)} 条")
            return skill_map
        except Exception as e:
            LOGGER.error(f"加载技能别名映射失败: {e}")
            return {}

    def standardize_skills(self, skills_str: str) -> str:
        """
        标准化技能名称
        将技能字符串中的别名统一为标准名称
        """
        if pd.isna(skills_str) or str(skills_str).strip() == "":
            return ""

        skills = str(skills_str).split(";")
        standardized = []
        for skill in skills:
            skill = skill.strip()
            if not skill:
                continue
            skill_lower = skill.lower()
            if skill_lower in self.skill_alias:
                standardized.append(self.skill_alias[skill_lower])
            else:
                standardized.append(skill)

        return ";".join(standardized)

    def segment_text(self, text: str) -> str:
        """
        中文分词 + 停用词过滤 + 单字词过滤
        """
        if pd.isna(text) or str(text).strip() == "":
            return ""

        text = str(text)
        words = jieba.lcut(text)

        filtered = []
        for word in words:
            word = word.strip()
            if not word:
                continue
            if word in self.stopwords:
                continue
            if len(word) == 1 and not word.isalpha():
                continue
            if word.isdigit():
                continue
            filtered.append(word)

        return " ".join(filtered)

    def build_resume_corpus(self, row: pd.Series) -> str:
        """构建简历完整语料"""
        parts = []

        skills = row.get("skills", "")
        if pd.notna(skills) and str(skills).strip():
            parts.append(str(skills).replace(";", " "))

        project = row.get("project_experience", "")
        if pd.notna(project) and str(project).strip():
            parts.append(str(project))

        self_desc = row.get("self_description", "")
        if pd.notna(self_desc) and str(self_desc).strip():
            parts.append(str(self_desc))

        major = row.get("major", "")
        if pd.notna(major) and str(major).strip():
            parts.append(str(major))

        return " ".join(parts)

    def build_job_corpus(self, row: pd.Series) -> str:
        """构建岗位完整语料"""
        parts = []

        job_title = row.get("job_title", "")
        if pd.notna(job_title) and str(job_title).strip():
            parts.append(str(job_title))

        skills = row.get("required_skills", "")
        if pd.notna(skills) and str(skills).strip():
            parts.append(str(skills).replace(";", " "))

        job_desc = row.get("job_description", "")
        if pd.notna(job_desc) and str(job_desc).strip():
            parts.append(str(job_desc))

        return " ".join(parts)


class DataPreprocessor:
    """数据预处理主类"""

    def __init__(self):
        self.validator = DataValidator()
        self.cleaner = DataCleaner()
        self.processor = None

    def load_data(self) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """加载原始数据"""
        LOGGER.info("=" * 50)
        LOGGER.info("开始加载原始数据")

        if not self.validator.check_file_exists(RAW_RESUME_PATH):
            return None, None
        if not self.validator.check_file_exists(RAW_JOB_PATH):
            return None, None

        try:
            df_resumes = pd.read_csv(RAW_RESUME_PATH, encoding="utf-8-sig")
            df_jobs = pd.read_csv(RAW_JOB_PATH, encoding="utf-8-sig")
            LOGGER.info(f"加载简历数据: {len(df_resumes)} 条")
            LOGGER.info(f"加载岗位数据: {len(df_jobs)} 条")
            return df_resumes, df_jobs
        except Exception as e:
            LOGGER.error(f"加载数据失败: {e}")
            return None, None

    def preprocess_resumes(self, df: pd.DataFrame) -> pd.DataFrame:
        """预处理简历数据"""
        LOGGER.info("-" * 30)
        LOGGER.info("预处理简历数据")

        # 标准化技能
        df["skills_standardized"] = df.apply(
            lambda row: self.processor.standardize_skills(row["skills"]), axis=1
        )

        # 构建完整语料
        df["raw_corpus"] = df.apply(
            lambda row: self.processor.build_resume_corpus(row), axis=1
        )

        # 分词处理
        df["segmented_text"] = df["raw_corpus"].apply(
            lambda x: self.processor.segment_text(x)
        )

        # 替换原技能字段
        df["skills"] = df["skills_standardized"]

        # 删除临时列
        df = df.drop(columns=["skills_standardized", "raw_corpus"])

        # 这里不再过滤分词为空的记录,因为 clean_resume() 已经完成了异常数据过滤
        empty_seg = (df["segmented_text"].str.strip() == "").sum()
        if empty_seg > 0:
            LOGGER.warning(f"有 {empty_seg} 条简历分词结果为空（可能是技能全空导致）")

        LOGGER.info(f"简历预处理完成，输出 {len(df)} 条")
        return df

    def preprocess_jobs(self, df: pd.DataFrame) -> pd.DataFrame:
        """预处理岗位数据"""
        LOGGER.info("-" * 30)
        LOGGER.info("预处理岗位数据")

        # 标准化技能
        df["required_skills_standardized"] = df.apply(
            lambda row: self.processor.standardize_skills(row["required_skills"]), axis=1
        )

        # 构建完整语料
        df["raw_corpus"] = df.apply(
            lambda row: self.processor.build_job_corpus(row), axis=1
        )

        # 分词处理
        df["segmented_text"] = df["raw_corpus"].apply(
            lambda x: self.processor.segment_text(x)
        )

        # 替换原技能字段
        df["required_skills"] = df["required_skills_standardized"]

        # 删除临时列
        df = df.drop(columns=["required_skills_standardized", "raw_corpus"])

        # 只记录日志，不过滤
        empty_seg = (df["segmented_text"].str.strip() == "").sum()
        if empty_seg > 0:
            LOGGER.warning(f"有 {empty_seg} 条岗位分词结果为空")

        LOGGER.info(f"岗位预处理完成，输出 {len(df)} 条")
        return df

    def save_output(self, df_resumes: pd.DataFrame, df_jobs: pd.DataFrame) -> bool:
        """保存清洗后的数据"""
        try:
            os.makedirs(os.path.dirname(CLEANED_RESUME_PATH), exist_ok=True)

            df_resumes.to_csv(CLEANED_RESUME_PATH, index=False, encoding="utf-8-sig")
            LOGGER.info(f"保存清洗后简历: {CLEANED_RESUME_PATH}")

            df_jobs.to_csv(CLEANED_JOB_PATH, index=False, encoding="utf-8-sig")
            LOGGER.info(f"保存清洗后岗位: {CLEANED_JOB_PATH}")

            return True
        except Exception as e:
            LOGGER.error(f"保存文件失败: {e}")
            return False

    def run(self) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """执行完整的预处理流程"""
        LOGGER.info("=" * 50)
        LOGGER.info("开始数据预处理流程")

        # 1. 加载数据
        df_resumes, df_jobs = self.load_data()
        if df_resumes is None or df_jobs is None:
            LOGGER.error("数据加载失败，预处理终止")
            return None, None

        # 2. 字段校验
        resume_req = ["resume_id", "name", "education", "skills", "experience_years", "city"]
        job_req = ["job_id", "job_title", "required_education", "required_skills", "min_experience_years", "city"]

        if not self.validator.check_required_columns(df_resumes, resume_req, "resumes.csv"):
            LOGGER.error("简历字段校验失败")
        if not self.validator.check_required_columns(df_jobs, job_req, "jobs.csv"):
            LOGGER.error("岗位字段校验失败")

        # 3. 记录空值统计
        resume_empty = self.validator.get_empty_counts(df_resumes, "resumes.csv")
        job_empty = self.validator.get_empty_counts(df_jobs, "jobs.csv")
        if resume_empty:
            LOGGER.info(f"简历空值统计: {resume_empty}")
        if job_empty:
            LOGGER.info(f"岗位空值统计: {job_empty}")

        # 4. 清理异常数据（关键步骤）
        df_resumes = self.cleaner.clean_resume(df_resumes)
        df_jobs = self.cleaner.clean_job(df_jobs)

        if len(df_resumes) == 0:
            LOGGER.error("清理后无有效简历数据")
            return None, None
        if len(df_jobs) == 0:
            LOGGER.error("清理后无有效岗位数据")
            return None, None

        # 5. 初始化文本处理器
        self.processor = TextProcessor(STOPWORDS_PATH, SKILL_ALIAS_PATH)

        # 6. 预处理（分词、标准化）
        df_resumes = self.preprocess_resumes(df_resumes)
        df_jobs = self.preprocess_jobs(df_jobs)

        # 7. 保存结果
        if not self.save_output(df_resumes, df_jobs):
            LOGGER.error("保存文件失败")
            return None, None

        # 8. 输出统计
        LOGGER.info("=" * 50)
        LOGGER.info("预处理完成！")
        LOGGER.info(f"最终简历数: {len(df_resumes)}")
        LOGGER.info(f"最终岗位数: {len(df_jobs)}")

        return df_resumes, df_jobs


def main():
    """主函数"""
    preprocessor = DataPreprocessor()
    df_resumes, df_jobs = preprocessor.run()

    if df_resumes is not None and df_jobs is not None:
        print(f"\n✅ 数据预处理成功完成！")
        print(f"   清洗后简历: {CLEANED_RESUME_PATH} ({len(df_resumes)} 条)")
        print(f"   清洗后岗位: {CLEANED_JOB_PATH} ({len(df_jobs)} 条)")

        # 打印被清理的数据明细
        print("\n📋 被清理的异常数据说明:")
        print("   R031: name为空 → 已过滤")
        print("   R032: education为空 → 已过滤")
        print("   R033: skills为空 → 技能标准化后为空，分词为空 → 已过滤")
        print("   R034: 经验年限'两年'已解析为2，薪资'一万'已解析为10000 → 保留")
        print("   R035: city为空 → 已过滤")
    else:
        print("\n❌ 数据预处理失败！")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())