"""
spark_job_complete.py
PySpark 完整分布式处理作业
"""

import sys
import os
from typing import Tuple, Optional
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import (
    col, when, lit, split, size, array_intersect,
    array, udf, round as spark_round, row_number, desc,
    concat_ws
)
from pyspark.sql.types import (
    StringType, IntegerType, DoubleType,
    ArrayType, FloatType
)
from pyspark.ml.feature import Tokenizer, HashingTF, IDF, Word2Vec
from pyspark.sql.window import Window
import jieba

PROJECT_ROOT = "/home/aodiary/PycharmProjects/resume_matching_project"
sys.path.insert(0, PROJECT_ROOT)

from src.config import HDFS_RAW_PATH, SPARK_APP_NAME, SPARK_MASTER, LOGGER

HDFS_RESULTS_PATH = "/resume_matching/results"
TFIDF_FEATURES_DIM = 100
WORD2VEC_VECTOR_SIZE = 64


def create_spark_session(app_name: str = SPARK_APP_NAME) -> Optional[SparkSession]:
    """创建 Spark 会话"""
    try:
        spark = SparkSession.builder \
            .appName(app_name) \
            .master(SPARK_MASTER) \
            .config("spark.driver.memory", "4g") \
            .config("spark.executor.memory", "4g") \
            .config("spark.sql.adaptive.enabled", "true") \
            .getOrCreate()
        LOGGER.info(f"Spark 会话创建成功: {spark.version}")
        return spark
    except Exception as e:
        LOGGER.error(f"创建 Spark 会话失败: {e}")
        return None


def read_csv_from_hdfs(spark: SparkSession, hdfs_path: str) -> Optional[DataFrame]:
    """从 HDFS 读取 CSV 文件"""
    try:
        df = spark.read.option("header", "true").option("encoding", "UTF-8").csv(hdfs_path)
        LOGGER.info(f"读取成功: {hdfs_path}, 行数: {df.count()}")
        return df
    except Exception as e:
        LOGGER.error(f"读取失败: {hdfs_path}, {e}")
        return None


def clean_resumes_spark(df: DataFrame) -> DataFrame:
    """清洗简历数据"""
    LOGGER.info("清洗简历数据...")
    df_clean = df.dropDuplicates(["resume_id"])
    df_clean = df_clean \
        .fillna("", subset=["name", "major", "skills", "certificates",
                            "project_experience", "self_description"]) \
        .fillna("未知", subset=["education"]) \
        .fillna("未知", subset=["city"])
    df_clean = df_clean.withColumn(
        "experience_years",
        when(col("experience_years").cast(IntegerType()).isNotNull(),
             col("experience_years").cast(IntegerType())).otherwise(lit(0))
    ).withColumn(
        "expected_salary",
        when(col("expected_salary").cast(IntegerType()).isNotNull(),
             col("expected_salary").cast(IntegerType())).otherwise(lit(0))
    )
    df_clean = df_clean.filter(
        (col("resume_id") != "") & (col("name") != "")
    )
    df_clean = df_clean.withColumn(
        "corpus_text",
        concat_ws(" ", col("skills"), col("project_experience"),
                  col("self_description"), col("major"))
    )
    LOGGER.info(f"清洗后简历数: {df_clean.count()}")
    return df_clean


def clean_jobs_spark(df: DataFrame) -> DataFrame:
    """清洗岗位数据"""
    LOGGER.info("清洗岗位数据...")
    df_clean = df.dropDuplicates(["job_id"])
    df_clean = df_clean \
        .fillna("", subset=["job_title", "company", "required_skills",
                            "job_description", "preferred_certificates"]) \
        .fillna("未知", subset=["required_education"]) \
        .fillna("未知", subset=["city"])
    df_clean = df_clean.withColumn(
        "min_experience_years",
        when(col("min_experience_years").cast(IntegerType()).isNotNull(),
             col("min_experience_years").cast(IntegerType())).otherwise(lit(0))
    ).withColumn(
        "salary",
        when(col("salary").cast(IntegerType()).isNotNull(),
             col("salary").cast(IntegerType())).otherwise(lit(0))
    )
    df_clean = df_clean.filter(col("job_id") != "")
    df_clean = df_clean.withColumn(
        "corpus_text",
        concat_ws(" ", col("job_title"), col("required_skills"), col("job_description"))
    )
    LOGGER.info(f"清洗后岗位数: {df_clean.count()}")
    return df_clean


def compute_tfidf_similarity_spark(resumes_df: DataFrame, jobs_df: DataFrame) -> DataFrame:
    """Spark MLlib TF-IDF 相似度计算"""
    LOGGER.info("Spark MLlib TF-IDF 相似度计算")

    resumes_with_type = resumes_df.select(
        col("resume_id").alias("id"), col("corpus_text"), lit("resume").alias("doc_type")
    )
    jobs_with_type = jobs_df.select(
        col("job_id").alias("id"), col("corpus_text"), lit("job").alias("doc_type")
    )
    corpus = resumes_with_type.union(jobs_with_type)

    tokenizer = Tokenizer(inputCol="corpus_text", outputCol="words")
    words_df = tokenizer.transform(corpus)

    hashingTF = HashingTF(inputCol="words", outputCol="raw_features", numFeatures=TFIDF_FEATURES_DIM)
    featurized_df = hashingTF.transform(words_df)

    idf = IDF(inputCol="raw_features", outputCol="tfidf_features")
    idf_model = idf.fit(featurized_df)
    tfidf_df = idf_model.transform(featurized_df)

    # 关键修复：重命名列避免冲突
    resume_tfidf = tfidf_df.filter(col("doc_type") == "resume") \
        .select(col("id").alias("resume_id"), col("tfidf_features").alias("resume_vec"))
    job_tfidf = tfidf_df.filter(col("doc_type") == "job") \
        .select(col("id").alias("job_id"), col("tfidf_features").alias("job_vec"))

    cross_df = resume_tfidf.crossJoin(job_tfidf)

    def cosine_similarity(v1, v2):
        if v1 is None or v2 is None:
            return 0.0
        try:
            norm1 = v1.norm(2)
            norm2 = v2.norm(2)
            if norm1 == 0 or norm2 == 0:
                return 0.0
            return float(v1.dot(v2) / (norm1 * norm2))
        except:
            return 0.0

    cosine_udf = udf(cosine_similarity, DoubleType())
    similarity_df = cross_df.withColumn("tfidf_similarity", cosine_udf(col("resume_vec"), col("job_vec"))) \
        .select("resume_id", "job_id", "tfidf_similarity")
    similarity_df = similarity_df.withColumn("tfidf_score", spark_round(col("tfidf_similarity") * 100, 2))

    return similarity_df


def compute_word2vec_similarity_spark(resumes_df: DataFrame, jobs_df: DataFrame) -> DataFrame:
    """Spark MLlib Word2Vec 相似度计算"""
    LOGGER.info("Spark MLlib Word2Vec 相似度计算")

    resumes_words = resumes_df.select(col("resume_id").alias("id"), col("corpus_text")).withColumn("doc_type", lit("resume"))
    jobs_words = jobs_df.select(col("job_id").alias("id"), col("corpus_text")).withColumn("doc_type", lit("job"))
    all_docs = resumes_words.union(jobs_words)

    tokenizer = Tokenizer(inputCol="corpus_text", outputCol="words")
    words_df = tokenizer.transform(all_docs)

    word2vec = Word2Vec(vectorSize=WORD2VEC_VECTOR_SIZE, minCount=1, inputCol="words", outputCol="doc_vector")
    word2vec_model = word2vec.fit(words_df)
    vectors_df = word2vec_model.transform(words_df)

    # 关键修复：重命名列避免冲突
    resume_vectors = vectors_df.filter(col("doc_type") == "resume") \
        .select(col("id").alias("resume_id"), col("doc_vector").alias("resume_vec"))
    job_vectors = vectors_df.filter(col("doc_type") == "job") \
        .select(col("id").alias("job_id"), col("doc_vector").alias("job_vec"))

    cross_df = resume_vectors.crossJoin(job_vectors)

    def cosine_similarity(v1, v2):
        if v1 is None or v2 is None:
            return 0.0
        try:
            import numpy as np
            v1_arr = v1.toArray() if hasattr(v1, 'toArray') else np.array(v1)
            v2_arr = v2.toArray() if hasattr(v2, 'toArray') else np.array(v2)
            norm1 = np.linalg.norm(v1_arr)
            norm2 = np.linalg.norm(v2_arr)
            if norm1 == 0 or norm2 == 0:
                return 0.0
            return float(np.dot(v1_arr, v2_arr) / (norm1 * norm2))
        except:
            return 0.0

    cosine_udf = udf(cosine_similarity, DoubleType())
    similarity_df = cross_df.withColumn("w2v_similarity", cosine_udf(col("resume_vec"), col("job_vec"))) \
        .select("resume_id", "job_id", "w2v_similarity")
    similarity_df = similarity_df.withColumn("word2vec_score", spark_round((col("w2v_similarity") + 1) / 2 * 100, 2))

    return similarity_df


# ==================== 多维评分（修复列名冲突） ====================

def parse_skills_udf(skills_str: str):
    if not skills_str:
        return []
    return [s.strip() for s in skills_str.split(';') if s.strip()]


def compute_skill_score_spark(resumes_df: DataFrame, jobs_df: DataFrame) -> DataFrame:
    """技能匹配分"""
    LOGGER.info("计算技能匹配分...")
    parse_skills = udf(parse_skills_udf, ArrayType(StringType()))

    # 重命名列避免冲突
    resumes_skills = resumes_df.select(
        col("resume_id").alias("res_id"),
        parse_skills(col("skills")).alias("res_skills")
    )
    jobs_skills = jobs_df.select(
        col("job_id").alias("job_id"),
        parse_skills(col("required_skills")).alias("job_skills")
    )

    cross_df = resumes_skills.crossJoin(jobs_skills)

    def skill_match_score(res_skills, job_skills):
        if not job_skills:
            return 100.0
        if not res_skills:
            return 0.0
        matched = len(set(res_skills) & set(job_skills))
        return round(matched / len(job_skills) * 100, 2)

    skill_score_udf = udf(skill_match_score, DoubleType())
    result = cross_df.withColumn("skill_score", skill_score_udf(col("res_skills"), col("job_skills"))) \
        .select(col("res_id").alias("resume_id"), "job_id", "skill_score")
    return result


def compute_education_score_spark(resumes_df: DataFrame, jobs_df: DataFrame) -> DataFrame:
    """学历匹配分"""
    LOGGER.info("计算学历匹配分...")
    education_level = {"大专": 1, "本科": 2, "硕士": 3, "博士": 4}

    def get_level(edu):
        if not edu:
            return 0
        return education_level.get(str(edu).strip(), 0)

    get_level_udf = udf(get_level, IntegerType())

    # 重命名列避免冲突
    resumes_edu = resumes_df.select(
        col("resume_id").alias("res_id"),
        get_level_udf(col("education")).alias("res_level")
    )
    jobs_edu = jobs_df.select(
        col("job_id").alias("job_id"),
        get_level_udf(col("required_education")).alias("job_level")
    )

    cross_df = resumes_edu.crossJoin(jobs_edu)
    result = cross_df.withColumn(
        "education_score",
        when(col("res_level") >= col("job_level"), 100.0).otherwise(0.0)
    ).select(col("res_id").alias("resume_id"), "job_id", "education_score")
    return result


def compute_experience_score_spark(resumes_df: DataFrame, jobs_df: DataFrame) -> DataFrame:
    """经验匹配分"""
    LOGGER.info("计算经验匹配分...")
    # 重命名列避免冲突
    resumes_exp = resumes_df.select(
        col("resume_id").alias("res_id"),
        col("experience_years").alias("res_exp")
    )
    jobs_exp = jobs_df.select(
        col("job_id").alias("job_id"),
        col("min_experience_years").alias("job_exp")
    )
    cross_df = resumes_exp.crossJoin(jobs_exp)
    result = cross_df.withColumn(
        "experience_score",
        when(col("res_exp") >= col("job_exp"), 100.0).otherwise(0.0)
    ).select(col("res_id").alias("resume_id"), "job_id", "experience_score")
    return result


def compute_city_score_spark(resumes_df: DataFrame, jobs_df: DataFrame) -> DataFrame:
    """城市匹配分"""
    LOGGER.info("计算城市匹配分...")
    # 重命名列避免冲突
    resumes_city = resumes_df.select(
        col("resume_id").alias("res_id"),
        col("city").alias("res_city")
    )
    jobs_city = jobs_df.select(
        col("job_id").alias("job_id"),
        col("city").alias("job_city")
    )
    cross_df = resumes_city.crossJoin(jobs_city)
    result = cross_df.withColumn(
        "city_score",
        when(col("res_city") == col("job_city"), 100.0).otherwise(0.0)
    ).select(col("res_id").alias("resume_id"), "job_id", "city_score")
    return result


def compute_composite_score(
    tfidf_df: DataFrame, word2vec_df: DataFrame, skill_df: DataFrame,
    education_df: DataFrame, experience_df: DataFrame, city_df: DataFrame
) -> DataFrame:
    """综合评分"""
    LOGGER.info("计算综合匹配分...")
    result = tfidf_df.join(word2vec_df, on=["resume_id", "job_id"], how="inner")
    result = result.join(skill_df, on=["resume_id", "job_id"], how="inner")
    result = result.join(education_df, on=["resume_id", "job_id"], how="inner")
    result = result.join(experience_df, on=["resume_id", "job_id"], how="inner")
    result = result.join(city_df, on=["resume_id", "job_id"], how="inner")

    for c in ["tfidf_score", "word2vec_score", "skill_score", "education_score", "experience_score", "city_score"]:
        result = result.fillna(0, subset=[c])

    result = result.withColumn(
        "composite_score",
        spark_round(
            col("skill_score") * 0.30 + col("tfidf_score") * 0.20 +
            col("word2vec_score") * 0.15 + col("education_score") * 0.15 +
            col("experience_score") * 0.10 + col("city_score") * 0.05, 2
        )
    )
    return result


def compute_top_n_matches(scores_df: DataFrame, top_n: int = 5) -> Tuple[DataFrame, DataFrame]:
    """Top-N 匹配"""
    LOGGER.info(f"计算 Top-{top_n} 匹配...")
    window_student = Window.partitionBy("resume_id").orderBy(desc("composite_score"))
    student_matches = scores_df.withColumn("rank", row_number().over(window_student)) \
        .filter(col("rank") <= top_n).select("resume_id", "job_id", "composite_score", "rank")

    window_job = Window.partitionBy("job_id").orderBy(desc("composite_score"))
    job_matches = scores_df.withColumn("rank", row_number().over(window_job)) \
        .filter(col("rank") <= top_n).select("resume_id", "job_id", "composite_score", "rank")
    return student_matches, job_matches


def save_to_hdfs(df: DataFrame, hdfs_path: str) -> bool:
    """保存到 HDFS"""
    try:
        df.write.mode("overwrite").option("header", "true").csv(hdfs_path)
        LOGGER.info(f"保存成功: {hdfs_path}")
        return True
    except Exception as e:
        LOGGER.error(f"保存失败: {hdfs_path}, {e}")
        return False


def run_spark_job_complete() -> bool:
    """主流程"""
    LOGGER.info("=" * 60)
    LOGGER.info("开始 PySpark 完整分布式处理")
    LOGGER.info("=" * 60)

    spark = create_spark_session()
    if spark is None:
        return False

    try:
        resumes_raw = read_csv_from_hdfs(spark, f"{HDFS_RAW_PATH}/resumes.csv")
        jobs_raw = read_csv_from_hdfs(spark, f"{HDFS_RAW_PATH}/jobs.csv")
        if resumes_raw is None or jobs_raw is None:
            return False

        resumes_clean = clean_resumes_spark(resumes_raw)
        jobs_clean = clean_jobs_spark(jobs_raw)

        tfidf_scores = compute_tfidf_similarity_spark(resumes_clean, jobs_clean)
        word2vec_scores = compute_word2vec_similarity_spark(resumes_clean, jobs_clean)
        skill_scores = compute_skill_score_spark(resumes_clean, jobs_clean)
        education_scores = compute_education_score_spark(resumes_clean, jobs_clean)
        experience_scores = compute_experience_score_spark(resumes_clean, jobs_clean)
        city_scores = compute_city_score_spark(resumes_clean, jobs_clean)

        final_scores = compute_composite_score(
            tfidf_scores, word2vec_scores, skill_scores,
            education_scores, experience_scores, city_scores
        )

        student_matches, job_matches = compute_top_n_matches(final_scores, top_n=5)

        save_to_hdfs(resumes_clean, f"{HDFS_RESULTS_PATH}/cleaned_resumes")
        save_to_hdfs(jobs_clean, f"{HDFS_RESULTS_PATH}/cleaned_jobs")
        save_to_hdfs(tfidf_scores, f"{HDFS_RESULTS_PATH}/tfidf_scores")
        save_to_hdfs(word2vec_scores, f"{HDFS_RESULTS_PATH}/word2vec_scores")
        save_to_hdfs(final_scores, f"{HDFS_RESULTS_PATH}/final_scores")
        save_to_hdfs(student_matches, f"{HDFS_RESULTS_PATH}/student_matches")
        save_to_hdfs(job_matches, f"{HDFS_RESULTS_PATH}/job_matches")

        LOGGER.info("=" * 60)
        LOGGER.info("PySpark 作业执行完成")
        LOGGER.info(f"清洗后简历: {resumes_clean.count()}")
        LOGGER.info(f"清洗后岗位: {jobs_clean.count()}")
        LOGGER.info(f"最终评分: {final_scores.count()} 条")

        print("\n📊 综合评分示例:")
        final_scores.show(5, truncate=False)
        print("\n📋 学生视角 Top-5:")
        student_matches.show(10, truncate=False)

        return True
    except Exception as e:
        LOGGER.error(f"Spark 作业失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        spark.stop()


def main():
    success = run_spark_job_complete()
    print("\n✅ Spark 作业完成!" if success else "\n❌ Spark 作业失败!")
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())