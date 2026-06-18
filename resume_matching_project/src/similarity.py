"""
similarity.py
相似度计算模块
功能：
1. TF-IDF 特征提取与相似度计算
2. Word2Vec 模型训练与相似度计算
3. 文档向量生成
4. 相似度分数归一化与保存
"""

import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from typing import Tuple, Optional, List, Dict, Any
import warnings

warnings.filterwarnings('ignore')

# 导入配置和工具
from src.config import (
    CLEANED_RESUME_PATH, CLEANED_JOB_PATH,
    FEATURES_DIR, SCORES_DIR,
    TFIDF_PARAMS, WORD2VEC_PARAMS,
    LOGGER
)
from src.utils import (
    ensure_dir, save_pickle, load_pickle,
    save_csv, load_csv, normalize_score
)


class TFIDFSimilarity:
    """TF-IDF 相似度计算类"""

    def __init__(self):
        self.vectorizer = None
        self.tfidf_matrix = None
        self.resume_tfidf = None
        self.job_tfidf = None

    def build_corpus(self, resumes: pd.DataFrame, jobs: pd.DataFrame) -> List[str]:
        """
        构建全局语料库
        Args:
            resumes: 清洗后的简历数据（含 segmented_text）
            jobs: 清洗后的岗位数据（含 segmented_text）
        Returns:
            语料库列表
        """
        corpus = []

        # 添加简历文本
        for text in resumes['segmented_text'].tolist():
            if text and text.strip():
                corpus.append(text.strip())
            else:
                corpus.append("")
                LOGGER.warning("简历分词文本为空")

        # 添加岗位文本
        for text in jobs['segmented_text'].tolist():
            if text and text.strip():
                corpus.append(text.strip())
            else:
                corpus.append("")
                LOGGER.warning("岗位分词文本为空")

        LOGGER.info(f"构建语料库完成，共 {len(corpus)} 条文本")
        return corpus

    def fit_transform(self, corpus: List[str]) -> np.ndarray:
        """
        训练 TF-IDF 模型并转换文本
        Args:
            corpus: 语料库列表
        Returns:
            TF-IDF 特征矩阵
        """
        LOGGER.info("开始训练 TF-IDF 模型...")

        self.vectorizer = TfidfVectorizer(
            max_features=TFIDF_PARAMS["max_features"],
            ngram_range=TFIDF_PARAMS["ngram_range"],
            token_pattern=r'(?u)\b\w+\b'
        )

        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        LOGGER.info(f"TF-IDF 模型训练完成，特征维度: {self.tfidf_matrix.shape[1]}")

        return self.tfidf_matrix

    def split_matrix(self, num_resumes: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        分离简历和岗位的 TF-IDF 矩阵
        Args:
            num_resumes: 简历数量
        Returns:
            (resume_matrix, job_matrix)
        """
        if self.tfidf_matrix is None:
            LOGGER.error("TF-IDF 矩阵为空，请先调用 fit_transform")
            return None, None

        resume_matrix = self.tfidf_matrix[:num_resumes]
        job_matrix = self.tfidf_matrix[num_resumes:]

        LOGGER.info(f"分离矩阵: 简历 {resume_matrix.shape[0]} 条, 岗位 {job_matrix.shape[0]} 条")
        return resume_matrix, job_matrix

    def compute_similarity(self, resume_matrix: np.ndarray, job_matrix: np.ndarray) -> np.ndarray:
        """
        计算简历-岗位相似度矩阵
        Args:
            resume_matrix: 简历 TF-IDF 矩阵
            job_matrix: 岗位 TF-IDF 矩阵
        Returns:
            相似度矩阵 (n_resumes × n_jobs)
        """
        LOGGER.info("计算 TF-IDF 余弦相似度...")

        similarity_matrix = cosine_similarity(resume_matrix, job_matrix)
        LOGGER.info(f"相似度矩阵计算完成，形状: {similarity_matrix.shape}")

        return similarity_matrix

    def normalize_similarity(self, similarity_matrix: np.ndarray) -> np.ndarray:
        """
        将相似度转换为百分位排名分数（0-100）
        解决原始相似度过低导致分数集中在低分区间的问题
        """
        # 展平所有分数
        flat_scores = similarity_matrix.flatten()

        # 创建结果矩阵
        result = np.zeros_like(similarity_matrix)

        for i in range(similarity_matrix.shape[0]):
            for j in range(similarity_matrix.shape[1]):
                val = similarity_matrix[i, j]
                # 计算该值在全体中的百分位排名
                # 有多少值小于当前值
                less_count = (flat_scores < val).sum()
                # 有多少值等于当前值
                equal_count = (flat_scores == val).sum()

                if equal_count > 0:
                    # 取中间百分位
                    percentile = (less_count + equal_count / 2) / len(flat_scores) * 100
                else:
                    percentile = less_count / len(flat_scores) * 100

                result[i, j] = round(percentile, 2)

        LOGGER.info(f"百分位映射完成，分数范围: [{result.min():.2f}, {result.max():.2f}], "
                    f"均值: {result.mean():.2f}, 中位数: {np.median(result):.2f}")

        return result

    def save_scores(self, scores: np.ndarray, resumes: pd.DataFrame, jobs: pd.DataFrame) -> bool:
        """
        保存 TF-IDF 相似度分数到 CSV
        Args:
            scores: 归一化后的分数矩阵 (n_resumes × n_jobs)
            resumes: 简历数据
            jobs: 岗位数据
        Returns:
            是否成功
        """
        # 创建 DataFrame
        df_scores = pd.DataFrame(
            scores,
            index=resumes['resume_id'].tolist(),
            columns=jobs['job_id'].tolist()
        )

        # 重置索引，将 resume_id 作为列
        df_scores = df_scores.reset_index().rename(columns={'index': 'resume_id'})

        # 保存
        output_path = os.path.join(SCORES_DIR, "tfidf_scores.csv")
        return save_csv(df_scores, output_path)

    def save_model(self) -> bool:
        """保存 TF-IDF 模型和矩阵"""
        if self.vectorizer is None or self.tfidf_matrix is None:
            LOGGER.error("模型为空，无法保存")
            return False

        # 保存向量化器
        vectorizer_path = os.path.join(FEATURES_DIR, "tfidf_vectorizer.pkl")
        save_pickle(self.vectorizer, vectorizer_path)

        # 保存 TF-IDF 矩阵
        matrix_path = os.path.join(FEATURES_DIR, "tfidf_matrix.pkl")
        save_pickle(self.tfidf_matrix, matrix_path)

        return True

    def load_model(self) -> bool:
        """加载 TF-IDF 模型和矩阵"""
        vectorizer_path = os.path.join(FEATURES_DIR, "tfidf_vectorizer.pkl")
        matrix_path = os.path.join(FEATURES_DIR, "tfidf_matrix.pkl")

        self.vectorizer = load_pickle(vectorizer_path)
        self.tfidf_matrix = load_pickle(matrix_path)

        return self.vectorizer is not None and self.tfidf_matrix is not None

    def run(self, resumes: pd.DataFrame, jobs: pd.DataFrame) -> Optional[np.ndarray]:
        """
        执行完整的 TF-IDF 相似度计算流程
        Args:
            resumes: 清洗后的简历数据
            jobs: 清洗后的岗位数据
        Returns:
            归一化后的相似度分数矩阵
        """
        LOGGER.info("=" * 50)
        LOGGER.info("开始 TF-IDF 相似度计算")

        # 1. 构建语料库
        corpus = self.build_corpus(resumes, jobs)

        # 2. 训练模型并转换
        self.fit_transform(corpus)

        # 3. 分离矩阵
        resume_matrix, job_matrix = self.split_matrix(len(resumes))

        # 4. 计算相似度
        similarity_matrix = self.compute_similarity(resume_matrix, job_matrix)

        # 5. 归一化分数
        scores = self.normalize_similarity(similarity_matrix)

        # 6. 保存结果
        self.save_scores(scores, resumes, jobs)
        self.save_model()

        LOGGER.info("TF-IDF 相似度计算完成")
        return scores


class Word2VecSimilarity:
    """Word2Vec 相似度计算类"""

    def __init__(self):
        self.model = None
        self.resume_vectors = None
        self.job_vectors = None

    def prepare_sentences(self, resumes: pd.DataFrame, jobs: pd.DataFrame) -> List[List[str]]:
        """
        准备训练句子（分词后的词列表）
        Args:
            resumes: 清洗后的简历数据
            jobs: 清洗后的岗位数据
        Returns:
            句子列表，每个句子是词列表
        """
        sentences = []

        # 处理简历文本
        for text in resumes['segmented_text'].tolist():
            if text and text.strip():
                # 分词文本已经是空格分隔，转为列表
                words = text.strip().split()
                if words:
                    sentences.append(words)

        # 处理岗位文本
        for text in jobs['segmented_text'].tolist():
            if text and text.strip():
                words = text.strip().split()
                if words:
                    sentences.append(words)

        LOGGER.info(f"准备训练数据完成，共 {len(sentences)} 个句子")
        return sentences

    def train_model(self, sentences: List[List[str]]) -> Word2Vec:
        """
        训练 Word2Vec 模型
        Args:
            sentences: 训练句子列表
        Returns:
            训练好的 Word2Vec 模型
        """
        LOGGER.info("开始训练 Word2Vec 模型...")
        LOGGER.info(f"参数: vector_size={WORD2VEC_PARAMS['vector_size']}, "
                    f"window={WORD2VEC_PARAMS['window']}, "
                    f"min_count={WORD2VEC_PARAMS['min_count']}")

        model = Word2Vec(
            sentences=sentences,
            vector_size=WORD2VEC_PARAMS["vector_size"],
            window=WORD2VEC_PARAMS["window"],
            min_count=WORD2VEC_PARAMS["min_count"],
            workers=WORD2VEC_PARAMS["workers"],
            epochs=WORD2VEC_PARAMS["epochs"]
        )

        LOGGER.info(f"Word2Vec 模型训练完成，词汇量: {len(model.wv)}")
        return model

    def save_model(self) -> bool:
        """保存 Word2Vec 模型"""
        if self.model is None:
            LOGGER.error("模型为空，无法保存")
            return False

        model_path = os.path.join(FEATURES_DIR, "word2vec_model.pkl")
        return save_pickle(self.model, model_path)

    def load_model(self) -> bool:
        """加载 Word2Vec 模型"""
        model_path = os.path.join(FEATURES_DIR, "word2vec_model.pkl")
        self.model = load_pickle(model_path)
        return self.model is not None

    def document_vector(self, text: str) -> Optional[np.ndarray]:
        """
        计算文档向量（平均词向量）
        Args:
            text: 分词后的文本（空格分隔）
        Returns:
            文档向量，如果无法计算返回 None
        """
        if not text or not text.strip():
            return None

        words = text.strip().split()
        if not words:
            return None

        # 获取所有词的词向量
        vectors = []
        for word in words:
            if word in self.model.wv:
                vectors.append(self.model.wv[word])

        if not vectors:
            return None

        # 平均所有词向量
        return np.mean(vectors, axis=0)

    def compute_all_vectors(self, resumes: pd.DataFrame, jobs: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算所有简历和岗位的文档向量
        Args:
            resumes: 简历数据
            jobs: 岗位数据
        Returns:
            (resume_vectors, job_vectors)
        """
        LOGGER.info("计算文档向量...")

        resume_vectors = []
        job_vectors = []

        # 计算简历向量
        valid_resume_indices = []
        for idx, text in enumerate(resumes['segmented_text'].tolist()):
            vec = self.document_vector(text)
            if vec is not None:
                resume_vectors.append(vec)
                valid_resume_indices.append(idx)
            else:
                LOGGER.warning(f"简历 {resumes.iloc[idx]['resume_id']} 无法生成向量")

        # 计算岗位向量
        valid_job_indices = []
        for idx, text in enumerate(jobs['segmented_text'].tolist()):
            vec = self.document_vector(text)
            if vec is not None:
                job_vectors.append(vec)
                valid_job_indices.append(idx)
            else:
                LOGGER.warning(f"岗位 {jobs.iloc[idx]['job_id']} 无法生成向量")

        resume_vectors = np.array(resume_vectors)
        job_vectors = np.array(job_vectors)

        LOGGER.info(f"文档向量计算完成: 简历 {len(resume_vectors)} 条, 岗位 {len(job_vectors)} 条")

        # 保存向量
        self.resume_vectors = resume_vectors
        self.job_vectors = job_vectors

        # 保存到文件
        save_pickle(resume_vectors, os.path.join(FEATURES_DIR, "resume_vectors.pkl"))
        save_pickle(job_vectors, os.path.join(FEATURES_DIR, "job_vectors.pkl"))

        return resume_vectors, job_vectors

    def compute_similarity(self, resume_vectors: np.ndarray, job_vectors: np.ndarray) -> np.ndarray:
        """
        计算简历-岗位余弦相似度
        Args:
            resume_vectors: 简历向量矩阵
            job_vectors: 岗位向量矩阵
        Returns:
            相似度矩阵
        """
        LOGGER.info("计算 Word2Vec 余弦相似度...")

        similarity_matrix = cosine_similarity(resume_vectors, job_vectors)
        LOGGER.info(f"相似度矩阵计算完成，形状: {similarity_matrix.shape}")

        return similarity_matrix

    def normalize_similarity(self, similarity_matrix: np.ndarray) -> np.ndarray:
        """
        将相似度归一化到 0-100 分
        Args:
            similarity_matrix: 原始相似度矩阵 (可能包含负数)
        Returns:
            归一化后的分数矩阵 (0-100)
        """
        # 余弦相似度范围是 [-1, 1]，需要归一化到 [0, 1]
        min_val = similarity_matrix.min()
        max_val = similarity_matrix.max()

        if max_val == min_val:
            normalized = np.full_like(similarity_matrix, 50.0)
        else:
            normalized = (similarity_matrix - min_val) / (max_val - min_val)

        # 转换为 0-100
        scores = normalized * 100
        scores = np.round(scores, 2)

        LOGGER.info(f"相似度归一化完成，原始范围: [{min_val:.4f}, {max_val:.4f}], "
                    f"分数范围: [{scores.min():.2f}, {scores.max():.2f}]")

        return scores

    def save_scores(self, scores: np.ndarray, resumes: pd.DataFrame, jobs: pd.DataFrame) -> bool:
        """
        保存 Word2Vec 相似度分数到 CSV
        Args:
            scores: 归一化后的分数矩阵
            resumes: 简历数据
            jobs: 岗位数据
        Returns:
            是否成功
        """
        # 创建 DataFrame
        df_scores = pd.DataFrame(
            scores,
            index=resumes['resume_id'].tolist(),
            columns=jobs['job_id'].tolist()
        )

        df_scores = df_scores.reset_index().rename(columns={'index': 'resume_id'})

        output_path = os.path.join(SCORES_DIR, "word2vec_scores.csv")
        return save_csv(df_scores, output_path)

    def run(self, resumes: pd.DataFrame, jobs: pd.DataFrame) -> Optional[np.ndarray]:
        """
        执行完整的 Word2Vec 相似度计算流程
        Args:
            resumes: 清洗后的简历数据
            jobs: 清洗后的岗位数据
        Returns:
            归一化后的相似度分数矩阵
        """
        LOGGER.info("=" * 50)
        LOGGER.info("开始 Word2Vec 相似度计算")

        # 1. 准备训练句子
        sentences = self.prepare_sentences(resumes, jobs)

        if len(sentences) < 2:
            LOGGER.error("训练数据不足，无法训练 Word2Vec 模型")
            return None

        # 2. 训练模型
        self.model = self.train_model(sentences)

        # 3. 计算文档向量
        resume_vectors, job_vectors = self.compute_all_vectors(resumes, jobs)

        if len(resume_vectors) == 0 or len(job_vectors) == 0:
            LOGGER.error("无法生成文档向量")
            return None

        # 4. 计算相似度
        similarity_matrix = self.compute_similarity(resume_vectors, job_vectors)

        # 5. 归一化分数
        scores = self.normalize_similarity(similarity_matrix)

        # 6. 保存结果
        self.save_scores(scores, resumes, jobs)
        self.save_model()

        LOGGER.info("Word2Vec 相似度计算完成")
        return scores


class SimilarityCalculator:
    """相似度计算主类，整合 TF-IDF 和 Word2Vec"""

    def __init__(self):
        self.tfidf = TFIDFSimilarity()
        self.word2vec = Word2VecSimilarity()
        self.tfidf_scores = None
        self.word2vec_scores = None

    def load_data(self) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """
        加载清洗后的数据
        Returns:
            (resumes, jobs)
        """
        LOGGER.info("加载清洗后的数据...")

        # 检查文件是否存在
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

        # 确保有 segmented_text 列
        if 'segmented_text' not in resumes.columns:
            LOGGER.error("简历数据缺少 segmented_text 列，请先运行预处理")
            return None, None
        if 'segmented_text' not in jobs.columns:
            LOGGER.error("岗位数据缺少 segmented_text 列，请先运行预处理")
            return None, None

        LOGGER.info(f"数据加载完成: 简历 {len(resumes)} 条, 岗位 {len(jobs)} 条")
        return resumes, jobs

    def run_tfidf(self, resumes: pd.DataFrame, jobs: pd.DataFrame) -> Optional[np.ndarray]:
        """运行 TF-IDF 相似度计算"""
        self.tfidf_scores = self.tfidf.run(resumes, jobs)
        return self.tfidf_scores

    def run_word2vec(self, resumes: pd.DataFrame, jobs: pd.DataFrame) -> Optional[np.ndarray]:
        """运行 Word2Vec 相似度计算"""
        self.word2vec_scores = self.word2vec.run(resumes, jobs)
        return self.word2vec_scores

    def run(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        执行完整的相似度计算流程
        Returns:
            (tfidf_scores, word2vec_scores)
        """
        LOGGER.info("=" * 60)
        LOGGER.info("开始相似度计算流程")
        LOGGER.info("=" * 60)

        # 确保输出目录存在
        ensure_dir(FEATURES_DIR)
        ensure_dir(SCORES_DIR)

        # 加载数据
        resumes, jobs = self.load_data()
        if resumes is None or jobs is None:
            LOGGER.error("数据加载失败")
            return None, None

        # 运行 TF-IDF
        tfidf_scores = self.run_tfidf(resumes, jobs)

        # 运行 Word2Vec
        word2vec_scores = self.run_word2vec(resumes, jobs)

        LOGGER.info("=" * 60)
        LOGGER.info("相似度计算流程完成")
        LOGGER.info("=" * 60)

        return tfidf_scores, word2vec_scores


def main():
    """主函数"""
    calculator = SimilarityCalculator()
    tfidf_scores, word2vec_scores = calculator.run()

    if tfidf_scores is not None and word2vec_scores is not None:
        print("\n✅ 相似度计算成功完成！")
        print(f"   TF-IDF 分数形状: {tfidf_scores.shape}")
        print(f"   Word2Vec 分数形状: {word2vec_scores.shape}")
        print(f"\n   输出文件:")
        print(f"   - {FEATURES_DIR}/tfidf_matrix.pkl")
        print(f"   - {FEATURES_DIR}/word2vec_model.pkl")
        print(f"   - {FEATURES_DIR}/resume_vectors.pkl")
        print(f"   - {FEATURES_DIR}/job_vectors.pkl")
        print(f"   - {SCORES_DIR}/tfidf_scores.csv")
        print(f"   - {SCORES_DIR}/word2vec_scores.csv")
    else:
        print("\n❌ 相似度计算失败！")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())