"""
config.py
全局配置文件
包含路径、参数、权重等配置
"""

import os
import logging
from logging.handlers import RotatingFileHandler

# ==================== 项目根目录 ====================
PROJECT_ROOT = "/home/aodiary/PycharmProjects/resume_matching_project"

# ==================== 数据路径 ====================
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
CLEANED_DIR = os.path.join(OUTPUT_DIR, "cleaned")
FEATURES_DIR = os.path.join(OUTPUT_DIR, "features")
SCORES_DIR = os.path.join(OUTPUT_DIR, "scores")

# 原始数据文件
RAW_RESUME_PATH = os.path.join(DATA_DIR, "resumes.csv")
RAW_JOB_PATH = os.path.join(DATA_DIR, "jobs.csv")
STOPWORDS_PATH = os.path.join(DATA_DIR, "stopwords.txt")
SKILL_ALIAS_PATH = os.path.join(DATA_DIR, "skill_alias.json")

# 清洗后数据文件
CLEANED_RESUME_PATH = os.path.join(CLEANED_DIR, "cleaned_resumes.csv")
CLEANED_JOB_PATH = os.path.join(CLEANED_DIR, "cleaned_jobs.csv")

# ==================== HDFS 配置 ====================
HDFS_NAMENODE = "hdfs://localhost:9870"
HDFS_USER = "aodiary"
HDFS_RAW_PATH = "/resume_matching/raw_data"
HDFS_CLEANED_PATH = "/resume_matching/cleaned_data"

# ==================== Spark 配置 ====================
SPARK_HOME = "/usr/local/spark"
SPARK_MASTER = "local[*]"  # 本地模式，使用所有CPU核心
SPARK_APP_NAME = "ResumeMatchingSpark"
SPARK_DRIVER_MEMORY = "2g"
SPARK_EXECUTOR_MEMORY = "2g"

# ==================== 算法参数 ====================
# Word2Vec 参数
WORD2VEC_PARAMS = {
    "vector_size": 100,
    "window": 5,
    "min_count": 1,
    "workers": 4,
    "epochs": 10
}

# TF-IDF 参数
TFIDF_PARAMS = {
    "max_features": 5000,
    "ngram_range": (1, 2)
}

# ==================== 评分权重 ====================
SCORE_WEIGHTS = {
    "skill_weight": 0.30,      # 技能匹配分
    "tfidf_weight": 0.20,      # TF-IDF相似度分
    "word2vec_weight": 0.15,   # Word2Vec相似度分
    "education_weight": 0.15,  # 学历匹配分
    "experience_weight": 0.10, # 经验匹配分
    "city_weight": 0.05,       # 城市匹配分
    "certificate_weight": 0.05  # 证书匹配分
}

# 学历层级映射（用于比较和评分）
EDUCATION_LEVEL = {
    "大专": 1,
    "本科": 2,
    "硕士": 3,
    "博士": 4
}

# 反向映射（数字转文字）
EDUCATION_LEVEL_REVERSE = {v: k for k, v in EDUCATION_LEVEL.items()}

# ==================== 各维度评分配置 ====================

# 薪资匹配规则（方式A：岗位薪资 ≥ 学生期望 → 100分；低于期望但差额≤20% → 80分；差额>20% → 60分）
SALARY_MATCH_RULES = {
    "full_match_score": 100,      # 岗位薪资 ≥ 期望薪资
    "partial_match_score": 80,    # 差额 ≤ 20%
    "low_match_score": 60,        # 差额 > 20%
    "partial_threshold": 0.2      # 20% 阈值
}

# 城市匹配规则（严格匹配）
CITY_MATCH_SCORE = 100      # 城市相同
CITY_MISMATCH_SCORE = 0     # 城市不同

# 证书匹配规则（严格匹配：岗位要求的证书简历必须有，否则0分）
CERTIFICATE_STRICT_MODE = True

# 经验匹配规则
EXPERIENCE_MATCH_SCORE = 100      # 经验满足要求
EXPERIENCE_MISMATCH_SCORE = 0     # 经验不满足

# 学历匹配规则
EDUCATION_MATCH_SCORE = 100       # 学历满足要求
EDUCATION_MISMATCH_SCORE = 0      # 学历不满足

# ==================== 匹配参数 ====================
TOP_N = 5  # 默认返回前N个匹配结果

# ==================== 日志配置 ====================
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

# 日志格式
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

# 配置日志（同时输出到文件和控制台）
def setup_logger(name=__name__):
    """配置并返回logger实例"""
    logger = logging.getLogger(name)
    
    # 避免重复添加handler
    if logger.handlers:
        return logger
    
    logger.setLevel(logging.INFO)
    
    # 文件处理器（带轮转，单文件最大10MB，保留5个备份）
    file_handler = RotatingFileHandler(
        os.path.join(LOG_DIR, "run.log"),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8"
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT))
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT))
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

# 全局logger实例
LOGGER = setup_logger(__name__)

# ==================== 数据有效性阈值 ====================
VALID_EXPERIENCE_MIN = 0
VALID_EXPERIENCE_MAX = 50

VALID_SALARY_MIN = 0
VALID_SALARY_MAX = 1000000

# ==================== 一键流水线配置 ====================
SKIP_PREPROCESS = False      # 是否跳过数据预处理
SKIP_SIMILARITY = False      # 是否跳过相似度计算
SKIP_SCORING = False         # 是否跳过多维评分
SKIP_MATCHING = False        # 是否跳过匹配与推荐

# ==================== Streamlit 配置 ====================
STREAMLIT_TITLE = "简历-岗位智能匹配系统"
STREAMLIT_ICON = "🎯"
STREAMLIT_PORT = 8501
STREAMLIT_THEME = "light"  # light / dark

# ==================== 经验年限解析映射 ====================
# 处理异常数据如"两年"、"2年"等
EXPERIENCE_YEARS_MAPPING = {
    "零年": 0, "零": 0,
    "一年": 1, "一": 1,
    "两年": 2, "两": 2,
    "三年": 3, "三": 3,
    "四年": 4, "四": 4,
    "五年": 5, "五": 5,
    "六年": 6, "六": 6,
    "七年": 7, "七": 7,
    "八年": 8, "八": 8,
    "九年": 9, "九": 9,
    "十年": 10, "十": 10,
}

# ==================== 薪资解析正则 ====================
# 用于从"一万"、"5000"、"12k"等格式中提取数字
SALARY_PATTERNS = {
    "re_number": r"(\d+(?:\.\d+)?)",           # 纯数字
    "re_k_suffix": r"(\d+(?:\.\d+)?)\s*[kK]",  # 如 12k
    "re_wan": r"(\d+(?:\.\d+)?)\s*万",          # 如 1.5万
    "re_chinese": {
        "一万": 10000, "两万": 20000, "三万": 30000, "四万": 40000, "五万": 50000,
        "六千": 6000, "七千": 7000, "八千": 8000, "九千": 9000,
        "一千": 1000, "两千": 2000, "三千": 3000, "四千": 4000, "五千": 5000,
    }
}

# ==================== 城市列表 ====================
# 用于城市匹配和拓展（可后续增加周边城市降级匹配）
CITIES = [
    "北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "西安", "南京", "南昌",
    "苏州", "重庆", "天津", "长沙", "郑州", "合肥", "青岛", "宁波", "无锡", "厦门"
]

# ==================== 证书标准化映射 ====================
# 补充config中的证书映射（与skill_alias.json配合）
CERTIFICATE_ALIAS = {
    "英语四级": "CET-4",
    "cet-4": "CET-4",
    "大学英语四级": "CET-4",
    "英语六级": "CET-6",
    "cet-6": "CET-6",
    "大学英语六级": "CET-6",
    "计算机二级": "计算机二级",
    "计算机三级": "计算机三级",
    "cfa一级": "CFA-1",
    "cfa": "CFA-1",
    "心理咨询师": "心理咨询师",
    "初级会计证": "初级会计",
    "初级会计职称": "初级会计",
    "人力资源管理师": "人力资源管理师"
}

# ==================== 创建必要的目录 ====================
def ensure_directories():
    """确保所有必要的目录存在"""
    dirs = [
        DATA_DIR,
        OUTPUT_DIR,
        CLEANED_DIR,
        FEATURES_DIR,
        SCORES_DIR,
        LOG_DIR,
        os.path.join(PROJECT_ROOT, "app/pages"),
        os.path.join(PROJECT_ROOT, "app/components"),
        os.path.join(PROJECT_ROOT, "tests"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

# 自动创建目录
ensure_directories()

# ==================== 打印配置摘要 ====================
if __name__ == "__main__":
    print("=" * 50)
    print("配置摘要")
    print("=" * 50)
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"数据目录: {DATA_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"HDFS NameNode: {HDFS_NAMENODE}")
    print(f"Spark Master: {SPARK_MASTER}")
    print(f"评分权重: {SCORE_WEIGHTS}")
    print("=" * 50)