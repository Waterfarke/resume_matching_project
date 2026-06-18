```markdown
🎯 简历-岗位智能匹配系统

基于 Python + 机器学习 + PySpark + Streamlit 的智能人岗匹配系统
📋 目录

1. [项目简介](#项目简介)
2. [项目背景与意义](#项目背景与意义)
3. [技术栈](#技术栈)
4. [系统架构](#系统架构)
5. [项目结构](#项目结构)
6. [快速开始](#快速开始)
7. [核心功能详解](#核心功能详解)
8. [算法设计](#算法设计)
9. [评分体系](#评分体系)
10. [大数据集成](#大数据集成)
11. [可视化展示](#可视化展示)
12. [输出结果说明](#输出结果说明)
13. [运行命令汇总](#运行命令汇总)
14. [常见问题与解决方案](#常见问题与解决方案)
15. [项目验收要点](#项目验收要点)
16. [小组分工建议](#小组分工建议)
17. [总结与展望](#总结与展望)
```

项目简介

本项目是一套完整的**简历与岗位智能匹配系统**，基于 Python、机器学习、PySpark 大数据框架及 Streamlit 可视化技术构建。系统支持简历和岗位原始数据的清洗、文本特征提取、多算法相似度计算、多维度综合评分、智能匹配排序、推荐理由生成、大数据分布式处理及可视化页面展示等全流程功能。

系统实现了**双向智能匹配**：

- **学生视角**：为求职者推荐最匹配的岗位
- **企业视角**：为招聘岗位筛选最合适的候选人

系统有效解决了传统人工招聘和求职筛选中存在的效率低、匹配精准度差、缺乏量化依据等问题，具备落地实用性与教学实践价值。

---

## 项目背景与意义

### 现实问题

在真实的招聘场景中，企业和求职者面临着诸多挑战：

- **简历数量庞大**：企业收到成百上千份简历，人工筛选耗时耗力
- **判断标准不一致**：不同招聘人员对同一份简历的评价可能不同
- **信息提取困难**：简历和岗位信息都是非结构化文本，关键信息提取费时
- **匹配缺乏量化**：传统筛选缺少客观的量化评分依据
- **求职者迷茫**：学生不知道自己适合什么岗位，也不知道还缺少哪些能力

### 项目目标

本项目旨在解决上述问题，具体目标包括：

| 目标类型     | 具体内容                                                                        |
| -------- | --------------------------------------------------------------------------- |
| **功能目标** | 完成数据预处理、TF-IDF与Word2Vec双算法相似度计算、多维度评分、Top-N智能匹配、推荐解释、分布式数据处理、Web可视化展示七大核心功能 |
| **技术目标** | 熟练运用自然语言处理、机器学习特征工程、PySpark分布式计算、前端可视化等技术，搭建标准化、模块化、可扩展的项目架构                |
| **落地目标** | 项目代码规范、流程完整、可直接运行，可视化页面交互流畅，大数据模块运行正常，输出完整的结果文件与项目文档                        |

### 适用场景

- 校园求职匹配（学生寻找实习/就业岗位）
- 企业轻量化招聘筛选（HR快速筛选候选人）
- 人力资源岗位智能适配
- 简历优化参考（了解自己与目标岗位的差距）
- 大数据与人工智能专业的综合实训项目

---

## 技术栈

| 类别        | 技术                 | 版本/说明               |
| --------- | ------------------ | ------------------- |
| **开发语言**  | Python             | 3.12                |
| **操作系统**  | Ubuntu             | 24.04 虚拟机           |
| **数据处理**  | Pandas, NumPy      | 数据清洗与处理             |
| **中文分词**  | Jieba              | 中文文本分词              |
| **机器学习**  | Scikit-learn       | TF-IDF 特征提取与相似度计算   |
| **词向量**   | Gensim             | Word2Vec 模型训练与语义相似度 |
| **大数据框架** | Hadoop HDFS        | 分布式文件存储             |
| **分布式计算** | PySpark 3.5+       | 分布式数据处理与机器学习        |
| **可视化**   | Streamlit          | Web 交互界面            |
| **图表库**   | Plotly, Matplotlib | 数据可视化图表             |
| **开发工具**  | PyCharm            | IDE                 |
| **虚拟化**   | VMware             | 虚拟机平台               |

---

## 系统架构

系统采用**分层模块化架构**，共分为七大层级，各模块解耦独立、各司其职，便于迭代优化与维护。

### 架构图

```flowchart
┌──────────────────────────────────────────────────────────────┐
│                      可视化展示层                              │
│         Streamlit 双视角页面（学生视角 + 岗位视角）               │
├──────────────────────────────────────────────────────────────┤
│                      评分匹配层                                │
│     技能评分 | 学历评分 | 经验评分 | 城市评分 | 综合评分            │
├──────────────────────────────────────────────────────────────┤
│                      特征工程层                                │
│          TF-IDF 矩阵 | Word2Vec 模型 | 文档向量                 │
├──────────────────────────────────────────────────────────────┤
│                      预处理层                                 │
│      数据清洗 | 空值处理 | 中文分词 | 技能标准化                   │
├──────────────────────────────────────────────────────────────┤
│                      数据层                                   │
│     resumes.csv | jobs.csv | stopwords.txt | skill_alias.json│
├──────────────────────────────────────────────────────────────┤
│                    大数据处理层                                │
│              HDFS 存储 | PySpark 分布式处理                    │
├──────────────────────────────────────────────────────────────┤
│                      工具支撑层                                │
│       配置文件 | 工具函数 | 日志记录 | 单元测试                    │
└──────────────────────────────────────────────────────────────┘
```

### 数据流转流程

```sequence
原始数据 (resumes.csv, jobs.csv)
        ↓
    数据预处理（清洗、分词、标准化）
        ↓
    特征提取（TF-IDF 矩阵、Word2Vec 模型、文档向量）
        ↓
    相似度计算（TF-IDF 余弦相似度 + Word2Vec 余弦相似度）
        ↓
    多维评分（技能、学历、经验、城市、薪资、证书）
        ↓
    综合权重评分（加权计算总分）
        ↓
    Top-N 智能匹配 + 推荐理由生成
        ↓
    Streamlit 可视化展示 + 结果导出
```

## 项目结构

```flowchart
/home/aodiary/PycharmProjects/resume_matching_project/
│
├── data/                              # 原始输入数据目录
│   ├── resumes.csv                    # 原始简历数据（35条，含30条正确+5条异常）
│   ├── jobs.csv                       # 原始岗位数据（10条，覆盖多行业）
│   ├── stopwords.txt                  # 停用词表（约330个停用词）
│   └── skill_alias.json               # 技能别名映射配置（80+映射规则）
│
├── output/                            # 全流程输出结果目录
│   ├── cleaned/                       # 清洗后标准化数据
│   │   ├── cleaned_resumes.csv        # 清洗后简历（含分词字段）
│   │   └── cleaned_jobs.csv           # 清洗后岗位（含分词字段）
│   ├── features/                      # 模型与特征向量文件
│   │   ├── tfidf_vectorizer.pkl       # TF-IDF 向量化器
│   │   ├── tfidf_matrix.pkl           # TF-IDF 特征矩阵
│   │   ├── word2vec_model.pkl         # Word2Vec 模型
│   │   ├── resume_vectors.pkl         # 简历文档向量
│   │   └── job_vectors.pkl            # 岗位文档向量
│   ├── scores/                        # 各维度评分结果
│   │   ├── tfidf_scores.csv           # TF-IDF 相似度分数
│   │   ├── word2vec_scores.csv        # Word2Vec 相似度分数
│   │   └── dimension_scores.csv       # 全维度综合评分
│   ├── top_matches.csv                # 最终 Top-N 匹配结果
│   └── explainable_results.csv        # 带推荐理由的完整结果
│
├── src/                               # 核心源代码目录
│   ├── __init__.py                    # 包标识文件
│   ├── config.py                      # 全局配置（路径、权重、参数）
│   ├── utils.py                       # 通用工具函数
│   ├── preprocess.py                  # 数据预处理核心脚本
│   ├── similarity.py                  # 双算法相似度计算
│   ├── scoring.py                     # 多维度综合评分
│   ├── matcher.py                     # Top-N 匹配引擎
│   ├── explainer.py                   # 推荐理由智能生成
│   ├── hdfs_utils.py                  # HDFS 文件操作工具
│   ├── hdfs_setup.py                  # HDFS 环境设置脚本
│   └── spark_job_complete.py          # PySpark 完整分布式处理作业
│
├── app/                               # Streamlit 可视化应用
│   ├── app.py                         # 应用主入口
│   ├── pages/                         # 多业务页面
│   │   ├── student_view.py            # 学生求职匹配视角
│   │   └── job_view.py                # 岗位招聘筛选视角
│   └── components/                    # 可复用可视化组件
│       └── charts.py                  # 评分、技能对比图表
│
├── logs/                              # 项目运行日志
│   └── run.log
│
├── run_pipeline.py                    # 全流程一键启动脚本
└── README.md                          # 项目部署运行文档
```

### 1. 环境准备

#### 1.1 虚拟机环境

确保 Ubuntu 24.04 虚拟机已安装并配置好以下组件：

```bash
##### 检查 Hadoop 进程
jps

# 应看到以下进程（Hadoop 运行时）

NameNode, DataNode, ResourceManager, NodeManager
```



```
#### 1.2 Python 虚拟环境

```bash
# 进入项目目录
cd /home/aodiary/PycharmProjects/resume_matching_project

# 创建虚拟环境（推荐 Python 3.12）
python3.12 -m venv .venv

# 激活虚拟环境
source .venv/bin/activate

# 升级 pip
pip install --upgrade pip
```

### 2. 安装依赖

```bash
# 一次性安装所有依赖
pip install -r requirements.txt

# 或分别安装核心依赖
pip install pandas numpy jieba scikit-learn gensim
pip install pyspark streamlit plotly matplotlib
```

### 3. 准备数据

数据文件已包含在项目中，位于 `data/` 目录：

| 文件                 | 说明     | 数量                   |
| ------------------ | ------ | -------------------- |
| `resumes.csv`      | 简历数据   | 35条（30正确 + 5异常测试）    |
| `jobs.csv`         | 岗位数据   | 10条（覆盖计算机、金融、心理、医学等） |
| `stopwords.txt`    | 停用词表   | 约330个                |
| `skill_alias.json` | 技能别名映射 | 80+映射规则              |

### 4. 运行一键流水线

```bash
# 运行全流程（预处理 → 相似度 → 评分 → 匹配）
python run_pipeline.py

# 跳过某些阶段（适用于调试）
python run_pipeline.py --skip-preprocess --skip-similarity

# 强制重新运行所有模块
python run_pipeline.py --run-all
```

### 5. 启动可视化界面

```bash
# 设置 Python 路径
export PYTHONPATH=/home/aodiary/PycharmProjects/resume_matching_project

# 启动 Streamlit 应用
streamlit run app/app.py

# 或一行命令
PYTHONPATH=. streamlit run app/app.py
```

浏览器自动打开 `http://localhost:8501`

### 6. 大数据版（HDFS + PySpark）

```bash
# 步骤1：创建 HDFS 目录并上传数据
python -m src.hdfs_setup

# 步骤2：验证 HDFS 上传结果
hdfs dfs -ls /resume_matching/raw_data/

# 步骤3：运行 PySpark 完整分布式处理
python -m src.spark_job_complete

# 步骤4：查看 HDFS 结果
hdfs dfs -ls /resume_matching/results/
hdfs dfs -cat /resume_matching/results/student_matches/part-*.csv | head -20
```

---

## 核心功能详解

### 功能一：数据预处理

**目标**：将原始非结构化文本数据转换为结构化、标准化的分析数据。

**实现步骤**：

1. **数据校验**
   
   - 文件存在性检查
   
   - 字段完整性验证
   
   - 空值检测与统计

2. **异常数据清理**
   
   - 过滤 resume_id/name 为空的记录
   
   - 过滤 education/city 为空的记录
   
   - 过滤 skills 为空的记录
   
   - 解析并验证经验年限（支持"两年"→2、"2年"→2）
   
   - 解析并验证期望薪资（支持"12k"→12000、"1.5万"→15000）

3. **文本拼接**
   
   - 简历语料：技能 + 项目经历 + 自我描述 + 专业
   
   - 岗位语料：岗位名称 + 技能要求 + 岗位描述

4. **中文分词**
   
   - 使用 Jieba 分词器
   
   - 加载停用词表过滤无效词汇
   
   - 过滤单字词和纯数字

5. **技能标准化**
   
   - 加载技能别名映射文件
   
   - 统一不同写法为标准技能名称
   
   - 例如：`py`、`python语言` → `Python`

**输出文件**：

- `output/cleaned/cleaned_resumes.csv`（含 `segmented_text` 分词字段）
- `output/cleaned/cleaned_jobs.csv`（含 `segmented_text` 分词字段）

### 功能二：文本相似度计算

系统采用**双算法**计算文本相似度，兼顾词面匹配和语义匹配。

#### TF-IDF 算法

**原理**：TF-IDF（Term Frequency-Inverse Document Frequency）是一种用于信息检索与文本挖掘的常用加权技术。它评估一个词语对于一个文档集或语料库中的一份文档的重要程度。

- **词频（TF）**：词语在文档中出现的频率
- **逆文档频率（IDF）**：词语在语料库中出现的频率的倒数

**实现步骤**：

1. 构建全局语料库（简历文本 + 岗位文本）
2. 使用 `TfidfVectorizer` 计算 TF-IDF 特征矩阵
3. 计算简历与岗位之间的余弦相似度
4. 将相似度归一化到 0-100 分

#### Word2Vec 算法

**原理**：Word2Vec 是一种将词语映射到向量空间的技术，语义相近的词语在向量空间中距离更近。

**实现步骤**：

1. 准备训练句子（分词后的文本列表）
2. 训练 Word2Vec 模型（向量维度 100，窗口大小 5）
3. 计算文档向量（平均词向量）
4. 计算余弦相似度
5. 将相似度归一化到 0-100 分

#### 双算法对比

| 特性   | TF-IDF      | Word2Vec     |
| ---- | ----------- | ------------ |
| 关注点  | 词面重合度       | 词语语义         |
| 优点   | 可解释性强，捕捉关键词 | 能发现同义词，语义泛化好 |
| 缺点   | 无法理解同义词     | 小数据集效果不稳定    |
| 适用场景 | 硬性关键词匹配     | 语义相关性判断      |

**输出文件**：

- `output/features/tfidf_matrix.pkl`、`output/features/word2vec_model.pkl`
- `output/scores/tfidf_scores.csv`、`output/scores/word2vec_scores.csv`

### 功能三：多维评分

系统不仅依赖文本相似度，还结合多个业务维度进行综合评分。

#### 评分维度详解

| 评分项               | 权重  | 计算方式                   | 说明          |
| ----------------- | --- | ---------------------- | ----------- |
| **技能匹配分**         | 30% | `匹配技能数 / 岗位技能总数 × 100` | 核心筛选门槛，权重最高 |
| **TF-IDF 相似度分**   | 20% | 余弦相似度 × 100（经百分位映射）    | 关键词层面匹配     |
| **Word2Vec 相似度分** | 15% | 余弦相似度 × 100            | 语义层面匹配      |
| **学历匹配分**         | 15% | 满足要求得100，否则0           | 硬性门槛        |
| **经验匹配分**         | 10% | 满足要求得100，否则0           | 年限要求        |
| **城市匹配分**         | 5%  | 相同得100，不同得0            | 严格匹配        |
| **证书匹配分**         | 5%  | 持有证书得100，否则0           | 严格匹配        |

#### 权重设计依据

- **技能匹配分（30%）**：权重最高，因为技能是企业筛选简历的第一道门槛
- **TF-IDF分（20%）**：反映简历与岗位在关键词层面的重合度，捕捉硬性要求
- **Word2Vec分（15%）**：作为TF-IDF的补充，捕捉语义相关但字面不同的表达
- **学历分（15%）**：重要硬性门槛，不满足通常一票否决
- **经验分（10%）**：对实习/初级岗位要求不高，但对高级岗位重要
- **城市分（5%）**：城市可协商调整，权重较低
- **证书分（5%）**：通常是加分项而非必要条件

#### 综合匹配分公式

```
综合匹配分 = 技能分 × 0.30 
           + TF-IDF分 × 0.20 
           + Word2Vec分 × 0.15 
           + 学历分 × 0.15 
           + 经验分 × 0.10 
           + 城市分 × 0.05 
           + 证书分 × 0.05
```

**输出文件**：`output/scores/dimension_scores.csv`

### 功能四：智能匹配与推荐解释

#### Top-N 匹配算法

系统支持两种视角的 Top-N 匹配：

1. **学生视角**：为每个学生推荐综合分数最高的前 N 个岗位
2. **岗位视角**：为每个岗位推荐综合分数最高的前 N 个候选人

#### 推荐理由生成

系统自动生成自然语言推荐理由，包含以下信息：

- ✅ 共同技能（如"Python、SQL、数据分析"）
- ❌ 缺失技能（如"Spark、Hadoop"）
- 📚 学历匹配情况（如"本科 ≥ 本科"）
- 💼 经验匹配情况（如"2年 ≥ 1年"）
- 🏙️ 城市匹配情况（如"南昌"）
- 💰 薪资匹配情况（如"完全匹配"或"略低于期望"）
- 📜 证书匹配情况
- 📊 综合匹配度评级（高/中/低）

**推荐理由示例**：

> 技能高度匹配，掌握了Python、SQL、数据分析等核心技能；学历满足要求（本科 ≥ 本科）；经验年限符合要求（2年 ≥ 1年）；期望城市与岗位城市一致（南昌）；持有英语四级证书。综合匹配度较高，强烈推荐。

**输出文件**：

- `output/top_matches.csv`（简洁的 Top-N 匹配结果）
- `output/explainable_results.csv`（带推荐理由的完整结果）

### 功能五：可视化展示

系统使用 Streamlit 构建交互式 Web 界面，提供两个主要视角：

#### 学生求职匹配视角

- 左侧选择学生和 Top-N 数量
- 显示学生基本信息（姓名、学历、经验、期望城市）
- 展示推荐岗位列表（可展开查看详情）
- 各维度分数柱状图
- 技能匹配/缺失分析饼图
- 自然语言推荐理由
- 支持下载推荐结果 CSV

#### 岗位招聘筛选视角

- 左侧选择岗位和 Top-N 数量
- 显示岗位基本信息（岗位名称、公司、学历要求、城市）
- 展示岗位技能要求
- 展示候选人列表（可展开查看详情）
- 各维度分数柱状图
- 技能匹配详情
- 推荐理由说明
- 支持下载候选人推荐 CSV

### 功能六：大数据处理

#### HDFS 数据管理

```bash
# HDFS 目录结构
/resume_matching/
├── raw_data/           # 原始数据
│   ├── resumes.csv
│   ├── jobs.csv
│   ├── stopwords.txt
│   └── skill_alias.json
├── cleaned_data/       # 清洗后数据
└── results/            # 处理结果
    ├── cleaned_resumes/
    ├── cleaned_jobs/
    ├── tfidf_scores/
    ├── word2vec_scores/
    ├── final_scores/
    ├── student_matches/
    └── job_matches/
```

#### PySpark 分布式处理

使用 PySpark 实现以下功能：

1. **数据清洗**
   
   - 空值填充
   
   - 数据去重
   
   - 字段标准化

2. **Spark MLlib TF-IDF**
   
   - Tokenizer 分词
   
   - HashingTF 词频计算
   
   - IDF 逆文档频率
   
   - 余弦相似度计算

3. **Spark MLlib Word2Vec**
   
   - Word2Vec 模型训练
   
   - 文档向量生成
   
   - 余弦相似度计算

4. **多维评分**
   
   - 技能匹配分（UDF 实现）
   
   - 学历匹配分
   
   - 经验匹配分
   
   - 城市匹配分

5. **结果写回 HDFS**
   
   - 所有中间结果和最终结果保存到 HDFS

---

## 输出结果说明

### 1. cleaned_resumes.csv / cleaned_jobs.csv

清洗后的数据文件，包含 `segmented_text` 分词字段。

**示例（简历）**：

```csv
resume_id,name,education,skills,experience_years,city,segmented_text
R001,张明,本科,"Python;SQL;数据分析",0,南昌,"python sql 数据分析 电商 销售 数据 分析 实习 经验"
```

### 2. tfidf_scores.csv / word2vec_scores.csv

相似度分数矩阵，行是简历，列是岗位。

**示例**：

```csv
resume_id,J001,J002,J003,...
R001,85.5,72.3,45.2,...
R002,78.9,88.1,52.4,...
```

### 3. dimension_scores.csv

全维度综合评分，包含所有维度的明细分数。

```
| 字段 | 说明 |
|------|------|
| resume_id | 简历ID |
| job_id | 岗位ID |
| skill_score | 技能匹配分 |
| tfidf_score | TF-IDF相似度分 |
| word2vec_score | Word2Vec相似度分 |
| education_score | 学历匹配分 |
| experience_score | 经验匹配分 |
| city_score | 城市匹配分 |
| salary_score | 薪资匹配分 |
| certificate_score | 证书匹配分 |
| composite_score | 综合匹配分 |
| matched_skills | 匹配的技能 |
| missing_skills | 缺失的技能 |
```

### 4. top_matches.csv

Top-N 匹配结果，包含学生视角和岗位视角。

```
| 字段 | 说明 |
|------|------|
| type | 匹配类型（student_to_job / job_to_student） |
| source_id | 源ID（学生ID或岗位ID） |
| target_id | 目标ID（岗位ID或学生ID） |
| composite_score | 综合匹配分 |
| rank | 排名（1-N） |
```

### 5. explainable_results.csv

```
| 字段 | 说明 |
|------|------|
| resume_id | 简历ID |
| resume_name | 学生姓名 |
| job_id | 岗位ID |
| job_title | 岗位名称 |
| company | 公司名称 |
| composite_score | 综合匹配分 |
| skill_score | 技能匹配分 |
| matched_skills | 匹配的技能 |
| missing_skills | 缺失的技能 |
| education_score | 学历匹配分 |
| experience_score | 经验匹配分 |
| city_score | 城市匹配分 |
| salary_score | 薪资匹配分 |
| certificate_score | 证书匹配分 |
| tfidf_score | TF-IDF相似度分 |
| word2vec_score | Word2Vec相似度分 |
| recommendation_reason | 推荐理由 |
```

---

## 运行命令汇总

### 基础运行

```bash
# 进入项目目录
cd /home/aodiary/PycharmProjects/resume_matching_project

# 激活虚拟环境
source .venv/bin/activate

# 一键运行全流程
python run_pipeline.py

# 启动可视化界面
streamlit run app/app.py
```

### 分阶段运行

```bash
# 只运行数据预处理
python -m src.preprocess

# 只运行相似度计算
python -m src.similarity

# 只运行多维评分
python -m src.scoring

# 只运行匹配与推荐
python -m src.matcher
```

### 大数据运行

```bash
# HDFS 环境设置
python -m src.hdfs_setup

# PySpark 完整处理
python -m src.spark_job_complete

# 查看 HDFS 结果
hdfs dfs -ls /resume_matching/results/
hdfs dfs -cat /resume_matching/results/student_matches/part-*.csv | head -20
```

### 测试与调试

```bash
# 运行单元测试
python -m pytest tests/

# 查看运行日志
tail -f logs/run.log

# 检查 HDFS 状态
hdfs dfsadmin -report

# 检查 Spark 状态
spark-submit --version
```

---

## 常见问题与解决方案

### Q1: 运行流水线时提示找不到模块？

**错误信息**：`ModuleNotFoundError: No module named 'src'`

**解决方案**：

```bash
# 设置 PYTHONPATH
export PYTHONPATH=/home/aodiary/PycharmProjects/resume_matching_project

# 或在运行命令前加上
PYTHONPATH=. python run_pipeline.py
```

### Q2: PySpark 报错 cloudpickle 相关问题？

**错误信息**：`TypeError: code() argument 13 must be str, not int`

**解决方案**：

```bash
# 方案一：降级 PySpark
pip install pyspark==3.5.0

# 方案二：使用 Python 3.10
python3.10 -m venv venv310
source venv310/bin/activate
pip install pyspark
```

### Q3: HDFS 命令找不到？

**错误信息**：`hdfs: command not found`

**解决方案**：

```bash
# 重新加载环境变量
source ~/.bashrc

# 或手动设置
export HADOOP_HOME=/usr/local/hadoop
export PATH=$PATH:$HADOOP_HOME/bin
```

### Q4: Streamlit 页面空白或报错？

**可能原因**：未运行流水线生成结果文件

**解决方案**：

```bash
# 先运行流水线生成数据
python run_pipeline.py

# 再启动可视化
streamlit run app/app.py
```

### Q5: 技能匹配分数为 0？

**可能原因**：技能别名映射未生效

**检查方法**：

```bash
# 查看 skill_alias.json 是否正确配置
cat data/skill_alias.json

# 检查简历和岗位中的技能是否在映射表中
```

### Q6: 内存不足错误？

**解决方案**：

```bash
# 减少数据量（使用较小的数据集）
# 或在 config.py 中调整 Spark 内存配置
SPARK_DRIVER_MEMORY = "1g"
SPARK_EXECUTOR_MEMORY = "1g"
```

### Q7: jieba 分词效果不理想？

**解决方案**：

```bash
# 加载自定义词典
jieba.load_userdict("data/custom_dict.txt")

# 或调整停用词表
# 在 stopwords.txt 中添加/删除词汇
```

---

## 项目验收要点

### 环境验收

- [x] Ubuntu 24.04 虚拟机正常运行
- [x] Hadoop 进程正常（jps 看到 NameNode、DataNode）
- [x] HDFS Web 页面可访问（http://localhost:9870）
- [x] YARN Web 页面可访问（http://localhost:8088）
- [x] Python 虚拟环境已创建并激活
- [x] 所有依赖包已安装

### 功能验收

- [x] `run_pipeline.py` 一键运行无报错
- [x] `output/cleaned/` 目录生成清洗后数据
- [x] `output/scores/` 目录生成评分文件
- [x] `output/top_matches.csv` 和 `explainable_results.csv` 生成
- [x] Streamlit 页面正常启动
- [x] 学生视角可选择学生并显示推荐岗位
- [x] 岗位视角可选择岗位并显示候选人
- [x] 推荐理由可读且合理
- [x] 结果 CSV 可下载

### 大数据验收

- [x] HDFS 目录创建成功（`/resume_matching/`）
- [x] 原始数据上传 HDFS 成功
- [x] `spark_job_complete.py` 运行成功
- [x] HDFS 结果目录生成结果文件
- [ ] HDFS 9870 页面可看到上传的文件

---

## 小组分工

| 角色         | 主要任务                                | 负责文件                                            |
| ---------- | ----------------------------------- | ----------------------------------------------- |
| **环境负责人**  | Ubuntu、Hadoop、Spark、PyCharm、HDFS 验证 | 环境配置、虚拟机                                        |
| **数据负责人**  | 简历和岗位数据设计、清洗、字段检查                   | `data/` 目录下的数据文件                                |
| **算法负责人**  | 分词、TF-IDF、Word2Vec、余弦相似度、多维评分       | `src/similarity.py`、`src/scoring.py`            |
| **大数据负责人** | HDFS 目录、PySpark 脚本、结果写回             | `src/hdfs_utils.py`、`src/spark_job_complete.py` |
| **可视化负责人** | Streamlit 页面和交互展示                   | `app/` 目录下所有文件                                  |
| **文档负责人**  | README、项目报告、PPT 和答辩组织               | `README.md`、项目报告、PPT                            |

### 分工安排（3人组）

| 成员      | 职责                  |
| ------- | ------------------- |
| 虞海俊+方锦  | 环境配置 + 数据准备 + 预处理   |
| 周飞宇+虞海俊 | 算法实现 + 相似度计算 + 多维评分 |
| 方锦+周飞宇  | 可视化 + 大数据 + 文档      |

## 总结与展望

### 项目成果总结

本项目成功实现了一个完整的简历-岗位智能匹配系统，具备以下特点：

1. **功能完整**：从数据预处理到可视化展示，覆盖了匹配系统的全流程
2. **算法多样**：结合 TF-IDF 和 Word2Vec 双算法，兼顾词面匹配和语义匹配
3. **多维评估**：不仅看文本相似度，还结合技能、学历、经验、城市等多个维度
4. **结果可解释**：为每条匹配结果生成自然语言推荐理由，解释为什么匹配
5. **交互友好**：Streamlit 可视化界面，支持双视角切换和结果下载
6. **大数据支持**：集成 HDFS 和 PySpark，支持分布式数据处理

### 技术收获

通过本项目，可以掌握以下技术：

- Python 数据处理（pandas、numpy）
- 中文文本处理（jieba 分词、停用词过滤）
- 机器学习特征工程（TF-IDF、Word2Vec）
- 相似度计算（余弦相似度）
- 多维度评分体系设计
- 自然语言生成（推荐理由）
- Streamlit 可视化开发
- HDFS 分布式文件系统
- PySpark 分布式计算
- Spark MLlib 机器学习

### 可扩展方向

在完成项目基础功能后，可以考虑以下扩展：

| 扩展方向      | 说明                                  |
| --------- | ----------------------------------- |
| **数据增强**  | 增加更多简历和岗位样例，数据字段更丰富                 |
| **算法增强**  | 加入城市分、薪资分、证书分、缺少技能建议                |
| **语义增强**  | 调整 TF-IDF 与 Word2Vec 权重，对比不同语义分方案   |
| **大数据增强** | 使用 Spark MLlib 复现 TF-IDF 和 Word2Vec |
| **页面增强**  | 支持岗位视角、分数图表、筛选条件、CSV 上传             |
| **解释增强**  | 推荐理由更具体，能指出优势和短板                    |

### 注意事项

1. **先完成最小闭环**：先让本地版跑通，再做扩展功能
2. **不要一开始追求复杂页面**：算法和数据链路更重要
3. **每完成一个阶段都要保存代码和截图**
4. **HDFS、YARN、Spark 出问题时，先检查 `jps` 和 Web 页面**
5. **所有成员都要理解项目主流程**，不能只会自己负责的一小段
6. **推荐理由要能解释**，不要只输出"系统认为匹配"
7. **项目最终必须能现场运行**，不能只展示静态截图
