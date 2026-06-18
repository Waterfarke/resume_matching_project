"""
make_data_resumes.py
生成原始简历数据文件 resumes.csv
包含30条便于匹配的正确数据 + 5条异常/缺失数据
"""

import pandas as pd
import os

OUTPUT_DIR = "/home/aodiary/PycharmProjects/resume_matching_project/data"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "resumes.csv")

# ========== 正确数据（30条） ==========
correct_resumes = [
    # resume_id, name, education, major, skills, experience_years, city, expected_salary, certificates, project_experience, self_description
    ("R001", "张明", "本科", "计算机科学与技术", "Python;SQL;数据分析", 0, "南昌", 5000, "英语四级", "电商销售数据分析", "熟悉Python和SQL，有实习经验"),
    ("R002", "李芳", "本科", "数据科学与大数据技术", "Python;Pandas;SQL;数据分析", 0, "南昌", 5500, "英语六级;计算机二级", "大数据竞赛项目", "对数据敏感，学习能力强"),
    ("R003", "王磊", "本科", "软件工程", "Java;Spring;MySQL", 1, "上海", 10000, "英语四级", "企业管理系统开发", "有项目经验，热爱编码"),
    ("R004", "陈静", "本科", "计算机科学与技术", "Python;机器学习;Pandas;NumPy", 1, "上海", 11000, "英语六级", "房价预测模型", "希望从事数据挖掘工作"),
    ("R005", "赵勇", "硕士", "人工智能", "Python;TensorFlow;NLP;机器学习", 2, "北京", 18000, "英语六级", "文本分类系统", "有论文和竞赛经历"),
    ("R006", "孙丽", "本科", "数据科学", "Python;SQL;Tableau;数据分析", 1, "北京", 12000, "英语四级;CDA一级", "销售数据分析看板", "细心，善于沟通"),
    ("R007", "周强", "硕士", "计算机技术", "Python;Spark;Hadoop;大数据", 2, "深圳", 17000, "英语六级", "用户画像系统", "熟悉大数据生态"),
    ("R008", "吴霞", "本科", "统计学", "Python;R;数据分析;SPSS", 0, "南昌", 5000, "英语六级", "大学生消费行为分析", "统计基础扎实"),
    ("R009", "郑浩然", "本科", "大数据科学与技术", "Python;Spark;Hive;SQL", 1, "杭州", 9000, "英语四级", "电商数据仓库", "有大数据项目经验"),
    ("R010", "沈梦晨", "硕士", "管理科学与工程", "Python;数据分析;SQL", 1, "杭州", 10000, "英语六级", "企业财务数据分析", "擅长数据可视化"),
    ("R011", "宋阳", "本科", "计算机科学与技术", "Java;SpringBoot;MySQL;Redis", 2, "深圳", 14000, "英语四级", "高并发秒杀系统", "有后端开发实习"),
    ("R012", "林晓彤", "本科", "数据科学", "Python;Pandas;机器学习;SQL", 0, "南昌", 5500, "英语四级", "电影推荐系统", "对机器学习感兴趣"),
    ("R013", "郭峰", "硕士", "金融学", "Python;金融数据分析;SQL", 1, "上海", 15000, "CFA一级;英语六级", "量化策略回测", "有金融数据处理经验"),
    ("R014", "唐雅静", "本科", "软件工程", "Java;Python;SQL", 0, "南昌", 5200, "英语四级", "学生信息管理系统", "基础扎实，愿意学习"),
    ("R015", "崔宇航", "本科", "计算机科学与技术", "Python;Django;SQL;数据分析", 1, "武汉", 8000, "英语四级", "在线图书管理系统", "全栈开发尝试"),
    ("R016", "薛静怡", "硕士", "计算机视觉", "Python;PyTorch;OpenCV;机器学习", 2, "北京", 20000, "英语六级", "人脸识别门禁系统", "有顶会论文"),
    ("R017", "魏志强", "本科", "软件工程", "Java;SpringCloud;MySQL;微服务", 3, "上海", 18000, "英语六级", "微服务架构项目", "有大型项目经验"),
    ("R018", "梁敏", "本科", "信息管理与信息系统", "Python;SQL;数据分析", 0, "南昌", 5000, "英语四级", "图书馆管理系统", "细心认真"),
    ("R019", "苏建国", "本科", "计算机科学与技术", "Python;SQL;Excel;数据分析", 2, "杭州", 8500, "英语四级", "电商用户行为分析", "有数据清洗经验"),
    ("R020", "严雪", "硕士", "统计学", "Python;R;机器学习;SQL", 1, "深圳", 14000, "英语六级;SAS认证", "广告点击率预测", "统计建模能力强"),
    ("R021", "秦浩", "本科", "软件工程", "Go;Python;Docker;SQL", 2, "成都", 12000, "英语四级", "容器化部署平台", "DevOps爱好者"),
    ("R022", "顾佳怡", "本科", "数据科学与大数据技术", "Python;Spark;Hadoop;SQL", 0, "南昌", 5500, "英语四级;计算机三级", "大数据分析课程项目", "学习能力强"),
    ("R023", "欧阳剑", "博士", "计算机系统结构", "Python;C++;分布式系统", 5, "上海", 30000, "英语六级;发表SCI", "分布式存储系统优化", "对系统底层有研究"),
    ("R024", "钟小玲", "本科", "电子商务", "Python;数据分析;SQL", 1, "广州", 8000, "英语四级", "电商评论情感分析", "对电商数据感兴趣"),
    ("R025", "施宇轩", "本科", "物联网工程", "Python;C++;SQL", 0, "南昌", 5000, "英语四级", "智能家居系统", "动手能力强"),
    ("R026", "孔莹", "本科", "心理学", "SPSS;数据分析;Excel", 1, "南京", 7000, "英语六级", "用户调研数据分析", "善于沟通"),
    ("R027", "侯文博", "本科", "自动化", "Python;数据分析;Matlab", 2, "西安", 8000, "英语四级", "工业数据分析项目", "跨领域学习"),
    ("R028", "夏青", "本科", "环境工程", "Python;数据分析;ArcGIS", 1, "杭州", 7500, "英语六级", "环境数据分析报告", "希望转行数据分析"),
    ("R029", "苗瑞", "本科", "临床医学", "数据分析;Python;Excel", 2, "武汉", 7500, "英语四级", "医疗数据分析", "医学背景+数据技能"),
    ("R030", "白子轩", "本科", "数据科学", "Python;机器学习;SQL;Tableau", 0, "南昌", 6000, "英语四级;计算机二级", "数据分析实战项目", "学习热情高"),
]

# ========== 异常/缺失数据（5条） ==========
abnormal_resumes = [
    ("R031", "", "本科", "计算机", "Python;SQL", 1, "南昌", 6000, "英语四级", "简单项目", ""),               # name为空
    ("R032", "李缺", "", "软件工程", "Java", 1, "上海", 10000, "英语六级", "项目", "学历为空"),               # education为空字符串
    ("R033", "王错", "硕士", "数据科学", "", 0, "北京", 12000, "", "", "技能和证书全空"),                     # skills为空字符串
    ("R034", "赵异", "本科", "数学", "Python", "两年", "深圳", "一万", "英语四级", "项目", "经验年限和期望薪资格式错误"),
    ("R035", "孙空", "大专", "营销", "Excel", 2, "", 5000, "英语四级", "活动策划", "城市为空"),
]

all_resumes = correct_resumes + abnormal_resumes
columns = ["resume_id", "name", "education", "major", "skills", "experience_years",
           "city", "expected_salary", "certificates", "project_experience", "self_description"]
df = pd.DataFrame(all_resumes, columns=columns)
df.replace({None: pd.NA}, inplace=True)

os.makedirs(OUTPUT_DIR, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print(f"简历数据已生成：{OUTPUT_FILE}")
print(f"总记录数：{len(df)}（正确30条 + 异常5条）")
print("\n技能分布（正确数据部分）：")
skills_series = df.iloc[:30]['skills'].dropna()
all_skills = []
for s in skills_series:
    all_skills.extend(s.split(';'))
from collections import Counter
print(Counter(all_skills).most_common(10))
print("\n专业分布（正确数据）：")
print(df.iloc[:30]['major'].value_counts())
print("\n城市分布（正确数据）：")
print(df.iloc[:30]['city'].value_counts())