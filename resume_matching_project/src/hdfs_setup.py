"""
hdfs_setup.py
HDFS 环境设置脚本
创建目录、上传数据、验证结果
"""

import subprocess
import os
import sys

PROJECT_ROOT = "/home/aodiary/PycharmProjects/resume_matching_project"
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

HDFS_PATHS = [
    "/resume_matching",
    "/resume_matching/raw_data",
    "/resume_matching/cleaned_data",
    "/resume_matching/results"
]

FILES_TO_UPLOAD = [
    ("resumes.csv", "/resume_matching/raw_data/"),
    ("jobs.csv", "/resume_matching/raw_data/"),
    ("stopwords.txt", "/resume_matching/raw_data/"),
    ("skill_alias.json", "/resume_matching/raw_data/")
]


def run_cmd(cmd: str) -> bool:
    """执行命令"""
    print(f">>> {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"错误: {result.stderr}")
        return False
    print(result.stdout)
    return True


def create_hdfs_dirs():
    """创建 HDFS 目录"""
    print("\n📁 创建 HDFS 目录...")
    for path in HDFS_PATHS:
        run_cmd(f"hdfs dfs -mkdir -p {path}")
        run_cmd(f"hdfs dfs -chmod 755 {path}")


def upload_files():
    """上传文件到 HDFS"""
    print("\n📤 上传文件到 HDFS...")
    for local_name, hdfs_dir in FILES_TO_UPLOAD:
        local_path = os.path.join(DATA_DIR, local_name)
        if not os.path.exists(local_path):
            print(f"警告: 本地文件不存在 {local_path}")
            continue
        run_cmd(f"hdfs dfs -put -f {local_path} {hdfs_dir}")


def list_hdfs_contents():
    """列出 HDFS 内容"""
    print("\n📋 HDFS 目录内容:")
    for path in HDFS_PATHS:
        print(f"\n{path}:")
        run_cmd(f"hdfs dfs -ls {path}")


def verify_hdfs():
    """验证 HDFS"""
    print("\n✅ 验证 HDFS 设置...")
    run_cmd(
        "hdfs dfs -test -e /resume_matching/raw_data/resumes.csv && echo 'resumes.csv 存在' || echo 'resumes.csv 不存在'")
    run_cmd("hdfs dfs -test -e /resume_matching/raw_data/jobs.csv && echo 'jobs.csv 存在' || echo 'jobs.csv 不存在'")


def main():
    """主函数"""
    print("=" * 50)
    print("HDFS 环境设置")
    print("=" * 50)

    create_hdfs_dirs()
    upload_files()
    list_hdfs_contents()
    verify_hdfs()

    print("\n✅ HDFS 设置完成！")
    print("\n下一步: python -m src.spark_job_complete")


if __name__ == "__main__":
    main()