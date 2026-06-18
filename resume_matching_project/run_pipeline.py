"""
run_pipeline.py
一键流水线脚本
整合阶段一到阶段四，实现全流程自动化运行
"""

import os
import sys
import argparse
import subprocess
from datetime import datetime

# 添加项目根目录到路径
PROJECT_ROOT = "/home/aodiary/PycharmProjects/resume_matching_project"
sys.path.insert(0, PROJECT_ROOT)

from src.config import LOGGER, OUTPUT_DIR
from src.utils import ensure_dir


def print_banner():
    """打印启动横幅"""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║     简历-岗位智能匹配系统 - 一键流水线                           ║
    ║     Resume-Job Intelligent Matching System                   ║
    ║                                                              ║
    ║     功能：预处理 → 相似度计算 → 多维评分 → 智能匹配               ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"项目根目录: {PROJECT_ROOT}")
    print("-" * 60)


def run_module(module_name: str, skip_flag: bool) -> bool:
    """
    运行指定的模块
    Args:
        module_name: 模块名称（preprocess, similarity, scoring, matcher）
        skip_flag: 是否跳过该模块
    Returns:
        是否成功
    """
    if skip_flag:
        LOGGER.info(f"跳过阶段: {module_name}")
        print(f"\n⏭️  跳过: {module_name}")
        return True

    print(f"\n{'=' * 60}")
    print(f"▶️  开始执行: {module_name}")
    print(f"{'=' * 60}")

    try:
        # 设置环境变量，让子进程也能找到项目根目录
        env = os.environ.copy()
        env['PYTHONPATH'] = PROJECT_ROOT + os.pathsep + env.get('PYTHONPATH', '')

        # 使用 subprocess 运行模块
        result = subprocess.run(
            [sys.executable, "-m", f"src.{module_name}"],
            cwd=PROJECT_ROOT,
            capture_output=False,
            text=True,
            env=env  # 传递环境变量
        )

        if result.returncode == 0:
            LOGGER.info(f"✅ {module_name} 执行成功")
            print(f"\n✅ {module_name} 执行成功")
            return True
        else:
            LOGGER.error(f"❌ {module_name} 执行失败，返回码: {result.returncode}")
            print(f"\n❌ {module_name} 执行失败")
            return False

    except Exception as e:
        LOGGER.error(f"❌ {module_name} 执行异常: {e}")
        print(f"\n❌ {module_name} 执行异常: {e}")
        return False


def check_prerequisites() -> bool:
    """检查前置条件"""
    print("\n📋 检查前置条件...")

    # 检查数据文件
    data_dir = os.path.join(PROJECT_ROOT, "data")
    required_files = [
        os.path.join(data_dir, "resumes.csv"),
        os.path.join(data_dir, "jobs.csv"),
        os.path.join(data_dir, "stopwords.txt"),
        os.path.join(data_dir, "skill_alias.json")
    ]

    missing = []
    for f in required_files:
        if not os.path.exists(f):
            missing.append(f)

    if missing:
        print("❌ 缺少以下数据文件:")
        for f in missing:
            print(f"   - {f}")
        return False

    print("✅ 数据文件检查通过")

    # 确保输出目录存在
    output_dirs = [
        OUTPUT_DIR,
        os.path.join(OUTPUT_DIR, "cleaned"),
        os.path.join(OUTPUT_DIR, "features"),
        os.path.join(OUTPUT_DIR, "scores")
    ]
    for d in output_dirs:
        ensure_dir(d)

    print("✅ 输出目录已准备")

    return True


def print_summary(success_modules: list, failed_modules: list):
    """打印执行摘要"""
    print("\n" + "=" * 60)
    print("📊 执行摘要")
    print("=" * 60)

    print("\n✅ 成功执行的模块:")
    for m in success_modules:
        print(f"   - {m}")

    if failed_modules:
        print("\n❌ 失败的模块:")
        for m in failed_modules:
            print(f"   - {m}")

    print(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if failed_modules:
        print("\n⚠️  流水线部分失败，请检查日志")
    else:
        print("\n🎉 流水线全部执行成功！")
        print(f"\n📁 输出文件位置: {OUTPUT_DIR}")
        print("   - output/cleaned/cleaned_resumes.csv")
        print("   - output/cleaned/cleaned_jobs.csv")
        print("   - output/features/ (模型和向量文件)")
        print("   - output/scores/ (评分文件)")
        print("   - output/top_matches.csv")
        print("   - output/explainable_results.csv")


def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='简历-岗位智能匹配系统 - 一键流水线')
    parser.add_argument('--skip-preprocess', action='store_true', help='跳过数据预处理')
    parser.add_argument('--skip-similarity', action='store_true', help='跳过相似度计算')
    parser.add_argument('--skip-scoring', action='store_true', help='跳过多维评分')
    parser.add_argument('--skip-matcher', action='store_true', help='跳过智能匹配')
    parser.add_argument('--run-all', action='store_true', help='强制运行所有模块（忽略缓存）')

    args = parser.parse_args()

    # 打印横幅
    print_banner()

    # 检查前置条件
    if not check_prerequisites():
        print("\n❌ 前置条件检查失败，请确保数据文件完整")
        sys.exit(1)

    # 定义模块执行顺序
    modules = [
        ('preprocess', args.skip_preprocess),
        ('similarity', args.skip_similarity),
        ('scoring', args.skip_scoring),
        ('matcher', args.skip_matcher)
    ]

    # 如果指定了 --run-all，忽略所有跳过标志
    if args.run_all:
        modules = [(name, False) for name, _ in modules]
        print("\n🔄 强制运行所有模块")

    # 执行模块
    success_modules = []
    failed_modules = []

    for module_name, skip in modules:
        success = run_module(module_name, skip)

        if skip:
            success_modules.append(f"{module_name} (已跳过)")
        elif success:
            success_modules.append(module_name)
        else:
            failed_modules.append(module_name)
            # 如果某个模块失败，停止后续执行
            print(f"\n⚠️  {module_name} 执行失败，停止流水线")
            break

    # 打印摘要
    print_summary(success_modules, failed_modules)

    # 返回退出码
    if failed_modules:
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()