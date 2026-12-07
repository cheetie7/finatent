import argparse
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from app.cli.report import save_research_report
from workflows.company_research.graph import build_company_research_graph


def _build_llm() -> ChatOpenAI:
    load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("请设置 DEEPSEEK_API_KEY")

    return ChatOpenAI(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        temperature=0,
        extra_body={"thinking": {"type": "disabled"}},
    )


def main():
    parser = argparse.ArgumentParser(description="运行 A 股公司研究 Agent")
    parser.add_argument("company", help="公司名称或股票代码")
    args = parser.parse_args()

    llm = _build_llm()
    workflow = build_company_research_graph(llm)
    result = workflow.invoke({"company": args.company})
    report_path = save_research_report(result)
    print(f"研究报告已保存：{report_path}")


if __name__ == "__main__":
    main()
