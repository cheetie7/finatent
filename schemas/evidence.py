from datetime import date

from pydantic import BaseModel


class Evidence(BaseModel):
    """数据来源与结论依据。"""

    source_name: str  # 来源名称
    source_type: str  # 来源类型
    date: date  # 来源日期
    url_or_document: str  # 来源链接或文档
    related_field: str  # 关联字段
