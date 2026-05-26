"""RAG 可解释性 — 提取关键情感词"""


class Explainer:
    POSITIVE_KW = {
        "很好", "推荐", "满意", "喜欢", "不错", "好评", "值得",
        "漂亮", "精致", "划算", "方便", "耐用", "赞", "好", "棒",
        "优秀", "质量好", "完美", "惊喜", "实惠", "超值", "给力",
    }
    NEGATIVE_KW = {
        "太差", "差评", "不推荐", "失望", "后悔", "垃圾", "烂",
        "坑", "差劲", "太贵", "不好", "质量差", "坏了", "慢",
        "粗糙", "劣质", "难用", "投诉", "退货", "不值", "恶心",
    }

    def explain(self, text: str, label: str) -> dict:
        keywords = self._extract(text, label)
        return {
            "label": label,
            "keywords": keywords,
            "reason": self._reason(label, keywords),
        }

    def _extract(self, text: str, label: str) -> list[str]:
        kw_set = self.POSITIVE_KW if label == "正面" else self.NEGATIVE_KW
        return [kw for kw in kw_set if kw in text][:5]

    def _reason(self, label: str, keywords: list[str]) -> str:
        if not keywords:
            return f"基于语义整体判断为{'正面'}评价。"
        return f"检测到{'正面' if label == '正面' else '负面'}关键词：{'、'.join(keywords)}。"
